"""Metric adapters: vendor output -> our ``Metrics``, with the traps guarded.

Four failure modes this module exists to prevent, all of which produce a
plausible-looking but wrong frontier. Three were found by the Gemini-4-Neon edge
review (2026-12-02); the original version of this file had them.

1. **Unit drift.** Qualcomm's ``execution_summary`` times are *microseconds*;
   every ``_ms`` field in ``Metrics`` is milliseconds. A missed 1000x split
   understates latency by three orders of magnitude.
2. **Metric-kind drift.** ``estimated_inference_time`` is one invocation of one
   submitted static graph. It is *not* a time-to-first-token, and it is not an
   inter-token latency either: an LLM is normally split into several graphs
   (AR-1 decode, AR-N prefill, shards), and a static graph excludes sampling,
   host KV bookkeeping and inter-part synchronisation. It maps to
   ``graph_exec_ms`` with an explicit :class:`GraphRole`.
3. **Memory-kind drift.** ``estimated_inference_peak_memory`` is peak *runtime*
   RAM, not artifact size on disk. Mapping it to ``artifact_mb`` conflated a
   deployment cost with an OOM cause.
4. **Fabricated quantiles.** A p95 over a handful of non-stationary decode steps
   is just the maximum sample. Sample counts are recorded and short runs are
   refused rather than dressed up.

Every function returns ``None`` for a metric the source did not provide. Filling
a gap with an assumption is how a frontier starts lying, so the rule is enforced
by simply not having a fallback path.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from paretoplanner.evidence import Metrics
from paretoplanner.evidence.metrics import MIN_SAMPLES_FOR_P95

US_PER_MS = 1000.0
BYTES_PER_MIB = 1024.0 * 1024.0


class GraphRole(StrEnum):
    """Which piece of an LLM a compiled graph actually computes.

    Required on every Qualcomm job summary, because one ``estimated_inference_time``
    means different things per role and the numbers are not interchangeable.
    """

    DECODE_STEP = "decode_step"
    PREFILL_CHUNK = "prefill_chunk"
    ENCODER = "encoder"
    FULL_MODEL = "full_model"


def us_to_ms(value: float | int | None) -> float | None:
    """Microseconds -> milliseconds. ``None`` stays ``None`` (unknown, not zero)."""
    if value is None:
        return None
    return float(value) / US_PER_MS


def bytes_to_mb(value: float | int | None) -> float | None:
    """Bytes -> MiB (``1024**2``), the base stated explicitly rather than assumed."""
    if value is None:
        return None
    return float(value) / BYTES_PER_MIB


def _range_bounds(value: Any) -> tuple[float | int | None, float | int | None]:
    """Split a vendor ``(lower, upper)`` range, keeping both ends.

    Qualcomm added these ranges because the point estimate includes noisy
    baseline process RSS. Collapsing to one number throws away the reason the
    range exists.
    """
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return value[0], value[1]
    return None, None


def metrics_from_qai_hub(
    execution_summary: Mapping[str, Any],
    *,
    graph_role: GraphRole,
    graph_parts: int = 1,
) -> Metrics:
    """Map a Qualcomm AI Hub ``execution_summary`` onto ``Metrics``.

    ``graph_role`` is keyword-only and mandatory: without it the profile number
    cannot be interpreted, and defaulting to "decode" would silently mislabel
    every prefill and encoder job.

    Field mapping (all times arrive in microseconds):

    ==================================  ==================  ======================
    execution_summary key               Metrics field        Note
    ==================================  ==================  ======================
    estimated_inference_time            graph_exec_ms       one graph, NOT an ITL
    first_load_time                     first_load_ms       deserialise weights
    warm_load_time                      warm_load_ms        steady-state swap
    compile_time                        compile_ms           converter cost
    estimated_inference_peak_memory     peak_ram_mb          runtime peak, not size
    *_memory_increase_range             ram_increase_*_mb    both bounds preserved
    ==================================  ==================  ======================

    ``ttft_*`` and ``itl_*`` are left ``None`` on purpose. This harness profiles a
    static graph, so it has no first-token latency and no sampling overhead to
    report. Deriving either from the graph time would be wrong by the length of
    the prefill and by the host loop.
    """
    low, high = _range_bounds(execution_summary.get("inference_memory_increase_range"))
    peak = execution_summary.get("estimated_inference_peak_memory")
    return Metrics(
        # Not an ITL and not a TTFT: a single compiled-graph invocation.
        graph_exec_ms=us_to_ms(execution_summary.get("estimated_inference_time")),
        graph_parts=graph_parts,
        first_load_ms=us_to_ms(execution_summary.get("first_load_time")),
        warm_load_ms=us_to_ms(execution_summary.get("warm_load_time")),
        compile_ms=us_to_ms(execution_summary.get("compile_time")),
        # Peak runtime RAM is what causes the OOM kill; artifact size is not.
        peak_ram_mb=bytes_to_mb(peak),
        ram_increase_low_mb=bytes_to_mb(low),
        ram_increase_high_mb=bytes_to_mb(high),
    )


def metrics_from_litert_published(
    *,
    prefill_tok_s: float | None = None,
    decode_tok_s: float | None = None,
    ttft_s: float | None = None,
    peak_cpu_memory_mb: float | None = None,
) -> Metrics:
    """Map LiteRT-LM's *published* overview table columns onto ``Metrics``.

    The published table reports prefill (tk/s), decode (tk/s), TTFT (seconds) and
    peak CPU memory (MB). This is the shape a ``vendor_claim`` record takes. It is
    never used for the measured frontier, and the caller must set that
    provenance: the table omits thermal regime, cache state, prompt/generation
    length and its own quantile definitions, so a row from it is not
    interchangeable with one of our own measurements.
    """
    return Metrics(
        ttft_p50_ms=(ttft_s * 1000.0) if ttft_s is not None else None,
        tok_s_per_gpu=decode_tok_s,
        prefill_tok_s_per_gpu=prefill_tok_s,
        peak_ram_mb=peak_cpu_memory_mb,
    )


def metrics_from_litert_benchmark_info(
    info: Any,
    *,
    engine_init_s: float | None = None,
    peak_ram_mb: float | None = None,
) -> Metrics:
    """Map LiteRT-LM's native ``BenchmarkInfo`` onto ``Metrics``.

    This is the *preferred* in-process path. ``litert_lm`` exposes
    ``BenchmarkInfo`` when the engine is constructed with
    ``enable_benchmark=True``, carrying C++-side timings free of the Python GIL
    and of detokeniser chunking:

    ``init_time_in_second``, ``time_to_first_token_in_second``,
    ``last_prefill_token_count``, ``last_prefill_tokens_per_second``,
    ``last_decode_token_count``, ``last_decode_tokens_per_second``.

    Reading these beats timing ``send_message_async`` chunk deltas, because a
    chunk is not a token: detokeniser buffering splits multi-byte UTF-8, and
    ``GPU(gpu_decode_steps_per_sync=K>1)`` emits K steps per sync, which appears
    as K-1 near-zero intervals and one long one.
    """
    fields = {
        "init": getattr(info, "init_time_in_second", None),
        "ttft": getattr(info, "time_to_first_token_in_second", None),
        "prefill_count": getattr(info, "last_prefill_token_count", None),
        "prefill_rate": getattr(info, "last_prefill_tokens_per_second", None),
        "decode_count": getattr(info, "last_decode_token_count", None),
        "decode_rate": getattr(info, "last_decode_tokens_per_second", None),
    }
    metrics = Metrics(
        ttft_p50_ms=(fields["ttft"] * 1000.0) if fields["ttft"] else None,
        # The engine reports a mean rate, not a distribution, so no quantile is
        # invented from it. ``itl_p50_ms`` stays None here by design.
        tok_s_per_gpu=fields["decode_rate"],
        prefill_tok_s_per_gpu=fields["prefill_rate"],
        first_load_ms=(engine_init_s * 1000.0) if engine_init_s is not None else None,
        peak_ram_mb=peak_ram_mb,
        n_samples=fields["decode_count"] or None,
    )
    return metrics


def metrics_from_litert_session(
    *,
    prefill_s: float | None,
    first_token_s: float | None,
    decode_steps_s: list[float] | None,
    prompt_tokens: int | None,
    output_tokens: int | None,
    peak_memory_mb: float | None = None,
    kv_len_start: int | None = None,
) -> Metrics:
    """Map an in-process LiteRT-LM session measured with our own clocks.

    Only use this when ``BenchmarkInfo`` is unavailable. Two guards apply:

    * ``n_samples`` is recorded, and ``itl_p95_ms`` is emitted **only** when the
      sample count reaches :data:`MIN_SAMPLES_FOR_P95`. Below that a nearest-rank
      p95 is effectively the maximum sample, which is not a tail estimate.
    * ``kv_len_start`` is recorded because decode cost rises monotonically with
      context: a quantile without it mixes sequence growth with runtime jitter.
    """
    metrics = Metrics(
        ttft_p50_ms=(first_token_s * 1000.0) if first_token_s is not None else None,
        peak_ram_mb=peak_memory_mb,
        kv_len_start=kv_len_start,
    )
    if prompt_tokens and prefill_s and prefill_s > 0:
        metrics.prefill_tok_s_per_gpu = prompt_tokens / prefill_s
    if decode_steps_s:
        ordered = sorted(decode_steps_s)
        metrics.n_samples = len(ordered)
        metrics.itl_p50_ms = _percentile(ordered, 0.50) * 1000.0
        if len(ordered) >= MIN_SAMPLES_FOR_P95:
            metrics.itl_p95_ms = _percentile(ordered, 0.95) * 1000.0
        total = sum(ordered)
        if output_tokens and total > 0:
            metrics.tok_s_per_gpu = output_tokens / total
    return metrics


def _percentile(ordered: list[float], q: float) -> float:
    """Nearest-rank percentile over an already-sorted list.

    Nearest-rank rather than interpolation: with small sample counts an
    interpolated p95 invents a value between two measurements, which is exactly
    the kind of fabrication the evidence schema forbids.

    Uses ``ceil(q * n)`` — the standard nearest-rank definition. ``round()`` is
    not usable here: Python rounds half to even, so ``round(0.95 * 40)`` is 38
    while ``round(38.5)`` in other contexts is 38 or 40 depending on parity, which
    would make the same quantile pick different samples by luck.
    """
    if not ordered:
        raise ValueError("percentile of empty sample set")
    if len(ordered) == 1:
        return ordered[0]
    rank = max(1, min(len(ordered), math.ceil(q * len(ordered))))
    return ordered[rank - 1]


__all__ = [
    "BYTES_PER_MIB",
    "GraphRole",
    "US_PER_MS",
    "bytes_to_mb",
    "metrics_from_litert_benchmark_info",
    "metrics_from_litert_published",
    "metrics_from_litert_session",
    "metrics_from_qai_hub",
    "us_to_ms",
]
