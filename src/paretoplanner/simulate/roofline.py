"""Batch-correct two-particle roofline model (Review BLOCKER #1 & Finding #7).

Physics invariants enforced here:
  1. **Batch enters BOTH decode bytes and decode compute** (fixes BLOCKER #1):
       * ``decode_bytes = weights_bytes + batch * ctx_tokens * kv_bytes_per_token``
       * ``decode_flops = 2 * batch * P_active``
     As batch grows, arithmetic intensity rises until it crosses the target's
     ridge point and flips from ``memory``-bound to ``compute``-bound — throughput
     never grows unboundedly past peak FLOP/s.
  2. **Prefill includes O(S^2) attention FLOPs AND a weights-read floor** (#7a):
       * ``prefill_flops = 2 * P_active * S + 4 * L * H * D * S^2``
       * ``prefill_time_s = max(prefill_flops / eff_flops, weights_bytes / eff_bw)``
  3. **VRAM feasibility gate** (#7b):
       * ``weights_bytes + batch * ctx_tokens * kv_bytes_per_token <= 0.9 * capacity``
     A 70B FP8 model on a 24 GB card is rejected as ``vram_oom``, never emitted
     as a valid throughput point.
  4. **Explicit M/D/1 queueing** (#7c):
       * Driven by ``arrival_rate_rps`` (req/s); returns ``feasible=False`` when
         utilisation ``rho >= 1.0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from paretoplanner.runtime.kv_cache import USABLE_VRAM_FRACTION as VRAM_USABLE_FRACTION
from paretoplanner.simulate.quant import get_quant_format
from paretoplanner.targets.backends import DType, QuantId, RuntimeBackend
from paretoplanner.targets.isa import ISATarget
from paretoplanner.workload import ModelArchSpec

# ``VRAM_USABLE_FRACTION`` is imported from :mod:`paretoplanner.runtime.kv_cache` (single source of
# truth, Spec 13 §14 open Q3) so the roofline and the KV oracle can never drift.

#: Conservative modelled p95/p50 spread ratios (labelled in assumptions).
TTFT_P95_MULTIPLIER = 1.25
ITL_P95_MULTIPLIER = 1.15


def _resolve_peak_flops(target: ISATarget, compute_dtype: DType) -> tuple[float | None, str]:
    """Look up peak FLOP/s for ``compute_dtype`` with explicit fallback chain."""
    # Exact match first
    exact = target.peak_flops.get(compute_dtype.value)
    if exact and exact > 0:
        return exact, compute_dtype.value
    # Weight-only or integer fallbacks to fp16/bf16/fp32
    for fallback in ("fp16", "bf16", "fp32"):
        val = target.peak_flops.get(fallback)
        if val and val > 0:
            return val, fallback
    return None, ""


@dataclass(frozen=True)
class RooflineResult:
    """Output of one two-particle roofline evaluation."""

    feasible: bool
    infeasible_reason: str = ""
    bound: Literal["compute", "memory", "infeasible"] = "infeasible"
    arithmetic_intensity: float = 0.0
    vram_required_gb: float = 0.0
    vram_limit_gb: float = 0.0
    prefill_ms: float | None = None
    queue_wait_ms: float = 0.0
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    decode_tok_s_per_device: float | None = None
    prefill_tok_s_per_device: float | None = None
    rho: float | None = None
    assumptions: dict[str, Any] = field(default_factory=dict)


def evaluate_roofline(
    *,
    target: ISATarget,
    backend: RuntimeBackend,
    arch: ModelArchSpec,
    quant: QuantId | str,
    prompt_tokens: int,
    output_tokens: int,
    batch: int = 1,
    tp_degree: int = 1,
    arrival_rate_rps: float | None = None,
    prefill_efficiency: float | None = None,
    decode_efficiency: float | None = None,
) -> RooflineResult:
    """Evaluate prefill + decode roofline for one ``(target, backend, quant)``."""
    qf = get_quant_format(quant)
    eff_prefill = (
        prefill_efficiency
        if prefill_efficiency is not None
        else float(backend.efficiency.get("prefill", 0.5))
    )
    eff_decode = (
        decode_efficiency
        if decode_efficiency is not None
        else float(backend.efficiency.get("decode", 0.65))
    )

    peak_flops, flops_dtype = _resolve_peak_flops(target, qf.compute_dtype)
    if peak_flops is None or target.mem_bandwidth_gbs <= 0 or target.mem_capacity_gb <= 0:
        return RooflineResult(
            feasible=False,
            infeasible_reason=(
                f"target {target.key!r} lacks roofline datasheet numbers "
                "(peak_flops, mem_bandwidth_gbs, or mem_capacity_gb)"
            ),
        )

    # Sharding across tp_degree devices scales per-device weights, KV, FLOPs, and BW.
    tp = max(1, tp_degree)
    p_active_per_dev = arch.effective_active_params / tp
    p_total_per_dev = (arch.params_b * 1e9) / tp
    weights_bytes = p_total_per_dev * qf.bytes_per_weight
    active_weights_bytes = p_active_per_dev * qf.bytes_per_weight
    ctx_tokens = prompt_tokens + output_tokens
    kv_bytes_per_tok_per_dev = arch.kv_bytes_per_token / tp

    # --- 1. VRAM feasibility gate (Review Finding #7b) -------------------
    kv_total_bytes = batch * ctx_tokens * kv_bytes_per_tok_per_dev
    vram_required_gb = (weights_bytes + kv_total_bytes) / 1e9
    vram_limit_gb = VRAM_USABLE_FRACTION * target.mem_capacity_gb
    if vram_required_gb > vram_limit_gb:
        return RooflineResult(
            feasible=False,
            infeasible_reason=(
                f"vram_oom: requires {vram_required_gb:.2f} GB > "
                f"{vram_limit_gb:.2f} GB usable ({target.mem_capacity_gb:.1f} GB * 0.9)"
            ),
            vram_required_gb=round(vram_required_gb, 3),
            vram_limit_gb=round(vram_limit_gb, 3),
        )

    eff_flops_s = peak_flops * eff_prefill
    eff_bw_bytes_s = target.mem_bandwidth_gbs * 1e9 * eff_decode

    # --- 2. Prefill: GEMM + O(S^2) attention + weights-read floor (#7a) --
    prefill_gemm_flops = 2.0 * p_active_per_dev * prompt_tokens
    prefill_attn_flops = (
        4.0
        * arch.num_layers
        * (arch.num_heads / tp)
        * arch.head_dim
        * float(prompt_tokens * prompt_tokens)
    )
    prefill_flops = prefill_gemm_flops + prefill_attn_flops
    prefill_compute_s = prefill_flops / eff_flops_s
    prefill_mem_s = active_weights_bytes / eff_bw_bytes_s
    prefill_time_s = max(prefill_compute_s, prefill_mem_s)

    # --- 3. Decode: batch in BOTH KV bytes and compute (BLOCKER #1) ------
    decode_bytes = active_weights_bytes + batch * ctx_tokens * kv_bytes_per_tok_per_dev
    decode_flops = 2.0 * batch * p_active_per_dev
    decode_mem_s = decode_bytes / eff_bw_bytes_s
    decode_compute_s = decode_flops / eff_flops_s
    step_time_s = max(decode_mem_s, decode_compute_s)

    bound: Literal["compute", "memory"] = (
        "compute" if decode_compute_s >= decode_mem_s else "memory"
    )
    arithmetic_intensity = decode_flops / decode_bytes

    # --- 4. Optional M/D/1 queueing delay (Review Finding #7c) -----------
    queue_wait_s = 0.0
    rho: float | None = None
    if arrival_rate_rps is not None and arrival_rate_rps > 0:
        # Mean per-request service time on this replica (seconds).
        service_time_s = prefill_time_s + (output_tokens * step_time_s) / batch
        rho = arrival_rate_rps * service_time_s
        if rho >= 1.0:
            return RooflineResult(
                feasible=False,
                infeasible_reason=(
                    f"queue_unstable: M/D/1 utilization rho={rho:.2f} >= 1.0 "
                    f"at arrival_rate={arrival_rate_rps} req/s"
                ),
                bound=bound,
                arithmetic_intensity=round(arithmetic_intensity, 3),
                vram_required_gb=round(vram_required_gb, 3),
                vram_limit_gb=round(vram_limit_gb, 3),
                rho=round(rho, 4),
            )
        queue_wait_s = (rho * service_time_s) / (2.0 * (1.0 - rho))

    ttft_p50_ms = (prefill_time_s + queue_wait_s) * 1000.0
    itl_p50_ms = step_time_s * 1000.0
    decode_tok_s = batch / step_time_s
    prefill_tok_s = prompt_tokens / prefill_time_s

    return RooflineResult(
        feasible=True,
        bound=bound,
        arithmetic_intensity=round(arithmetic_intensity, 3),
        vram_required_gb=round(vram_required_gb, 3),
        vram_limit_gb=round(vram_limit_gb, 3),
        prefill_ms=round(prefill_time_s * 1000.0, 4),
        queue_wait_ms=round(queue_wait_s * 1000.0, 4),
        ttft_p50_ms=round(ttft_p50_ms, 4),
        ttft_p95_ms=round(ttft_p50_ms * TTFT_P95_MULTIPLIER, 4),
        itl_p50_ms=round(itl_p50_ms, 4),
        itl_p95_ms=round(itl_p50_ms * ITL_P95_MULTIPLIER, 4),
        decode_tok_s_per_device=round(decode_tok_s, 2),
        prefill_tok_s_per_device=round(prefill_tok_s, 2),
        rho=round(rho, 4) if rho is not None else None,
        assumptions={
            "flops_dtype": flops_dtype,
            "bits_per_weight": qf.bits_per_weight,
            "eff_prefill": eff_prefill,
            "eff_decode": eff_decode,
            "tp_degree": tp,
            "batch": batch,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "ttft_p95_multiplier": TTFT_P95_MULTIPLIER,
            "itl_p95_multiplier": ITL_P95_MULTIPLIER,
        },
    )


__all__ = [
    "ITL_P95_MULTIPLIER",
    "RooflineResult",
    "TTFT_P95_MULTIPLIER",
    "VRAM_USABLE_FRACTION",
    "evaluate_roofline",
]
