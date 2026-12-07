"""Metrics: measured quantities, with absence as a first-class value.

This lives in its own module rather than in ``evidence/__init__`` so that
``edge.metrics`` can import it without importing the whole evidence package.
Keeping it a leaf is what lets the edge adapters and the evidence schema share
one definition of a measurement without a circular import.

A ``None`` means *not measured*, never *zero*: downstream the planner reports
which axis was missing instead of substituting a default, so a gap can never be
mistaken for a good result. Time fields are ``*_ms`` and byte fields ``*_mb``
throughout; vendor outputs in microseconds or bytes are converted at the adapter
boundary, never here.

**Three pairs of fields are deliberately separate** because collapsing them is a
measurement-semantics error that survives every unit test (raises: Gemini-4-Neon
edge review, 2026-12-02, findings b/1/5):

* ``graph_exec_ms`` vs ``itl_*`` — a static-graph invocation is not an
  inter-token interval. One excludes sampling, host KV bookkeeping and the
  prefill boundary.
* ``first_load_ms`` vs ``cold_start_ms`` — deserialising weights is not
  end-to-end engine start.
* ``peak_ram_mb`` vs ``artifact_size_mb`` — peak resident memory is not bytes on
  disk, and the former is what causes an OOM kill.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field


class RMSNormL0Metrics(BaseModel):
    """Discriminated L0 kernel metrics for RMSNorm."""

    kind: Literal["rmsnorm"] = "rmsnorm"
    dram_gbps: float = Field(ge=0)
    dram_roofline_pct: float = Field(ge=0, le=200)
    bytes_moved: int = Field(ge=1)
    latency_p50_ms: float | None = Field(default=None, ge=0)
    latency_p95_ms: float | None = Field(default=None, ge=0)


class FlashAttnL0Metrics(BaseModel):
    """Discriminated L0 kernel metrics for Flash-Attention forward."""

    kind: Literal["flash_attn"] = "flash_attn"
    tflops: float = Field(ge=0)
    latency_p50_ms: float = Field(ge=0)
    latency_p95_ms: float = Field(ge=0)
    causal_flops_formula: str = Field(min_length=1)


L0KernelMetrics = Annotated[
    RMSNormL0Metrics | FlashAttnL0Metrics,
    Field(discriminator="kind"),
]


class L0Controls(BaseModel):
    """Typed measurement controls for L0 Triton kernel evidence records."""

    torch_twice_self_consistency: bool
    interpret_micro_smoke: bool
    ir_spill_count: int = Field(ge=0)
    ncu_metrics_verified: bool

    def to_control_tags(self) -> list[str]:
        return [
            f"torch_twice_self_consistency={str(self.torch_twice_self_consistency).lower()}",
            f"interpret_micro_smoke={str(self.interpret_micro_smoke).lower()}",
            f"ir_spill_count={self.ir_spill_count}",
            f"ncu_metrics_verified={str(self.ncu_metrics_verified).lower()}",
        ]


#: Below this sample count a p95 is too close to the sample maximum to report.
#: Decode steps span every KV position, so mixing them is also non-stationary --
#: hence the requirement to say how many samples a quantile came from.
MIN_SAMPLES_FOR_P95 = 40


class Metrics(BaseModel):
    """Measured quantities. Every field is optional, and absence is meaningful.

    A ``None`` means *not measured*, never *zero*. Downstream the planner reports
    which axis was missing (``excluded_records``) rather than substituting a
    default, so a gap can never be mistaken for a good result.

    Byte-facing fields are ``*_mb`` and time fields are ``*_ms`` throughout;
    vendor outputs in microseconds or bytes are converted at the adapter
    boundary (``paretoplanner.edge.metrics``), never here.
    """

    # --- end-to-end streaming latency ------------------------------------
    # Time to first token, and inter-token latency. p50/p95/p99 because a mean
    # hides exactly the tail a latency SLO is about.
    ttft_p50_ms: float | None = Field(default=None, ge=0)
    ttft_p95_ms: float | None = Field(default=None, ge=0)
    ttft_p99_ms: float | None = Field(default=None, ge=0)
    itl_p50_ms: float | None = Field(default=None, ge=0)
    itl_p95_ms: float | None = Field(default=None, ge=0)
    itl_p99_ms: float | None = Field(default=None, ge=0)

    # --- single static-graph timing (NOT a quantile, NOT an ITL) ---------
    # One invocation of one compiled graph, as QAI Hub profiles it. An LLM is
    # usually split into several graphs (AR-1 decode, AR-N prefill, shards), so
    # this is a lower bound on decode and never comparable to ``itl_*``.
    graph_exec_ms: float | None = Field(default=None, ge=0)
    #: How many graphs the model was split into; 1 means unsharded.
    graph_parts: int | None = Field(default=None, ge=1)

    # --- throughput -------------------------------------------------------
    # Prefill and decode are separate axes: they are limited by different
    # physics (FLOPs vs bandwidth) and an agent workload is sensitive to both
    # in different proportions.
    tok_s_per_gpu: float | None = Field(default=None, ge=0)
    prefill_tok_s_per_gpu: float | None = Field(default=None, ge=0)
    tok_s_per_dollar: float | None = Field(default=None, ge=0)

    # --- silicon utilisation ---------------------------------------------
    dram_pct: float | None = Field(default=None, ge=0, le=200)
    util_pct: float | None = Field(default=None, ge=0, le=200)

    # --- startup costs ----------------------------------------------------
    # Two distinct costs. ``first_load_ms`` is deserialising the model into the
    # runtime; ``cold_start_ms`` is end-to-end process spawn to ready, which may
    # also include compilation and I/O. Edge apps evict and reload under memory
    # pressure, so ``warm_load_ms`` (steady-state model swap) is a first-class
    # deployment cost too.
    compile_ms: float | None = Field(default=None, ge=0)
    first_load_ms: float | None = Field(default=None, ge=0)
    warm_load_ms: float | None = Field(default=None, ge=0)
    cold_start_ms: float | None = Field(default=None, ge=0)

    # --- scheduling cost --------------------------------------------------
    # A heterogeneous job is backfill-scheduled, so queue wait is real elapsed
    # time the client pays for and not measurement noise.
    queue_wait_ms: float | None = Field(default=None, ge=0)

    # --- memory footprint -------------------------------------------------
    # Peak resident memory across the run: what decides an OOM kill.
    peak_ram_mb: float | None = Field(default=None, ge=0)
    #: Reported as an interval when the vendor gives one, because malloc pages
    #: may not be reused. Keeping both ends beats inventing a point estimate.
    ram_increase_low_mb: float | None = Field(default=None, ge=0)
    ram_increase_high_mb: float | None = Field(default=None, ge=0)
    #: Compiled artifact size on disk (binary / TAR / image).
    artifact_size_mb: float | None = Field(default=None, ge=0)

    # --- statistical validity --------------------------------------------
    #: How many samples the reported quantiles came from. A p95 over 10 decode
    #: steps is the maximum sample; recording the count lets a consumer reject
    #: it rather than silently trusting a fabricated tail.
    n_samples: int | None = Field(default=None, ge=1)
    #: KV length the measurement started at. Decode cost rises monotonically
    #: with context, so a quantile without this is uninterpretable.
    kv_len_start: int | None = Field(default=None, ge=0)

    # --- power / energy (battery-powered targets) -------------------------
    # An NPU at 3 W and a GPU at 9 W with identical latency are different
    # operating points. Optional, and only ever set from a real source.
    avg_power_mw: float | None = Field(default=None, ge=0)
    energy_per_token_mj: float | None = Field(default=None, ge=0)
    power_source: str | None = Field(
        default=None,
        description="external_meter | pmic_sysfs | battery_stats | vendor_reported",
    )

    #: Deployment footprint alias kept for the cluster tiers, where the artifact
    #: *is* the deployment unit and equals the image/archive size.
    artifact_mb: float | None = Field(default=None, ge=0)

    # --- L0 kernel metrics (discriminated by kernel family) ---------------
    #: Populated only on ``scope="kernel_l0"`` records; keeps RMSNorm
    #: bandwidth/roofline fields distinct from Flash-Attention TFLOP/s fields.
    l0: L0KernelMetrics | None = None


__all__ = [
    "FlashAttnL0Metrics",
    "L0Controls",
    "L0KernelMetrics",
    "MIN_SAMPLES_FOR_P95",
    "Metrics",
    "RMSNormL0Metrics",
]
