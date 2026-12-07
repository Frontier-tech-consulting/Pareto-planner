"""Evidence-record factory: typed records for calibration and planner inputs without boilerplate.

The planner and the calibrator consume :class:`EvidenceRecord` rows, and several tests build the same
skeleton by hand. This factory produces a valid ``MODELLED`` serving record with only the fields a
test cares about exposed, and it defaults to ``created_at=0.0`` so records stay byte-identical across
reruns.
"""

from __future__ import annotations

from typing import Any

from paretoplanner.evidence import (
    CloudOpexCost,
    Cost,
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.evidence.metrics import Metrics


def record_factory(
    *,
    target_key: str = "nvidia/ada-l4",
    vendor: str = "nvidia",
    backend: str = "vllm",
    model: str = "Qwen/Qwen2.5-7B",
    ttft_p50_ms: float | None = 120.0,
    itl_p50_ms: float | None = 18.0,
    tok_s_per_gpu: float | None = 55.0,
    provenance: EvidenceStatus = EvidenceStatus.MODELLED,
    record_id: str = "test-record",
    vram_gb: float = 24.0,
    **metrics_overrides: Any,
) -> EvidenceRecord:
    """Build a valid serving :class:`EvidenceRecord` for tests.

    Args:
        target_key: Target preset key recorded on ``device.name``.
        vendor: Device vendor literal (must exist on ``DeviceInfo``).
        backend: Runtime backend recorded in ``software.versions``.
        model: Model identifier on the workload fingerprint.
        ttft_p50_ms: Time to first token, in ms.
        itl_p50_ms: Inter-token latency, in ms.
        tok_s_per_gpu: Decode throughput per GPU, in tokens/s.
        provenance: Trust tier of the record.
        record_id: Deterministic record id (never a random UUID, so reruns match).
        vram_gb: Device memory recorded on ``device.vram_gb``.
        **metrics_overrides: Any other :class:`Metrics` field (for example ``prefill_tok_s_per_gpu``).

    Returns:
        A validated :class:`EvidenceRecord` with ``created_at=0.0``.
    """
    metrics = Metrics(
        ttft_p50_ms=ttft_p50_ms,
        itl_p50_ms=itl_p50_ms,
        tok_s_per_gpu=tok_s_per_gpu,
        **metrics_overrides,
    )
    return EvidenceRecord(
        id=record_id,
        created_at=0.0,
        spec_ref="00-core-simulate",
        layer="L2",
        scope="serving_e2e",
        provenance=provenance,
        source="tests/_helpers/records:record_factory",
        device=DeviceInfo(
            vendor=vendor,  # type: ignore[arg-type]
            name=target_key,
            vram_gb=vram_gb,
            status=EvidenceStatus.VENDOR_CLAIM,
        ),
        software=SoftwareInfo(versions={"engine": backend}),
        workload=WorkloadFingerprint(profile="single", model=model, seq_lens=[512, 128], batch=1),
        config={"bound": "memory", "uncertainty_pct": 25.0},
        metrics=metrics,
        cost=Cost(
            model="cloud_opex",
            cloud_opex=CloudOpexCost(
                usd_per_hour=0.75,
                usd_per_1m_tokens=0.20,
                price_table_version="tests-helper",
            ),
        ),
        verdict=Verdict(gate="pass", notes="test fixture"),
    )


__all__ = ["record_factory"]
