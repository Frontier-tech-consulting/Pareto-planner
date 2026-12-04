"""Immutable efficiency calibration from real measured records (Review Finding #9).

Rules enforced here:
  1. Prefill efficiency (fitted from ``ttft_p50_ms``) and decode efficiency
     (fitted from ``itl_p50_ms`` / ``tok_s_per_gpu``) are calibrated separately:
     one ratio cannot identify two unknowns.
  2. L0 kernel-only records (``scope == "kernel_l0"``) and non-``MEASURED``
     records are explicitly rejected as calibration input.
  3. Below ``min_points`` (default 3) measured records, calibration refuses and
     returns the backend's default efficiencies with a wide uncertainty band.
  4. Never mutates ``RuntimeBackend`` in place — returns an immutable
     :class:`CalibrationReport` embedded in each modelled record's ``config``.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from paretoplanner.evidence import EvidenceRecord, EvidenceStatus
from paretoplanner.simulate.roofline import evaluate_roofline
from paretoplanner.targets.backends import QuantId, RuntimeBackend
from paretoplanner.targets.isa import ISATarget
from paretoplanner.workload import ModelArchSpec

DEFAULT_UNCERTAINTY_PCT = 35.0
CALIBRATED_UNCERTAINTY_PCT = 12.0


@dataclass(frozen=True)
class CalibrationReport:
    """Immutable record of how prefill/decode efficiencies were chosen."""

    target_key: str
    backend_key: str
    prefill_efficiency: float
    decode_efficiency: float
    efficiency_source: Literal["default", "calibrated"]
    uncertainty_pct: float
    prefill_record_ids: tuple[str, ...] = ()
    decode_record_ids: tuple[str, ...] = ()
    rejected_count: int = 0


def _clamp_eff(val: float) -> float:
    return max(0.05, min(1.0, round(val, 4)))


def calibrate_efficiencies(
    records: Sequence[EvidenceRecord],
    *,
    target: ISATarget,
    backend: RuntimeBackend,
    arch: ModelArchSpec,
    quant: QuantId | str,
    min_points: int = 3,
) -> CalibrationReport:
    """Fit prefill and decode efficiencies from real serving_e2e measured rows."""
    default_prefill = float(backend.efficiency.get("prefill", 0.5))
    default_decode = float(backend.efficiency.get("decode", 0.65))

    prefill_ratios: list[float] = []
    decode_ratios: list[float] = []
    prefill_ids: list[str] = []
    decode_ids: list[str] = []
    rejected = 0

    for rec in records:
        if rec.provenance is not EvidenceStatus.MEASURED or rec.scope != "serving_e2e":
            rejected += 1
            continue
        if rec.device.name != target.key and rec.device.name != target.slug:
            continue

        prompt_toks = rec.workload.seq_lens[0] if rec.workload.seq_lens else 512
        output_toks = rec.workload.seq_lens[1] if len(rec.workload.seq_lens) > 1 else 128
        batch = max(1, rec.workload.batch)

        # Ideal (efficiency=1.0) theoretical time for this measured shape.
        ideal = evaluate_roofline(
            target=target,
            backend=backend,
            arch=arch,
            quant=quant,
            prompt_tokens=prompt_toks,
            output_tokens=output_toks,
            batch=batch,
            prefill_efficiency=1.0,
            decode_efficiency=1.0,
        )
        if not ideal.feasible:
            continue

        if rec.metrics.ttft_p50_ms and rec.metrics.ttft_p50_ms > 0 and ideal.prefill_ms:
            prefill_ratios.append(_clamp_eff(ideal.prefill_ms / rec.metrics.ttft_p50_ms))
            prefill_ids.append(rec.id)

        if rec.metrics.itl_p50_ms and rec.metrics.itl_p50_ms > 0 and ideal.itl_p50_ms:
            decode_ratios.append(_clamp_eff(ideal.itl_p50_ms / rec.metrics.itl_p50_ms))
            decode_ids.append(rec.id)

    has_prefill = len(prefill_ratios) >= min_points
    has_decode = len(decode_ratios) >= min_points

    if not has_prefill and not has_decode:
        return CalibrationReport(
            target_key=target.key,
            backend_key=backend.key,
            prefill_efficiency=default_prefill,
            decode_efficiency=default_decode,
            efficiency_source="default",
            uncertainty_pct=DEFAULT_UNCERTAINTY_PCT,
            rejected_count=rejected,
        )

    return CalibrationReport(
        target_key=target.key,
        backend_key=backend.key,
        prefill_efficiency=round(statistics.median(prefill_ratios), 4)
        if has_prefill
        else default_prefill,
        decode_efficiency=round(statistics.median(decode_ratios), 4)
        if has_decode
        else default_decode,
        efficiency_source="calibrated",
        uncertainty_pct=CALIBRATED_UNCERTAINTY_PCT
        if (has_prefill and has_decode)
        else (DEFAULT_UNCERTAINTY_PCT + CALIBRATED_UNCERTAINTY_PCT) / 2.0,
        prefill_record_ids=tuple(prefill_ids) if has_prefill else (),
        decode_record_ids=tuple(decode_ids) if has_decode else (),
        rejected_count=rejected,
    )


__all__ = [
    "CALIBRATED_UNCERTAINTY_PCT",
    "DEFAULT_UNCERTAINTY_PCT",
    "CalibrationReport",
    "calibrate_efficiencies",
]
