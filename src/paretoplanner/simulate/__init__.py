"""Roofline simulation engine: hardware physics -> labelled ``modelled`` evidence."""

from __future__ import annotations

from .calibrate import (
    CALIBRATED_UNCERTAINTY_PCT,
    DEFAULT_UNCERTAINTY_PCT,
    CalibrationReport,
    calibrate_efficiencies,
)
from .engine import MODEL_ARCH_PRESETS, resolve_model_arch, simulate
from .partition import (
    InfeasiblePartitionError,
    PartitionPlan,
    StagePlacement,
    partition_prefill_decode,
)
from .quant import QUANT_FORMATS, QuantFormat, get_quant_format
from .roofline import (
    ITL_P95_MULTIPLIER,
    TTFT_P95_MULTIPLIER,
    VRAM_USABLE_FRACTION,
    RooflineResult,
    evaluate_roofline,
)

__all__ = [
    "CALIBRATED_UNCERTAINTY_PCT",
    "DEFAULT_UNCERTAINTY_PCT",
    "ITL_P95_MULTIPLIER",
    "MODEL_ARCH_PRESETS",
    "QUANT_FORMATS",
    "TTFT_P95_MULTIPLIER",
    "VRAM_USABLE_FRACTION",
    "CalibrationReport",
    "InfeasiblePartitionError",
    "PartitionPlan",
    "QuantFormat",
    "RooflineResult",
    "StagePlacement",
    "calibrate_efficiencies",
    "evaluate_roofline",
    "get_quant_format",
    "partition_prefill_decode",
    "resolve_model_arch",
    "simulate",
]
