"""Roofline simulation engine: hardware physics -> labelled ``modelled`` evidence."""

from __future__ import annotations

from paretoplanner.simulate.calibrate import (
    CALIBRATED_UNCERTAINTY_PCT,
    DEFAULT_UNCERTAINTY_PCT,
    CalibrationReport,
    calibrate_efficiencies,
)
from paretoplanner.simulate.composite import (
    CompositeCurvePoint,
    EnterpriseCompositeCurve,
    simulate_enterprise_curve,
    swap_environment_hardware,
)
from paretoplanner.simulate.efficiencies import (
    EfficiencyBasis,
    StageEfficiencies,
    stage_efficiencies,
)
from paretoplanner.simulate.engine import MODEL_ARCH_PRESETS, resolve_model_arch, simulate
from paretoplanner.simulate.partition import (
    InfeasiblePartitionError,
    PartitionPlan,
    StagePlacement,
    partition_prefill_decode,
)
from paretoplanner.simulate.quant import QUANT_FORMATS, QuantFormat, get_quant_format
from paretoplanner.simulate.roofline import (
    ITL_P95_MULTIPLIER,
    TTFT_P95_MULTIPLIER,
    VRAM_USABLE_FRACTION,
    RooflineResult,
    evaluate_roofline,
)

__all__ = [
    "CALIBRATED_UNCERTAINTY_PCT",
    "EfficiencyBasis",
    "DEFAULT_UNCERTAINTY_PCT",
    "ITL_P95_MULTIPLIER",
    "MODEL_ARCH_PRESETS",
    "QUANT_FORMATS",
    "TTFT_P95_MULTIPLIER",
    "VRAM_USABLE_FRACTION",
    "CalibrationReport",
    "CompositeCurvePoint",
    "EnterpriseCompositeCurve",
    "InfeasiblePartitionError",
    "PartitionPlan",
    "QuantFormat",
    "RooflineResult",
    "StageEfficiencies",
    "StagePlacement",
    "calibrate_efficiencies",
    "evaluate_roofline",
    "get_quant_format",
    "partition_prefill_decode",
    "resolve_model_arch",
    "simulate",
    "simulate_enterprise_curve",
    "stage_efficiencies",
    "swap_environment_hardware",
]
