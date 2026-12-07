"""Published standards: the vendor-neutral contracts ParetoPlanner defines and versions.

A module lives here only when it is something other tools and vendors are expected to *adapt to*
(not merely consume). Everything in this package carries an explicit standard id and version and
follows an **additive-only** evolution policy, so downstream adapters cannot be broken by a patch
release.

Current standards:

* :mod:`paretoplanner.standards.stage_intent` — the cross-vendor pipeline-stage vocabulary
  (``prefill`` / ``decode`` / ``preprocess`` / ``postprocess`` / ``etl``), published as
  ``paretoplanner.stage-intent`` v1.
"""

from __future__ import annotations

from paretoplanner.standards.kernel_backends import (
    BACKEND_PREFERENCE,
    KERNEL_BACKENDS,
    KERNEL_SUBMODULES,
    KernelBackendAvailability,
    KernelBackendSpec,
    KernelBackendStageMapping,
    KernelBackendUnavailable,
    KernelHardwareVerdict,
    hardware_supports_backend,
    has_submodule,
    host_platform_tag,
    kernel_generation_for,
    kernel_submodules,
    load_kernel_backend,
    load_kernel_submodule,
    platform_supports_backend,
    probe_kernel_backend,
    rank_backends_for_target,
    register_kernel_backends,
    resolve_stage_callable,
    resolve_symbol,
    stage_intent_of_symbol,
    stage_intents_of_symbol,
    stage_symbols_for,
)
from paretoplanner.standards.stage_intent import (
    STAGE_INTENT_SPEC,
    STAGE_INTENT_STABILITY_POLICY,
    STAGE_INTENT_STANDARD_ID,
    STAGE_INTENT_STANDARD_VERSION,
    VENDOR_STAGE_MAPPINGS,
    StageBound,
    StageIntent,
    StageIntentSpec,
    VendorStageMapping,
    assert_vendor_coverage,
    missing_intents,
    register_vendor_mapping,
    stage_intent_schema,
    stage_intent_spec,
    vendor_mapping,
)

__all__ = [
    "BACKEND_PREFERENCE",
    "KERNEL_BACKENDS",
    "KERNEL_SUBMODULES",
    "KernelBackendAvailability",
    "KernelBackendSpec",
    "KernelBackendStageMapping",
    "KernelBackendUnavailable",
    "KernelHardwareVerdict",
    "STAGE_INTENT_SPEC",
    "STAGE_INTENT_STABILITY_POLICY",
    "STAGE_INTENT_STANDARD_ID",
    "STAGE_INTENT_STANDARD_VERSION",
    "VENDOR_STAGE_MAPPINGS",
    "StageBound",
    "StageIntent",
    "StageIntentSpec",
    "VendorStageMapping",
    "assert_vendor_coverage",
    "hardware_supports_backend",
    "has_submodule",
    "host_platform_tag",
    "kernel_generation_for",
    "kernel_submodules",
    "load_kernel_backend",
    "load_kernel_submodule",
    "missing_intents",
    "platform_supports_backend",
    "probe_kernel_backend",
    "rank_backends_for_target",
    "register_kernel_backends",
    "resolve_stage_callable",
    "resolve_symbol",
    "stage_symbols_for",
    "register_vendor_mapping",
    "stage_intent_of_symbol",
    "stage_intents_of_symbol",
    "stage_intent_schema",
    "stage_intent_spec",
    "vendor_mapping",
]
