"""Targets: silicon, the SDK that drove it, and what backs each claim."""

from __future__ import annotations

from paretoplanner.targets.backends import (
    ALL_BACKENDS,
    BACKENDS,
    DType,
    QuantId,
    ResolutionVerdict,
    RuntimeBackend,
    backends_for_isa,
    get_backend,
    resolve,
)
from paretoplanner.targets.gpu_adapters import (
    ALL_GPU_ADAPTERS,
    GPU_ADAPTERS,
    AdapterCompatibility,
    AdapterPortKind,
    GpuAdapterSpec,
    GpuStackTier,
    adapters_for_target,
    check_adapter_compatibility,
    get_gpu_adapter,
    stack_plan_for_target,
)
from paretoplanner.targets.isa import ISA, DeviceClass, ISATarget, MemKind
from paretoplanner.targets.presets import (
    ALL_TARGETS,
    TARGETS,
    by_device_class,
    by_isa,
    by_status,
    get,
)
from paretoplanner.targets.probes import (
    PROBES,
    ProbeResult,
    device_info_from_probe,
    probe_all,
    probe_isa,
)

__all__ = [
    "ALL_BACKENDS",
    "ALL_GPU_ADAPTERS",
    "ALL_TARGETS",
    "AdapterCompatibility",
    "AdapterPortKind",
    "BACKENDS",
    "DType",
    "GPU_ADAPTERS",
    "GpuAdapterSpec",
    "GpuStackTier",
    "TARGETS",
    "DeviceClass",
    "ISA",
    "ISATarget",
    "MemKind",
    "PROBES",
    "ProbeResult",
    "QuantId",
    "ResolutionVerdict",
    "RuntimeBackend",
    "adapters_for_target",
    "backends_for_isa",
    "by_device_class",
    "by_isa",
    "by_status",
    "check_adapter_compatibility",
    "device_info_from_probe",
    "get",
    "get_backend",
    "get_gpu_adapter",
    "probe_all",
    "probe_isa",
    "resolve",
    "stack_plan_for_target",
]
