"""Typed cloud-GPU & edge machine catalogue (SkyPilot-compatible schema, Spec 13 / PR #29).

Replaces hardcoded instance-family dictionaries and per-GPU host-resource branches with typed
Pydantic models (:class:`MachineSpec`, :class:`GpuCatalogueEntry`). Host CPU/RAM budgets per GPU
are derived directly from the machine's ``vcpu_count``, ``host_ram_gb``, ``gpu_count``, and
Kubernetes allocatable headroom — never hardcoded magic numbers.

Supports loading external SkyPilot catalog CSVs (``https://github.com/skypilot-org/skypilot-catalog``)
via :func:`load_skypilot_catalog_csv` so new cloud GPU shapes can be ingested as data.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from paretoplanner.runtime.kv_cache import Provenance
from paretoplanner.targets import get as get_target

CloudProvider = Literal["aws", "gcp", "azure", "scaleway", "byok", "edge"]

#: Default Kubernetes kubelet/system reservation ratio (leaves ~80% allocatable for user pods).
DEFAULT_K8S_ALLOCATABLE_RATIO = 0.80


class MachineSpec(BaseModel):
    """Typed cloud VM or edge host specification (aligned with SkyPilot catalog columns).

    Attributes:
        cloud_provider: Hosting provider (``aws | gcp | azure | scaleway | byok | edge``).
        instance_type: Cloud SKU or device name (for example ``"g2-standard-4"``).
        vcpu_count: Total host vCPUs (``>= 1``).
        host_ram_gb: Total host RAM in decimal GB (``> 0``).
        gpu_count: Accelerators attached to one node (``>= 1``).
        gpu_vendor: Accelerator vendor (``nvidia | amd | apple | qualcomm``).
        allocatable_ratio: Fraction of host CPU/RAM schedulable by Kubernetes pods.
        provenance: Trust tier of the catalog row (default ``"vendor_claim"``).
    """

    model_config = ConfigDict(frozen=True)

    cloud_provider: CloudProvider
    instance_type: str = Field(min_length=1)
    vcpu_count: int = Field(ge=1)
    host_ram_gb: float = Field(gt=0.0)
    gpu_count: int = Field(ge=1)
    gpu_vendor: str = Field(min_length=1)
    allocatable_ratio: float = Field(default=DEFAULT_K8S_ALLOCATABLE_RATIO, gt=0.0, le=1.0)
    provenance: Provenance = "vendor_claim"

    @property
    def allocatable_cpu_millicores_per_gpu(self) -> int:
        """Schedulable host CPU millicores per GPU, rounded down to a 500m step."""
        raw = (self.vcpu_count * 1000.0 * self.allocatable_ratio) / self.gpu_count
        return max(500, int(math.floor(raw / 500.0) * 500))

    @property
    def allocatable_memory_mb_per_gpu(self) -> int:
        """Schedulable host RAM in MB per GPU, rounded down to a 1024 MB step."""
        raw = (self.host_ram_gb * 1000.0 * self.allocatable_ratio) / self.gpu_count
        return max(1024, int(math.floor(raw / 1024.0) * 1024))


class GpuCatalogueEntry(BaseModel):
    """Mapping from an ``ISATarget`` key to its typed cloud/BYOK :class:`MachineSpec` list."""

    model_config = ConfigDict(frozen=True)

    target_key: str = Field(min_length=1)
    gpu_vendor: str = Field(min_length=1)
    gpu_resource_key: str = Field(min_length=1)
    machines: tuple[MachineSpec, ...] = Field(min_length=1)
    provenance: Provenance = "vendor_claim"

    @property
    def instance_families(self) -> tuple[str, ...]:
        """Ordered tuple of cloud instance types for this target."""
        return tuple(m.instance_type for m in self.machines)

    @property
    def default_machine(self) -> MachineSpec:
        """Primary (smallest/baseline) machine shape used to size per-GPU pod requests."""
        return self.machines[0]


#: Built-in typed machine catalogue (vendor_claim, aligned with SkyPilot v7 catalog specs).
GPU_CATALOGUE: dict[str, GpuCatalogueEntry] = {
    "nvidia/ada-l4": GpuCatalogueEntry(
        target_key="nvidia/ada-l4",
        gpu_vendor="nvidia",
        gpu_resource_key="nvidia.com/gpu",
        machines=(
            MachineSpec(
                cloud_provider="gcp",
                instance_type="g2-standard-4",
                vcpu_count=4,
                host_ram_gb=16.0,
                gpu_count=1,
                gpu_vendor="nvidia",
            ),
            MachineSpec(
                cloud_provider="aws",
                instance_type="g6.xlarge",
                vcpu_count=4,
                host_ram_gb=16.0,
                gpu_count=1,
                gpu_vendor="nvidia",
            ),
            MachineSpec(
                cloud_provider="aws",
                instance_type="g6.12xlarge",
                vcpu_count=48,
                host_ram_gb=192.0,
                gpu_count=4,
                gpu_vendor="nvidia",
            ),
            MachineSpec(
                cloud_provider="gcp",
                instance_type="g2-standard-48",
                vcpu_count=48,
                host_ram_gb=192.0,
                gpu_count=4,
                gpu_vendor="nvidia",
            ),
        ),
    ),
    "nvidia/ampere-a100-40gb": GpuCatalogueEntry(
        target_key="nvidia/ampere-a100-40gb",
        gpu_vendor="nvidia",
        gpu_resource_key="nvidia.com/gpu",
        machines=(
            MachineSpec(
                cloud_provider="gcp",
                instance_type="a2-highgpu-1g",
                vcpu_count=12,
                host_ram_gb=85.0,
                gpu_count=1,
                gpu_vendor="nvidia",
            ),
            MachineSpec(
                cloud_provider="gcp",
                instance_type="a2-highgpu-8g",
                vcpu_count=96,
                host_ram_gb=680.0,
                gpu_count=8,
                gpu_vendor="nvidia",
            ),
            MachineSpec(
                cloud_provider="aws",
                instance_type="p4d.24xlarge",
                vcpu_count=96,
                host_ram_gb=1152.0,
                gpu_count=8,
                gpu_vendor="nvidia",
            ),
        ),
    ),
    "nvidia/hopper-h100-sxm": GpuCatalogueEntry(
        target_key="nvidia/hopper-h100-sxm",
        gpu_vendor="nvidia",
        gpu_resource_key="nvidia.com/gpu",
        machines=(
            MachineSpec(
                cloud_provider="gcp",
                instance_type="a3-highgpu-8g",
                vcpu_count=208,
                host_ram_gb=1872.0,
                gpu_count=8,
                gpu_vendor="nvidia",
            ),
            MachineSpec(
                cloud_provider="aws",
                instance_type="p5.48xlarge",
                vcpu_count=192,
                host_ram_gb=2048.0,
                gpu_count=8,
                gpu_vendor="nvidia",
            ),
            MachineSpec(
                cloud_provider="scaleway",
                instance_type="scw-h100-sxm",
                vcpu_count=16,
                host_ram_gb=128.0,
                gpu_count=1,
                gpu_vendor="nvidia",
            ),
        ),
    ),
    "nvidia/blackwell-b200": GpuCatalogueEntry(
        target_key="nvidia/blackwell-b200",
        gpu_vendor="nvidia",
        gpu_resource_key="nvidia.com/gpu",
        machines=(
            MachineSpec(
                cloud_provider="gcp",
                instance_type="a4-highgpu-8g",
                vcpu_count=224,
                host_ram_gb=3968.0,
                gpu_count=8,
                gpu_vendor="nvidia",
            ),
            MachineSpec(
                cloud_provider="aws",
                instance_type="p6-b200",
                vcpu_count=192,
                host_ram_gb=2048.0,
                gpu_count=8,
                gpu_vendor="nvidia",
            ),
        ),
    ),
    "amd/cdna3-mi300x": GpuCatalogueEntry(
        target_key="amd/cdna3-mi300x",
        gpu_vendor="amd",
        gpu_resource_key="amd.com/gpu",
        machines=(
            MachineSpec(
                cloud_provider="byok",
                instance_type="byok-rocm-mi300x",
                vcpu_count=128,
                host_ram_gb=1024.0,
                gpu_count=8,
                gpu_vendor="amd",
            ),
        ),
    ),
    "amd/cdna4-mi355x": GpuCatalogueEntry(
        target_key="amd/cdna4-mi355x",
        gpu_vendor="amd",
        gpu_resource_key="amd.com/gpu",
        machines=(
            MachineSpec(
                cloud_provider="byok",
                instance_type="byok-rocm-mi355x",
                vcpu_count=128,
                host_ram_gb=1536.0,
                gpu_count=8,
                gpu_vendor="amd",
            ),
        ),
    ),
}


def lookup_gpu_catalogue(target_key: str) -> GpuCatalogueEntry:
    """Resolve a typed :class:`GpuCatalogueEntry` for ``target_key``.

    Falls back cleanly to a synthesized BYOK entry from :func:`paretoplanner.targets.get` when a
    preset is not yet listed in :data:`GPU_CATALOGUE`.
    """
    if target_key in GPU_CATALOGUE:
        return GPU_CATALOGUE[target_key]
    target = get_target(target_key)
    resource_key = "nvidia.com/gpu" if target.vendor == "nvidia" else f"{target.vendor}.com/gpu"
    fallback_machine = MachineSpec(
        cloud_provider="byok",
        instance_type=f"custom-{target.slug}",
        vcpu_count=8,
        host_ram_gb=32.0,
        gpu_count=1,
        gpu_vendor=target.vendor,
    )
    return GpuCatalogueEntry(
        target_key=target.key,
        gpu_vendor=target.vendor,
        gpu_resource_key=resource_key,
        machines=(fallback_machine,),
    )


def derive_host_resources_per_gpu(
    target_key: str,
    *,
    machine: MachineSpec | None = None,
) -> tuple[int, int]:
    """Derive ``(cpu_millicores, memory_mb)`` per GPU from the catalogue :class:`MachineSpec`."""
    spec = machine or lookup_gpu_catalogue(target_key).default_machine
    return spec.allocatable_cpu_millicores_per_gpu, spec.allocatable_memory_mb_per_gpu


def load_skypilot_catalog_csv(
    csv_path: str | Path,
    *,
    cloud_provider: CloudProvider,
    accelerator_filter: str | None = None,
    gpu_vendor: str = "nvidia",
) -> tuple[MachineSpec, ...]:
    """Load :class:`MachineSpec` entries from a SkyPilot-format CSV catalog file.

    Expected columns (matching ``skypilot-org/skypilot-catalog``): ``InstanceType``, ``vCPUs``,
    ``MemoryGiB``, ``AcceleratorName``, ``AcceleratorCount``.
    """
    specs: list[MachineSpec] = []
    with Path(csv_path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            accel = (row.get("AcceleratorName") or "").strip()
            if not accel:
                continue
            if accelerator_filter and accel.lower() != accelerator_filter.lower():
                continue
            try:
                vcpus = int(float(row["vCPUs"]))
                mem_gib = float(row["MemoryGiB"])
                gpus = int(float(row["AcceleratorCount"]))
                instance_type = row["InstanceType"].strip()
            except (KeyError, ValueError):
                continue
            if vcpus < 1 or mem_gib <= 0 or gpus < 1 or not instance_type:
                continue
            specs.append(
                MachineSpec(
                    cloud_provider=cloud_provider,
                    instance_type=instance_type,
                    vcpu_count=vcpus,
                    host_ram_gb=round(mem_gib * (1024**3) / 1e9, 2),
                    gpu_count=gpus,
                    gpu_vendor=gpu_vendor,
                )
            )
    return tuple(specs)


__all__ = [
    "CloudProvider",
    "DEFAULT_K8S_ALLOCATABLE_RATIO",
    "GPU_CATALOGUE",
    "GpuCatalogueEntry",
    "MachineSpec",
    "derive_host_resources_per_gpu",
    "load_skypilot_catalog_csv",
    "lookup_gpu_catalogue",
]
