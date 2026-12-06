"""The target catalogue.

Every entry carries a ``source``. Two rules hold throughout:

1. **Datasheets are vendor claims.** Even for hardware we have measured *on*, the
   peak-FLOP/s and bandwidth numbers come from the vendor, so the target status
   is ``vendor_claim``. The *run* is what gets ``measured``.
2. **Announced architecture is ``arch_ready``.** It can be modelled; the
   ``ISATarget`` validator forbids ever marking it measured.

FLOP/s figures are dense (non-sparse) FP16/BF16 tensor throughput where the
vendor publishes it, because sparse and dense numbers differ by 2x and mixing
them silently is a classic way to manufacture a fake speedup.
"""

from __future__ import annotations

from paretoplanner.evidence import EvidenceStatus
from paretoplanner.targets.isa import ISA, DeviceClass, ISATarget, MemKind

_NVIDIA_SPECS = "https://www.nvidia.com/en-us/data-center/"
_AMD_SPECS = "https://www.amd.com/en/products/accelerators/instinct.html"
_APPLE_SPECS = "https://www.apple.com/mac/"
_APPLE_MOBILE_SPECS = "https://www.apple.com/iphone/"
_INTEL_SPECS = "https://www.intel.com/content/www/us/en/products/details/discrete-gpus.html"
_QUALCOMM_SPECS = "https://www.qualcomm.com/products/mobile/snapdragon"

#: Datacenter and workstation accelerators.
_DATACENTER: tuple[ISATarget, ...] = (
    ISATarget(
        vendor="nvidia",
        family="ada",
        slug="l4",
        isa=ISA.CUDA,
        mem_kind=MemKind.GDDR,
        peak_flops={"fp16": 121e12, "fp32": 30.3e12, "fp8": 242e12},
        mem_bandwidth_gbs=300.0,
        mem_capacity_gb=24.0,
        smem_kb=128,
        interconnect="PCIe Gen4",
        power_w=72.0,
        compute_capability=(8, 9),
        status=EvidenceStatus.VENDOR_CLAIM,
        source=_NVIDIA_SPECS,
        notes="Decode-pool card. GDDR6, not HBM: calling its 300 GB/s 'HBM' "
        "overstates the roofline reference.",
    ),
    ISATarget(
        vendor="nvidia",
        family="ampere",
        slug="a100-40gb",
        isa=ISA.CUDA,
        peak_flops={"fp16": 312e12, "fp32": 19.5e12, "bf16": 312e12},
        mem_bandwidth_gbs=1555.0,
        mem_capacity_gb=40.0,
        smem_kb=164,
        interconnect="NVLink 3",
        power_w=400.0,
        compute_capability=(8, 0),
        source=_NVIDIA_SPECS,
        notes="Where the ohlala L0 kernel evidence was produced. Datasheet only; "
        "the kernel timings are measured, these numbers are not.",
    ),
    ISATarget(
        vendor="nvidia",
        family="hopper",
        slug="h100-sxm",
        isa=ISA.CUDA,
        peak_flops={"fp16": 989e12, "bf16": 989e12, "fp8": 1979e12, "fp32": 67e12},
        mem_bandwidth_gbs=3350.0,
        mem_capacity_gb=80.0,
        smem_kb=228,
        interconnect="NVLink 4",
        power_w=700.0,
        compute_capability=(9, 0),
        source=_NVIDIA_SPECS,
        notes="Prefill pool. cuTe flash attention requires compute capability >= 8.0.",
    ),
    ISATarget(
        vendor="nvidia",
        family="blackwell",
        slug="b200",
        isa=ISA.CUDA,
        peak_flops={"fp16": 2250e12, "bf16": 2250e12, "fp8": 4500e12, "fp4": 9000e12},
        mem_bandwidth_gbs=8000.0,
        mem_capacity_gb=180.0,
        smem_kb=228,
        interconnect="NVLink 5",
        power_w=1000.0,
        compute_capability=(10, 0),
        source=_NVIDIA_SPECS,
        notes="NVFP4 requires block-16 microscaling (4.5 bits/weight), so the "
        "weight-read speedup over FP8 is 8/4.5 = 1.78x, not 2x.",
    ),
    ISATarget(
        vendor="nvidia",
        family="rubin",
        slug="cpx",
        isa=ISA.CUDA,
        status=EvidenceStatus.ARCH_READY,
        source="https://www.nvidia.com/en-us/data-center/ (roadmap; announced)",
        notes="Announced next-generation architecture. No silicon exists to "
        "measure, so this is modelled-only by construction.",
    ),
    ISATarget(
        vendor="amd",
        family="cdna3",
        slug="mi300x",
        isa=ISA.ROCM,
        peak_flops={"fp16": 1307e12, "bf16": 1307e12, "fp8": 2615e12, "fp32": 163e12},
        mem_bandwidth_gbs=5300.0,
        mem_capacity_gb=192.0,
        smem_kb=64,
        interconnect="Infinity Fabric",
        power_w=750.0,
        source=_AMD_SPECS,
        notes="Only SPX partitioning is supported by Slurm AutoDetect=amd.",
    ),
    ISATarget(
        vendor="amd",
        family="cdna4",
        slug="mi355x",
        isa=ISA.ROCM,
        peak_flops={"fp16": 2500e12, "bf16": 2500e12, "fp8": 5000e12, "fp4": 10000e12},
        mem_bandwidth_gbs=8000.0,
        mem_capacity_gb=288.0,
        smem_kb=64,
        interconnect="Infinity Fabric",
        power_w=1000.0,
        source=_AMD_SPECS,
    ),
    ISATarget(
        vendor="intel",
        family="battlemage",
        slug="b70",
        isa=ISA.ONEAPI,
        peak_flops={"fp16": 230e12, "bf16": 230e12, "fp8": 460e12},
        mem_bandwidth_gbs=456.0,
        mem_capacity_gb=24.0,
        interconnect="PCIe Gen5",
        power_w=300.0,
        source=_INTEL_SPECS,
        notes="The coverage differentiator: no vLLM path exists on oneAPI.",
    ),
)

#: Apple silicon. Unified memory means the bandwidth figure describes the whole
#: chip, not a separate VRAM pool, so capacity and bandwidth must be read
#: together or the roofline is wrong.
_APPLE: tuple[ISATarget, ...] = (
    ISATarget(
        vendor="apple",
        family="m3",
        slug="max",
        isa=ISA.METAL,
        device_class=DeviceClass.WORKSTATION,
        mem_kind=MemKind.UNIFIED,
        peak_flops={"fp16": 28.4e12, "fp32": 14.2e12},
        mem_bandwidth_gbs=400.0,
        mem_capacity_gb=36.0,
        power_w=80.0,
        source=_APPLE_SPECS,
        notes="Unified memory: weights and KV share one pool with the OS.",
    ),
    ISATarget(
        vendor="apple",
        family="m4",
        slug="pro",
        isa=ISA.METAL,
        device_class=DeviceClass.WORKSTATION,
        mem_kind=MemKind.UNIFIED,
        peak_flops={"fp16": 38.0e12, "fp32": 19.0e12},
        mem_bandwidth_gbs=273.0,
        mem_capacity_gb=24.0,
        power_w=60.0,
        source=_APPLE_SPECS,
    ),
    ISATarget(
        vendor="apple",
        family="m4",
        slug="max",
        isa=ISA.METAL,
        device_class=DeviceClass.WORKSTATION,
        mem_kind=MemKind.UNIFIED,
        peak_flops={"fp16": 68.0e12, "fp32": 34.0e12},
        mem_bandwidth_gbs=546.0,
        mem_capacity_gb=64.0,
        power_w=90.0,
        source=_APPLE_SPECS,
    ),
    ISATarget(
        vendor="apple",
        family="a18",
        slug="pro",
        isa=ISA.METAL,
        device_class=DeviceClass.MOBILE,
        mem_kind=MemKind.UNIFIED,
        peak_flops={"fp16": 2.1e12, "fp32": 1.05e12},
        mem_bandwidth_gbs=60.0,
        mem_capacity_gb=8.0,
        power_w=5.0,
        status=EvidenceStatus.ARCH_READY,
        source=_APPLE_MOBILE_SPECS,
        notes="iPhone-class. MLX (mlx-swift) targets the GPU through Metal; one 8 GB unified "
        "pool is shared with the OS, so usable KV is far below 8 GB. arch_ready: no measured "
        "MLX-on-iPhone path exists in this repo.",
    ),
)

#: Mobile and edge. Qualcomm is the vendor the evidence schema previously could
#: only name as a string.
_MOBILE: tuple[ISATarget, ...] = (
    ISATarget(
        vendor="qualcomm",
        family="snapdragon-8gen2",
        slug="adreno-740",
        isa=ISA.NPU,
        device_class=DeviceClass.MOBILE,
        mem_kind=MemKind.LPDDR,
        peak_flops={"int8": 36e12},
        mem_bandwidth_gbs=64.0,
        mem_capacity_gb=16.0,
        power_w=12.0,
        status=EvidenceStatus.ARCH_READY,
        source=_QUALCOMM_SPECS,
        notes="Targeted through QAIRT/QNN (Hexagon HTP) or a LiteRT NPU delegate. "
        "No SDK path in the current image, so arch_ready.",
    ),
    ISATarget(
        vendor="qualcomm",
        family="snapdragon-8gen3",
        slug="adreno-750",
        isa=ISA.NPU,
        device_class=DeviceClass.MOBILE,
        mem_kind=MemKind.LPDDR,
        peak_flops={"int8": 45e12},
        mem_bandwidth_gbs=76.8,
        mem_capacity_gb=24.0,
        power_w=12.0,
        status=EvidenceStatus.ARCH_READY,
        source=_QUALCOMM_SPECS,
        notes="Hexagon NPU; AI Hub Workbench proxies are always measured on the NPU.",
    ),
)

_CPU: tuple[ISATarget, ...] = (
    ISATarget(
        vendor="generic",
        family="x86",
        slug="avx512",
        isa=ISA.AVX,
        device_class=DeviceClass.CPU_ONLY,
        mem_kind=MemKind.DDR,
        peak_flops={"fp32": 0.8e12},
        mem_bandwidth_gbs=80.0,
        mem_capacity_gb=256.0,
        power_w=200.0,
        source="vendor platform documentation",
        notes="CPU is a peer backend, not a fallback. Guards QuickScale's "
        "break-even argument for CPU offload.",
    ),
    ISATarget(
        vendor="generic",
        family="arm",
        slug="neon",
        isa=ISA.NEON,
        device_class=DeviceClass.CPU_ONLY,
        mem_kind=MemKind.LPDDR,
        peak_flops={"fp32": 0.1e12},
        mem_bandwidth_gbs=68.0,
        mem_capacity_gb=16.0,
        power_w=8.0,
        source="vendor platform documentation",
        notes="Raspberry Pi 5 class: LiteRT-LM CPU-only, no GPU backend in the matrix.",
    ),
)

ALL_TARGETS: tuple[ISATarget, ...] = (*_DATACENTER, *_APPLE, *_MOBILE, *_CPU)

#: Keyed lookup. Construction raises on a duplicate key, so a copy-paste slip in
#: the catalogue above fails loudly instead of silently shadowing an entry.
TARGETS: dict[str, ISATarget] = {}
for _t in ALL_TARGETS:
    if _t.key in TARGETS:
        raise ValueError(f"duplicate target key {_t.key!r} in the catalogue")
    TARGETS[_t.key] = _t
del _t


def get(key: str) -> ISATarget:
    try:
        return TARGETS[key]
    except KeyError:
        raise KeyError(f"unknown target {key!r}; have {sorted(TARGETS)}") from None


def by_status(status) -> list[ISATarget]:
    return [t for t in ALL_TARGETS if t.status == status]


def by_isa(isa: ISA) -> list[ISATarget]:
    return [t for t in ALL_TARGETS if t.isa is isa]


def by_device_class(device_class: DeviceClass) -> list[ISATarget]:
    return [t for t in ALL_TARGETS if t.device_class is device_class]


__all__ = [
    "ALL_TARGETS",
    "TARGETS",
    "by_device_class",
    "by_isa",
    "by_status",
    "get",
]
