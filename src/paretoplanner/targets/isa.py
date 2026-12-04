"""ISA targets: the silicon a number came from, with its evidence status.

A hardware name alone does not identify a benchmark any more than a model name
does. Two things this module refuses to conflate:

* **The datasheet is not the measurement.** Peak FLOP/s, bandwidth, TDP and
  street price come from vendor documents. Running *any* harness on an A100 does
  not make its datasheet ``measured`` — it makes the *run* measured.
* **``arch_ready`` is not silicon.** Announced architecture (Rubin, a Qualcomm
  NPU with no SDK path in our image) may be modelled but never measured. The
  validator enforces it structurally, so the rule cannot decay into prose.

Backend availability is *probed*, not declared: LiteRT-LM raises at construction
when a backend is unavailable on the host (``Backend.NPU()`` on darwin), so a
static capability table would be wrong on most machines. See
``paretoplanner.edge.capabilities``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from paretoplanner.evidence import EvidenceStatus


class ISA(StrEnum):
    """The instruction set / accelerator class a kernel actually runs on."""

    CUDA = "cuda"
    ROCM = "rocm"
    ONEAPI = "oneapi"
    METAL = "metal"
    VULKAN = "vulkan"
    SYCL = "sycl"
    NEON = "neon"
    AVX = "avx"
    NPU = "npu"
    CPU = "cpu"


class MemKind(StrEnum):
    HBM = "hbm"
    GDDR = "gddr"
    LPDDR = "lpddr"
    UNIFIED = "unified"
    DDR = "ddr"


class DeviceClass(StrEnum):
    """Coarse form factor. Drives which execution plane can reach the device."""

    DATACENTER = "datacenter"
    WORKSTATION = "workstation"
    MOBILE = "mobile"
    EDGE = "edge"
    CPU_ONLY = "cpu_only"


@dataclass(frozen=True)
class ISATarget:
    """One accelerator (or CPU class) as a modelling target.

    ``peak_flops`` and ``mem_bandwidth_gbs`` describe the *datasheet*. Their
    status lives in ``status``; whether a record built on this target is
    admissible is decided by ``EvidenceRecord.provenance``, and the two are
    related only through ``effective_input_trust``.
    """

    vendor: str
    family: str
    slug: str
    isa: ISA
    device_class: DeviceClass = DeviceClass.DATACENTER
    mem_kind: MemKind = MemKind.HBM
    # dtype -> FLOP/s
    peak_flops: Mapping[str, float] = field(default_factory=dict)
    mem_bandwidth_gbs: float = 0.0
    mem_capacity_gb: float = 0.0
    smem_kb: int = 0
    interconnect: str = ""
    power_w: float = 0.0
    street_usd: float | None = None
    compute_capability: tuple[int, int] | None = None
    status: EvidenceStatus = EvidenceStatus.VENDOR_CLAIM
    source: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        # A frozen dataclass holding a plain dict is still mutable through that
        # dict, so the "immutable target" guarantee would be a lie. Rebind to a
        # read-only mapping at construction.
        object.__setattr__(self, "peak_flops", MappingProxyType(dict(self.peak_flops)))

        if not self.slug or "/" in self.slug or " " in self.slug:
            raise ValueError(f"slug must be a simple token, got {self.slug!r}")
        if self.status is EvidenceStatus.MEASURED and not self.source.startswith("measured:"):
            raise ValueError(
                f"target {self.key!r} claims measured but its datasheet source is "
                f"{self.source!r}; a datasheet is never measured by a run"
            )

    @property
    def key(self) -> str:
        return f"{self.vendor}/{self.family}-{self.slug}"

    @property
    def has_silicon(self) -> bool:
        """False for announced architecture: model it, never claim it."""
        return self.status is not EvidenceStatus.ARCH_READY

    @property
    def ridge_point(self) -> float | None:
        """FP16 FLOP/byte at which this target stops being memory-bound.

        Below this arithmetic intensity a kernel is bandwidth-limited, above it
        compute-limited. ``None`` when the datasheet lacks FP16 or bandwidth,
        which is honest: those targets cannot be placed on a roofline at all.
        """
        flops = self.peak_flops.get("fp16")
        if not flops or self.mem_bandwidth_gbs <= 0:
            return None
        return flops / (self.mem_bandwidth_gbs * 1e9)

    def supports(self, isa: ISA) -> bool:
        return self.isa is isa


__all__ = [
    "DeviceClass",
    "ISA",
    "ISATarget",
    "MemKind",
]
