"""Runtime backend matrix: llama.cpp-style (backend, ISA, quant) compatibility.

Adopts llama.cpp's ``ggml-backend`` contract shape without re-writing C++
kernels per architecture: every serving engine or runtime declares the ISAs and
quantization formats it actually supports, plus baseline prefill/decode
efficiencies tagged with their ``EvidenceStatus``.

Resolving ``(target, backend, quant)`` is explicit and loud: an impossible
pairing (e.g. ``vllm`` on Apple Metal, or ``nvfp4`` on an Ampere A100) returns
``compatible=False`` with the exact reason rather than silently skipping or
producing a fabricated modelled point.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from paretoplanner.evidence import EvidenceStatus
from paretoplanner.targets.isa import ISA, ISATarget
from paretoplanner.targets.presets import get as get_target


class DType(StrEnum):
    """Canonical compute / activation dtypes shared across targets and simulation."""

    FP32 = "fp32"
    BF16 = "bf16"
    FP16 = "fp16"
    FP8 = "fp8"
    FP4 = "fp4"
    INT8 = "int8"
    INT16 = "int16"


class QuantId(StrEnum):
    """Canonical quantization identifiers shared across environments, targets, and simulate/.

    Never use bare ``"fp8"`` or ``"4bit"`` when the numerical format differs:
    ``fp8-e4m3`` (Hopper/Ada/CDNA3+), ``nvfp4`` (Blackwell microscaling, 4.5 bpw
    effective with group 16), ``gguf-q4_k_m``, and ``mlx-4bit-g64`` are distinct
    formats with distinct memory footprints and hardware requirements.
    """

    BF16 = "bf16"
    FP16 = "fp16"
    FP8_E4M3 = "fp8-e4m3"
    INT8 = "int8"
    INT4_AWQ = "int4-awq"
    INT4_GPTQ = "int4-gptq"
    NVFP4 = "nvfp4"
    GGUF_Q8_0 = "gguf-q8_0"
    GGUF_Q4_K_M = "gguf-q4_k_m"
    MLX_8BIT = "mlx-8bit"
    MLX_4BIT_G64 = "mlx-4bit-g64"
    QNN_W8A8 = "qnn-w8a8"
    QNN_W4A16 = "qnn-w4a16"


#: Minimum CUDA compute capability required for native hardware quant formats.
_CUDA_MIN_CC_FOR_QUANT: dict[QuantId, tuple[int, int]] = {
    QuantId.FP8_E4M3: (8, 9),  # Ada (8.9) / Hopper (9.0) / Blackwell (10.0)
    QuantId.NVFP4: (10, 0),  # Blackwell native microscaled FP4
}


@dataclass(frozen=True)
class RuntimeBackend:
    """One inference runtime / serving engine in the capability matrix."""

    key: str
    supports: tuple[ISA, ...]
    quant_formats: tuple[QuantId, ...]
    #: Default uncalibrated efficiency estimates (0..1) for prefill and decode.
    #: Always ``VENDOR_CLAIM`` until ``simulate/calibrate.py`` fits >=3 real rows.
    efficiency: Mapping[str, float] = field(default_factory=dict)
    status: EvidenceStatus = EvidenceStatus.VENDOR_CLAIM
    source: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "efficiency", MappingProxyType(dict(self.efficiency)))
        if not self.key or " " in self.key:
            raise ValueError(f"backend key must be a non-empty token, got {self.key!r}")
        for phase, val in self.efficiency.items():
            if not 0.0 < val <= 1.0:
                raise ValueError(
                    f"backend {self.key!r} efficiency[{phase!r}]={val} must be in (0, 1]"
                )

    def supports_isa(self, isa: ISA) -> bool:
        return isa in self.supports

    def supports_quant(self, quant: QuantId) -> bool:
        return quant in self.quant_formats


@dataclass(frozen=True)
class ResolutionVerdict:
    """Result of checking whether ``(target, backend, quant)`` is physically valid."""

    compatible: bool
    reason: str
    target_key: str
    backend_key: str
    quant: QuantId | None = None


_ALL_BACKENDS: tuple[RuntimeBackend, ...] = (
    # --- L2 Datacenter serving engines -----------------------------------
    RuntimeBackend(
        key="vllm",
        supports=(ISA.CUDA, ISA.ROCM, ISA.AVX, ISA.NEON),
        quant_formats=(
            QuantId.BF16,
            QuantId.FP16,
            QuantId.FP8_E4M3,
            QuantId.INT8,
            QuantId.INT4_AWQ,
            QuantId.INT4_GPTQ,
            QuantId.NVFP4,
        ),
        efficiency={"prefill": 0.55, "decode": 0.72},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="vLLM docs + InferenceX baseline estimates",
        notes="Primary L2 serving adapter; CUDA + ROCm + CPU backends.",
    ),
    RuntimeBackend(
        key="sglang",
        supports=(ISA.CUDA, ISA.ROCM),
        quant_formats=(
            QuantId.BF16,
            QuantId.FP16,
            QuantId.FP8_E4M3,
            QuantId.INT8,
            QuantId.INT4_AWQ,
            QuantId.NVFP4,
        ),
        efficiency={"prefill": 0.58, "decode": 0.74},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="SGLang RadixAttention docs + InferenceX baseline estimates",
        notes="High prefix-reuse serving engine.",
    ),
    RuntimeBackend(
        key="llmd",
        supports=(ISA.CUDA, ISA.ROCM, ISA.ONEAPI, ISA.METAL),
        quant_formats=(QuantId.BF16, QuantId.FP16, QuantId.FP8_E4M3, QuantId.INT8),
        efficiency={"prefill": 0.52, "decode": 0.70},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="zml/llmd upstream (Spec 02)",
        notes="ZML HTTP serving stack (distinct from CNCF llm-d router).",
    ),
    # --- llama.cpp-style per-ISA peer backends ---------------------------
    RuntimeBackend(
        key="llamacpp-cuda",
        supports=(ISA.CUDA,),
        quant_formats=(QuantId.FP16, QuantId.GGUF_Q8_0, QuantId.GGUF_Q4_K_M),
        efficiency={"prefill": 0.45, "decode": 0.78},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="ggml-cuda backend matrix",
    ),
    RuntimeBackend(
        key="llamacpp-rocm",
        supports=(ISA.ROCM,),
        quant_formats=(QuantId.FP16, QuantId.GGUF_Q8_0, QuantId.GGUF_Q4_K_M),
        efficiency={"prefill": 0.42, "decode": 0.72},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="ggml-hip backend matrix",
    ),
    RuntimeBackend(
        key="llamacpp-metal",
        supports=(ISA.METAL,),
        quant_formats=(QuantId.FP16, QuantId.GGUF_Q8_0, QuantId.GGUF_Q4_K_M),
        efficiency={"prefill": 0.48, "decode": 0.75},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="ggml-metal backend matrix",
    ),
    RuntimeBackend(
        key="llamacpp-sycl",
        supports=(ISA.ONEAPI, ISA.SYCL),
        quant_formats=(QuantId.FP16, QuantId.GGUF_Q8_0, QuantId.GGUF_Q4_K_M),
        efficiency={"prefill": 0.40, "decode": 0.68},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="ggml-sycl backend matrix",
    ),
    RuntimeBackend(
        key="llamacpp-vulkan",
        supports=(ISA.VULKAN, ISA.CUDA, ISA.ROCM, ISA.ONEAPI),
        quant_formats=(QuantId.FP16, QuantId.GGUF_Q8_0, QuantId.GGUF_Q4_K_M),
        efficiency={"prefill": 0.35, "decode": 0.62},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="ggml-vulkan portable backend matrix",
    ),
    RuntimeBackend(
        key="llamacpp-cpu",
        supports=(ISA.AVX, ISA.NEON, ISA.CPU),
        quant_formats=(QuantId.FP16, QuantId.GGUF_Q8_0, QuantId.GGUF_Q4_K_M),
        efficiency={"prefill": 0.30, "decode": 0.65},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="ggml-cpu SIMD backend matrix (peer target, not fallback)",
    ),
    # --- L4 Edge / mobile runtimes ---------------------------------------
    RuntimeBackend(
        key="mlx",
        supports=(ISA.METAL,),
        quant_formats=(QuantId.FP16, QuantId.BF16, QuantId.MLX_8BIT, QuantId.MLX_4BIT_G64),
        efficiency={"prefill": 0.52, "decode": 0.78},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="Apple MLX framework",
    ),
    RuntimeBackend(
        key="litert-lm",
        supports=(ISA.METAL, ISA.AVX, ISA.NEON, ISA.NPU, ISA.CPU),
        quant_formats=(QuantId.FP16, QuantId.INT8, QuantId.QNN_W4A16),
        efficiency={"prefill": 0.38, "decode": 0.60},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="Google AI Edge LiteRT-LM (litert-lm-api 0.20.0)",
    ),
    RuntimeBackend(
        key="qai-hub",
        supports=(ISA.NPU,),
        quant_formats=(QuantId.FP16, QuantId.QNN_W8A8, QuantId.QNN_W4A16),
        efficiency={"prefill": 0.45, "decode": 0.68},
        status=EvidenceStatus.ARCH_READY,
        source="Qualcomm AI Hub Workbench / QAIRT QNN (Spec 03)",
    ),
    RuntimeBackend(
        key="onnxruntime",
        supports=(ISA.CUDA, ISA.AVX, ISA.NEON, ISA.CPU, ISA.NPU),
        quant_formats=(QuantId.FP16, QuantId.INT8, QuantId.INT4_AWQ),
        efficiency={"prefill": 0.42, "decode": 0.64},
        status=EvidenceStatus.VENDOR_CLAIM,
        source="ONNX Runtime GenAI execution providers",
    ),
)

BACKENDS: Mapping[str, RuntimeBackend] = MappingProxyType({b.key: b for b in _ALL_BACKENDS})
ALL_BACKENDS: tuple[RuntimeBackend, ...] = _ALL_BACKENDS


def get_backend(key: str) -> RuntimeBackend:
    """Look up a runtime backend by key, failing loudly on typos."""
    try:
        return BACKENDS[key]
    except KeyError as exc:
        raise KeyError(
            f"unknown backend {key!r}; registered backends: {sorted(BACKENDS)}"
        ) from exc


def backends_for_isa(isa: ISA) -> tuple[RuntimeBackend, ...]:
    """All registered backends that can execute on ``isa``."""
    return tuple(b for b in ALL_BACKENDS if b.supports_isa(isa))


def resolve(
    target: str | ISATarget,
    backend: str | RuntimeBackend,
    quant: str | QuantId | None = None,
) -> ResolutionVerdict:
    """Check whether ``(target, backend, quant)`` is a physically valid triple.

    Always returns a structured :class:`ResolutionVerdict` with an explicit
    human-readable ``reason`` so environments and simulators fail loudly on
    incompatible pairings.
    """
    if isinstance(target, str):
        try:
            resolved_target = get_target(target)
        except KeyError as exc:
            return ResolutionVerdict(
                compatible=False,
                reason=str(exc),
                target_key=target,
                backend_key=backend if isinstance(backend, str) else backend.key,
            )
    else:
        resolved_target = target

    if isinstance(backend, str):
        try:
            resolved_backend = get_backend(backend)
        except KeyError as exc:
            return ResolutionVerdict(
                compatible=False,
                reason=str(exc),
                target_key=resolved_target.key,
                backend_key=backend,
            )
    else:
        resolved_backend = backend

    resolved_quant: QuantId | None = None
    if quant is not None:
        try:
            resolved_quant = quant if isinstance(quant, QuantId) else QuantId(quant)
        except ValueError:
            return ResolutionVerdict(
                compatible=False,
                reason=(
                    f"unknown quant format {quant!r}; canonical QuantId values: "
                    f"{[q.value for q in QuantId]}"
                ),
                target_key=resolved_target.key,
                backend_key=resolved_backend.key,
            )

    if not resolved_backend.supports_isa(resolved_target.isa):
        needed = ", ".join(isa.value for isa in resolved_backend.supports)
        return ResolutionVerdict(
            compatible=False,
            reason=(
                f"{resolved_backend.key!r} does not support {resolved_target.key!r} "
                f"(target ISA is {resolved_target.isa.value}, backend requires {needed})"
            ),
            target_key=resolved_target.key,
            backend_key=resolved_backend.key,
            quant=resolved_quant,
        )

    if resolved_quant is not None:
        if not resolved_backend.supports_quant(resolved_quant):
            supported = ", ".join(q.value for q in resolved_backend.quant_formats)
            return ResolutionVerdict(
                compatible=False,
                reason=(
                    f"{resolved_backend.key!r} does not support quant {resolved_quant.value!r} "
                    f"(supported: {supported})"
                ),
                target_key=resolved_target.key,
                backend_key=resolved_backend.key,
                quant=resolved_quant,
            )

        if resolved_target.isa is ISA.CUDA and resolved_quant in _CUDA_MIN_CC_FOR_QUANT:
            min_cc = _CUDA_MIN_CC_FOR_QUANT[resolved_quant]
            cc = resolved_target.compute_capability
            if cc is not None and cc < min_cc:
                return ResolutionVerdict(
                    compatible=False,
                    reason=(
                        f"{resolved_target.key!r} (sm_{cc[0]}{cc[1]}) does not support native "
                        f"{resolved_quant.value!r} (requires sm_{min_cc[0]}{min_cc[1]}+)"
                    ),
                    target_key=resolved_target.key,
                    backend_key=resolved_backend.key,
                    quant=resolved_quant,
                )

    return ResolutionVerdict(
        compatible=True,
        reason="ok",
        target_key=resolved_target.key,
        backend_key=resolved_backend.key,
        quant=resolved_quant,
    )


__all__ = [
    "ALL_BACKENDS",
    "BACKENDS",
    "DType",
    "QuantId",
    "ResolutionVerdict",
    "RuntimeBackend",
    "backends_for_isa",
    "get_backend",
    "resolve",
]
