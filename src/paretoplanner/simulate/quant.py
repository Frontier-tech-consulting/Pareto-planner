"""Quantization format physics & cited quality retention (Review Findings #9, #10, #12).

Key invariants enforced here:
  * Every ``QuantFormat`` names an explicit ``compute_dtype`` (a weight-only
    format like INT4-AWQ or GGUF-Q4_K_M dequantises to FP16 for GEMMs —
    avoiding ``KeyError`` when looking up ``target.peak_flops[compute_dtype]``).
  * ``nvfp4`` uses **4.5 bits/weight** (group 16 microscaling: 4-bit weights +
    FP8 E4M3 scale per 16 elements = 0.5 bpw overhead), capping weight-read
    speedup over FP8 at ``8 / 4.5 = 1.78x`` rather than an inflated 2.0x.
  * ``quality_retention`` is normalised to ``[0, 1]`` relative to unquantised
    BF16/FP16. Any format without a cited retention figure keeps ``None`` and
    lands in the dossier's explicit ``unscored`` bucket rather than being
    invented.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from paretoplanner.evidence import EvidenceStatus
from paretoplanner.targets.backends import DType, QuantId


@dataclass(frozen=True)
class QuantFormat:
    """One quantization recipe's memory footprint, compute dtype, and cited quality."""

    quant_id: QuantId
    bits_per_weight: float
    group_size: int | None
    compute_dtype: DType
    #: Retention vs unquantised baseline in [0, 1]. ``None`` -> unscored.
    quality_retention: float | None
    status: EvidenceStatus
    source: str
    eval_suite: str = ""

    def __post_init__(self) -> None:
        if self.bits_per_weight <= 0:
            raise ValueError(f"bits_per_weight must be > 0, got {self.bits_per_weight}")
        if self.quality_retention is not None and not 0.0 <= self.quality_retention <= 1.0:
            raise ValueError(
                f"quality_retention must be in [0, 1], got {self.quality_retention}"
            )

    @property
    def bytes_per_weight(self) -> float:
        return self.bits_per_weight / 8.0


_ALL_QUANT_FORMATS: tuple[QuantFormat, ...] = (
    QuantFormat(
        quant_id=QuantId.BF16,
        bits_per_weight=16.0,
        group_size=None,
        compute_dtype=DType.BF16,
        quality_retention=1.0,
        status=EvidenceStatus.VENDOR_CLAIM,
        source="unquantised reference baseline",
        eval_suite="reference-baseline",
    ),
    QuantFormat(
        quant_id=QuantId.FP16,
        bits_per_weight=16.0,
        group_size=None,
        compute_dtype=DType.FP16,
        quality_retention=1.0,
        status=EvidenceStatus.VENDOR_CLAIM,
        source="unquantised reference baseline",
        eval_suite="reference-baseline",
    ),
    QuantFormat(
        quant_id=QuantId.FP8_E4M3,
        bits_per_weight=8.0,
        group_size=None,
        compute_dtype=DType.FP8,
        quality_retention=0.995,
        status=EvidenceStatus.VENDOR_CLAIM,
        source="NVIDIA Transformer Engine / InferenceX FP8 retention reports",
        eval_suite="vendor-fp8-retention",
    ),
    QuantFormat(
        quant_id=QuantId.INT8,
        bits_per_weight=8.0,
        group_size=None,
        compute_dtype=DType.INT8,
        quality_retention=0.99,
        status=EvidenceStatus.VENDOR_CLAIM,
        source="SmoothQuant / vLLM W8A8 retention reports",
        eval_suite="vendor-int8-retention",
    ),
    QuantFormat(
        quant_id=QuantId.INT4_AWQ,
        bits_per_weight=4.5,
        group_size=128,
        compute_dtype=DType.FP16,
        quality_retention=0.97,
        status=EvidenceStatus.VENDOR_CLAIM,
        source="AWQ paper (g128 weights + fp16 scales/zeros ~4.5 bpw)",
        eval_suite="awq-paper-retention",
    ),
    QuantFormat(
        quant_id=QuantId.INT4_GPTQ,
        bits_per_weight=4.5,
        group_size=128,
        compute_dtype=DType.FP16,
        quality_retention=0.965,
        status=EvidenceStatus.VENDOR_CLAIM,
        source="GPTQ paper (g128 weights + fp16 scales ~4.5 bpw)",
        eval_suite="gptq-paper-retention",
    ),
    QuantFormat(
        quant_id=QuantId.NVFP4,
        # Microscaling FP4: 4-bit weights + 8-bit E4M3 scale per 16 elements = 4.5 bpw.
        bits_per_weight=4.5,
        group_size=16,
        compute_dtype=DType.FP4,
        quality_retention=0.975,
        status=EvidenceStatus.VENDOR_CLAIM,
        source="NVIDIA Blackwell NVFP4 microscaling (group=16, 4.5 bpw effective)",
        eval_suite="vendor-nvfp4-retention",
    ),
    QuantFormat(
        quant_id=QuantId.GGUF_Q8_0,
        bits_per_weight=8.5,
        group_size=32,
        compute_dtype=DType.FP16,
        quality_retention=0.995,
        status=EvidenceStatus.VENDOR_CLAIM,
        source="llama.cpp GGUF Q8_0 (32-elem block + fp16 scale = 8.5 bpw)",
        eval_suite="llamacpp-perplexity-table",
    ),
    QuantFormat(
        quant_id=QuantId.GGUF_Q4_K_M,
        bits_per_weight=4.8,
        group_size=32,
        compute_dtype=DType.FP16,
        quality_retention=0.96,
        status=EvidenceStatus.VENDOR_CLAIM,
        source="llama.cpp GGUF Q4_K_M mixed k-quant (~4.8 bpw)",
        eval_suite="llamacpp-perplexity-table",
    ),
    QuantFormat(
        quant_id=QuantId.MLX_8BIT,
        bits_per_weight=8.5,
        group_size=64,
        compute_dtype=DType.FP16,
        quality_retention=0.995,
        status=EvidenceStatus.VENDOR_CLAIM,
        source="Apple MLX 8-bit affine quantization (g64)",
        eval_suite="mlx-quant-retention",
    ),
    QuantFormat(
        quant_id=QuantId.MLX_4BIT_G64,
        bits_per_weight=4.5,
        group_size=64,
        compute_dtype=DType.FP16,
        quality_retention=0.965,
        status=EvidenceStatus.VENDOR_CLAIM,
        source="Apple MLX 4-bit affine quantization (g64)",
        eval_suite="mlx-quant-retention",
    ),
    QuantFormat(
        quant_id=QuantId.QNN_W8A8,
        bits_per_weight=8.0,
        group_size=None,
        compute_dtype=DType.INT8,
        quality_retention=None,  # Uncited per model -> explicit unscored bucket
        status=EvidenceStatus.ARCH_READY,
        source="Qualcomm QNN W8A8 (requires model-specific calibration)",
    ),
    QuantFormat(
        quant_id=QuantId.QNN_W4A16,
        bits_per_weight=4.5,
        group_size=32,
        compute_dtype=DType.INT16,
        quality_retention=None,  # Uncited per model -> explicit unscored bucket
        status=EvidenceStatus.ARCH_READY,
        source="Qualcomm QNN W4A16 int16 affine (requires model-specific calibration)",
    ),
)

QUANT_FORMATS: Mapping[QuantId, QuantFormat] = MappingProxyType(
    {qf.quant_id: qf for qf in _ALL_QUANT_FORMATS}
)


def get_quant_format(quant: QuantId | str) -> QuantFormat:
    qid = quant if isinstance(quant, QuantId) else QuantId(quant)
    return QUANT_FORMATS[qid]


__all__ = [
    "QUANT_FORMATS",
    "QuantFormat",
    "get_quant_format",
]
