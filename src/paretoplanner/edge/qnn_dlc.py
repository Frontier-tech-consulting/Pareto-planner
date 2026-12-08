"""QNN DLC / context-binary assets for edge models — probing, preparation, and pricing.

Why this module exists
----------------------
Every edge deployment in this repository ends at the same object: a **compiled QNN artefact** (a ``.dlc``
or a ``qnn_context_binary``) produced for a specific SoC and HTP architecture. That object carries facts the
planner needs (which SoC, which Hexagon, which precision, what context length) and facts it must not
invent. Until now those facts lived in a shell command; they live here.

Three things are implemented, all of them learned the hard way on 2026-12-07 (see
``docs/results/s2.4-two-profile-validation.md`` §6):

1. :func:`probe_qnn_asset` — what an artefact *is*, from its bytes. A ``.dlc`` and a context binary are
   different formats with different magics; guessing from the file name is how a build ships the wrong one.
2. :func:`prepare_onnx_for_qnn` — the three gates QAI Hub's ONNX→QNN converter actually enforces, each of
   which rejected a real LFM2 export: int64 IO needs truncation, opset-17 ``Unsqueeze`` axes must be rank-1,
   and a graph with external data is not self-contained (the compiler reported it as a missing producer).
3. :class:`QnnDlcLoweringPlugin` — prices ``prefill``/``decode`` for an edge target from **measured** rates.
   With no measurement it fails closed: an edge plan is never priced from a data sheet.

The model catalogue (:data:`EDGE_MODELS`) lists only ids that exist in ``qai-hub-models`` (verified against
0.68.0), grouped the way the products are (small language models, multimodal, speech, decision/robotics).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from paretoplanner.runtime.kv_cache import Provenance

# ``StageIntent`` / ``LoweredPlan`` are imported lazily inside the functions that need them:
# ``paretoplanner.evidence`` imports ``edge.capabilities`` at module load, and ``targets`` imports
# ``evidence``, so a top-level import here would close a cycle through ``edge/__init__``.

# ---------------------------------------------------------------------------------------------
# Artefact kinds and probing
# ---------------------------------------------------------------------------------------------

#: What a compiled edge artefact can be.
QnnAssetKind = Literal["dlc", "context_binary", "qnn_onnx", "unknown"]

#: DLC containers start with this ASCII signature (Data Layer Container, Snapdragon SDK).
DLC_MAGIC = b"DLC\x00"

#: QNN context binaries start with the serialization version marker the SDK writes.
CONTEXT_BINARY_MAGIC = b"QNN\x00"

#: An ONNX file always starts with this protobuf field header in practice (``ir_version`` = field 1).
ONNX_MAGIC_PREFIX = b"\x08"


class QnnAssetError(ValueError):
    """Raised when an artefact cannot be classified or cannot be prepared.

    Attributes:
        reason: ``unknown_format``, ``empty_asset``, ``not_self_contained``, ``missing_onnx`` or
            ``unclassifiable_onnx``.
        detail: Human-readable specifics, naming the file and what was expected.
    """

    def __init__(self, reason: str, *, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else reason)


@dataclass(frozen=True)
class QnnAsset:
    """One compiled edge artefact, with the facts its path and bytes establish.

    Attributes:
        path: Where the artefact lives.
        kind: ``dlc`` / ``context_binary`` / ``qnn_onnx`` / ``unknown``.
        size_bytes: File size in bytes.
        soc_model: SoC model string when the deployment build recorded one (``sm8750``), else ``None``.
        htp_arch: Hexagon architecture when recorded (``v79``), else ``None``.
        precision: Declared precision (``w4a16``, ``w8a8``, ``fp16``, ...), or ``None`` when undeclared.
        context_len_tokens: Context length the artefact was compiled for, when declared.
        provenance: Trust tier of these facts — ``measured`` only if read from the file.
    """

    path: Path
    kind: QnnAssetKind
    size_bytes: int
    soc_model: str | None = None
    htp_arch: str | None = None
    precision: str | None = None
    context_len_tokens: int | None = None
    provenance: Provenance = "measured"

    def describe(self) -> str:
        """One-line audit string."""
        soc = self.soc_model or "unspecified-soc"
        arch = self.htp_arch or "unspecified-htp"
        prec = self.precision or "unspecified-precision"
        return f"{self.kind} {soc}/{arch} {prec} {self.size_bytes} B ({self.path.name})"


def _sniff_kind(head: bytes) -> QnnAssetKind:
    """Classify an artefact from its first bytes alone (never from its extension)."""
    if head.startswith(DLC_MAGIC):
        return "dlc"
    if head.startswith(CONTEXT_BINARY_MAGIC):
        return "context_binary"
    if head.startswith(ONNX_MAGIC_PREFIX) and len(head) > 2:
        return "qnn_onnx"
    return "unknown"


def probe_qnn_asset(
    path: str | Path,
    *,
    expected: QnnAssetKind | None = None,
    soc_model: str | None = None,
    htp_arch: str | None = None,
    precision: str | None = None,
    context_len_tokens: int | None = None,
) -> QnnAsset:
    """Classify a compiled edge artefact by reading it, and validate the declared target facts.

    Args:
        path: Artefact to probe.
        expected: When given, the artefact must be this kind or the probe fails closed (a build that
            shipped a ``.dlc`` where a context binary was required is a deployment bug, not a warning).
        soc_model: SoC the build targeted, as recorded by the build (not read from the file).
        htp_arch: Hexagon architecture the build targeted (``v79``).
        precision: Declared precision.
        context_len_tokens: Context length the build was compiled for.

    Returns:
        A :class:`QnnAsset` whose ``provenance`` is ``measured``: every field is either read from the bytes
        or passed in by the caller that owns the build.

    Raises:
        QnnAssetError: ``empty_asset`` when the file has no bytes, ``unknown_format`` when the magic is not a
            known QNN artefact, or ``unknown_format`` when ``expected`` disagrees with what was read.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise QnnAssetError("empty_asset", detail=f"{file_path} is not a file")
    size = file_path.stat().st_size
    if size == 0:
        raise QnnAssetError("empty_asset", detail=f"{file_path} is empty")
    with file_path.open("rb") as handle:
        head = handle.read(8)
    kind = _sniff_kind(head)
    if kind == "unknown":
        raise QnnAssetError(
            "unknown_format",
            detail=f"{file_path.name} starts with {head[:4]!r}; expected DLC, QNN context binary or ONNX",
        )
    if expected is not None and kind != expected:
        raise QnnAssetError(
            "unknown_format",
            detail=f"{file_path.name} is {kind!r}, deployment requires {expected!r}",
        )
    return QnnAsset(
        path=file_path,
        kind=kind,
        size_bytes=size,
        soc_model=soc_model,
        htp_arch=htp_arch,
        precision=precision,
        context_len_tokens=context_len_tokens,
        provenance="measured",
    )


# ---------------------------------------------------------------------------------------------
# ONNX preparation: the three gates the QNN converter actually enforces
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class QnnPreparationReport:
    """What :func:`prepare_onnx_for_qnn` changed, so the build can be audited afterwards.

    Attributes:
        input_path: The graph that was read.
        output_path: The self-contained graph that was written (same path when rewritten in place).
        int64_inputs_truncated: Graph inputs/outputs cast from int64 to int32.
        axes_normalised: ``Unsqueeze``/``Squeeze`` nodes whose rank-0 ``axes`` became rank-1.
        external_data_folded: External-data references rewritten so the graph is self-contained.
    """

    input_path: Path
    output_path: Path
    int64_inputs_truncated: tuple[str, ...] = ()
    axes_normalised: int = 0
    external_data_folded: bool = False

    def describe(self) -> str:
        """One-line audit string."""
        return (
            f"qnn-prep {self.input_path.name}: "
            f"int64->int32 {list(self.int64_inputs_truncated) or 'none'}, "
            f"axes {self.axes_normalised}, external-data {self.external_data_folded}"
        )


def _require_onnx() -> Any:
    """Import ``onnx`` or fail with the extra that provides it."""
    try:
        import onnx
    except ModuleNotFoundError as exc:  # pragma: no cover - exercised by the marker in tests
        raise QnnAssetError(
            "missing_onnx",
            detail="install the [qnn] extra: pip install 'paretoplanner[qnn]'",
        ) from exc
    return onnx


def prepare_onnx_for_qnn(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    fold_external_data: bool = True,
) -> QnnPreparationReport:
    """Make an ONNX graph acceptable to the QNN converter, applying the three known gates.

    Each gate exists because it rejected a real export:

    1. **int64 IO.** The converter refuses int64 tensors unless ``--truncate_64bit_io`` is passed. Truncating
       in the graph makes the artefact portable across converter invocations, so the flag stops being a
       deployment footgun. Token ids fit in int32 by a wide margin (vocabularies are ~2^16).
    2. **rank-0 ``axes``.** Opset 17 writes ``Unsqueeze``/``Squeeze`` axes as a scalar initializer, which the
       converter rejects: *"Unsqueeze 'axes' input must be 1-D, got rank 0"*. They are reshaped to rank 1.
    3. **External data.** A graph whose weights live in a sibling ``.data`` file uploads as an empty shell
       and the compiler reports *"Input model … does not have a producer"*. Folding the tensors in makes the
       artefact self-contained.

    Args:
        input_path: The ONNX graph to prepare.
        output_path: Where to write the prepared graph (default: rewrite in place).
        fold_external_data: Fold external tensors into the graph (default ``True``).

    Returns:
        A :class:`QnnPreparationReport` naming exactly what changed.

    Raises:
        QnnAssetError: ``missing_onnx`` when the ``[qnn]`` extra is not installed, ``unknown_format`` when the
            path is not an ONNX graph.
    """
    onnx = _require_onnx()
    source = Path(input_path)
    target = Path(output_path) if output_path is not None else source
    if not source.is_file():
        raise QnnAssetError("empty_asset", detail=f"{source} is not a file")

    try:
        model = onnx.load(str(source), load_external_data=fold_external_data)
    except Exception as exc:  # noqa: BLE001 - re-raised with a named reason
        raise QnnAssetError("unclassifiable_onnx", detail=f"{source.name}: {type(exc).__name__}") from exc

    truncated: list[str] = []
    # 1. int64 graph IO -> int32 (value_info is advisory; graph inputs/outputs are what the runtime binds).
    for value in list(model.graph.input) + list(model.graph.output):
        tensor_type = value.type.tensor_type
        if getattr(tensor_type, "elem_type", None) == onnx.TensorProto.INT64:
            tensor_type.elem_type = onnx.TensorProto.INT32
            truncated.append(value.name)

    # 2. rank-0 axes initializers -> rank 1.
    import numpy as np
    from onnx import numpy_helper

    composed = {initializer.name: initializer for initializer in model.graph.initializer}
    axes_normalised = 0
    for node in model.graph.node:
        if node.op_type not in ("Unsqueeze", "Squeeze"):
            continue
        for name in node.input:
            initializer = composed.get(name)
            if initializer is None:
                continue
            array = numpy_helper.to_array(initializer)
            if array.ndim == 0:
                composed[name].CopyFrom(
                    numpy_helper.from_array(np.array([int(array)], dtype=array.dtype), name)
                )
                axes_normalised += 1

    onnx.checker.check_model(model)
    # ``save_model`` folds external data when the proto carries the tensors, which is what we loaded above.
    onnx.save_model(model, str(target))
    # Only the file we just rewrote may lose its side-car: deleting the *source's* ``.data`` when the
    # prepared graph goes elsewhere corrupts the caller's input model on disk.
    if target == source:
        data_file = source.with_suffix(source.suffix + ".data")
        if data_file.exists():
            data_file.unlink()  # folded into the rewritten graph, no longer referenced
    return QnnPreparationReport(
        input_path=source,
        output_path=target,
        int64_inputs_truncated=tuple(truncated),
        axes_normalised=axes_normalised,
        external_data_folded=fold_external_data,
    )


# ---------------------------------------------------------------------------------------------
# Edge model catalogue (ids verified against qai-hub-models 0.68.0)
# ---------------------------------------------------------------------------------------------

#: What kind of edge workload a model serves.
EdgeModelCategory = Literal["slm", "multimodal", "speech", "decision"]


@dataclass(frozen=True)
class EdgeModelSpec:
    """A prominent edge model, as it is actually published for on-device use.

    Attributes:
        model_id: The ``qai_hub_models`` recipe id (verified to exist in 0.68.0).
        category: ``slm`` (small language model), ``multimodal`` (vision-language), ``speech``
            (ASR/TTS), or ``decision`` (robot policy / action model).
        publisher: Who publishes the checkpoint.
        params_b: Parameter count in billions (0 for non-parametric encoders).
        notes: What makes it interesting for an edge plan.
    """

    model_id: str
    category: EdgeModelCategory
    publisher: str
    params_b: float
    notes: str = ""


#: Edge models worth benchmarking, by category. Ids are the recipe names in ``qai-hub-models``.
EDGE_MODELS: tuple[EdgeModelSpec, ...] = (
    EdgeModelSpec("qwen3_0_6b", "slm", "Alibaba", 0.6, "smallest Qwen3; CPU/GPU/NPU split published"),
    EdgeModelSpec("llama_v3_2_1b_instruct", "slm", "Meta", 1.0, "Llama-3.2 1B, 16L/8KV/64d"),
    EdgeModelSpec("qwen3_1_7b", "slm", "Alibaba", 1.7, "the size most edge assistants land on"),
    EdgeModelSpec("phi_3_5_mini_instruct", "slm", "Microsoft", 3.8, "dense 3.8B, long-context chat"),
    EdgeModelSpec("phi_4_mini_instruct", "slm", "Microsoft", 3.8, "reasoning-tuned 3.8B"),
    EdgeModelSpec("granite_4_0_micro", "slm", "IBM", 3.0, "enterprise-tuned small model"),
    EdgeModelSpec("qwen3_4b", "slm", "Alibaba", 4.0, "largest SLM that fits 8-12 GB unified"),
    EdgeModelSpec("gemma_4_e2b_it", "slm", "Google", 2.0, "instruction-tuned, mobile-first"),
    EdgeModelSpec("smollm2_1_7b_it", "slm", "HuggingFace", 1.7, "open small-model family"),
    EdgeModelSpec("lfm3_vl_2b", "multimodal", "Liquid AI", 2.0, "LFM3-VL: Liquid AI text+vision on device"),
    EdgeModelSpec("qwen3_vl_2b_instruct", "multimodal", "Alibaba", 2.0, "smallest Qwen3-VL"),
    EdgeModelSpec("qwen3_vl_4b_instruct", "multimodal", "Alibaba", 4.0, "Qwen3-VL mid-size"),
    EdgeModelSpec("qwen2_5_vl_7b_instruct", "multimodal", "Alibaba", 7.0, "largest VL that fits a phone"),
    EdgeModelSpec("smolvlm2_2_2b_instruct", "multimodal", "HuggingFace", 2.2, "compact VL, video frames"),
    EdgeModelSpec("qwen3_asr_0_6b", "speech", "Alibaba", 0.6, "streaming ASR on NPU"),
    EdgeModelSpec("qwen3_asr_1_7b", "speech", "Alibaba", 1.7, "larger ASR, better long-form"),
    EdgeModelSpec("distil_whisper", "speech", "HuggingFace", 0.15, "baseline ASR reference"),
    EdgeModelSpec("pi05", "decision", "Physical Intelligence", 3.0, "pi-0.5 robot policy; the edge decision case"),
    EdgeModelSpec("act", "decision", "Stanford", 0.08, "action-chunking transformer, tiny policy"),
    EdgeModelSpec("depth_anything_v3", "decision", "ByteDance", 0.1, "monocular depth for robot perception"),
)


def edge_models_for(category: EdgeModelCategory) -> tuple[EdgeModelSpec, ...]:
    """All catalogued models in ``category``, in declaration order."""
    return tuple(model for model in EDGE_MODELS if model.category == category)


def find_edge_model(model_id: str) -> EdgeModelSpec:
    """Look up one catalogued model.

    Raises:
        KeyError: With the known ids, so a typo cannot silently select nothing.
    """
    for model in EDGE_MODELS:
        if model.model_id == model_id:
            return model
    raise KeyError(f"unknown edge model {model_id!r}; known: {sorted(m.model_id for m in EDGE_MODELS)}")


# ---------------------------------------------------------------------------------------------
# Device profiles measured through QAI Hub (device attributes, 2026-12-07)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class QnnDeviceProfile:
    """A phone profile as QAI Hub reports it: SoC, Hexagon, HTP cores, precision support.

    Attributes:
        device_name: QAI Hub device name (``Samsung Galaxy S25``).
        soc_model: SoC model string from the device attributes (``sm8750-ac``).
        htp_arch: Hexagon architecture (``v79``).
        htp_cores: HTP cores reported (``1``).
        supports_fp16: Whether the HTP advertises fp16.
        supports_weight_sharing: Whether the HTP advertises weight sharing.
        unified_memory_gb: Unified memory the model can use, in decimal GB, when known.
    """

    device_name: str
    soc_model: str
    htp_arch: str
    htp_cores: int
    supports_fp16: bool
    supports_weight_sharing: bool
    unified_memory_gb: float | None = None

    def accepts(self, asset: QnnAsset) -> bool:
        """Whether a compiled artefact could target this phone.

        An artefact built for a different SoC will not load; an artefact with no recorded SoC is refused
        rather than assumed compatible.
        """
        if asset.soc_model is None:
            return False
        return asset.soc_model.split("-")[0] == self.soc_model.split("-")[0]


#: Profiles read from ``qai_hub.get_devices()`` on 2026-12-07 (attributes are measured, RAM is not).
DEVICE_PROFILES: dict[str, QnnDeviceProfile] = {
    "Samsung Galaxy S24": QnnDeviceProfile(
        device_name="Samsung Galaxy S24", soc_model="sm8650", htp_arch="v75", htp_cores=1,
        supports_fp16=True, supports_weight_sharing=True, unified_memory_gb=12.0,
    ),
    "Samsung Galaxy S25": QnnDeviceProfile(
        device_name="Samsung Galaxy S25", soc_model="sm8750-ac", htp_arch="v79", htp_cores=1,
        supports_fp16=True, supports_weight_sharing=True, unified_memory_gb=12.0,
    ),
    "Samsung Galaxy S26": QnnDeviceProfile(
        device_name="Samsung Galaxy S26", soc_model="sm8850-ad", htp_arch="v81", htp_cores=1,
        supports_fp16=True, supports_weight_sharing=True, unified_memory_gb=12.0,
    ),
}


def device_profile(name: str) -> QnnDeviceProfile:
    """Look up a measured device profile by QAI Hub device name.

    Raises:
        KeyError: With the profiled devices, so an unprofiled phone cannot be used by accident.
    """
    try:
        return DEVICE_PROFILES[name]
    except KeyError as exc:
        raise KeyError(f"no measured profile for {name!r}; profiled: {sorted(DEVICE_PROFILES)}") from exc


# ---------------------------------------------------------------------------------------------
# Pricing: an edge plan is measured or it does not exist
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MeasuredEdgeRate:
    """Rates we measured on a real device for a real artefact — never a data sheet.

    Attributes:
        prefill_tok_s: Measured prefill rate on the device, in tokens/s.
        decode_tok_s: Measured decode rate on the device, in tokens/s.
        device_name: Which device produced them.
        asset: The compiled artefact that was profiled.
        params_b: Parameter count of the model the artefact runs, in billions. It belongs to the *model*:
            a target has no parameter count, so reading it from one priced every edge plan at ``1e-9``.
        provenance: Trust tier (``measured`` for anything that came from a profile job).
    """

    prefill_tok_s: float
    decode_tok_s: float
    device_name: str
    asset: QnnAsset
    params_b: float = 0.0
    provenance: Provenance = "measured"


#: Bytes per weight and the peak-throughput key, per declared precision. A dial computed with the wrong
#: byte width is wrong by 2x-4x — the difference between "spill it" and "recompute it".
PRECISION_PROFILE: dict[str, tuple[float, str]] = {
    "w4a16": (0.5, "int8"),   # 4-bit weights, 16-bit activations -> int8 dp4a
    "w4": (0.5, "int8"),
    "w8a8": (1.0, "int8"),
    "int8": (1.0, "int8"),
    "fp16": (2.0, "fp16"),
    "fp32": (4.0, "fp32"),
}


class QnnDlcLoweringPlugin:
    """Prices ``prefill``/``decode`` on an edge NPU from a measured rate, filling the published dials.

    The conversion from a measured rate to the roofline dials is arithmetic, not a guess:

    * ``eff_bw`` for decode = ``params_b × bytes_per_weight × decode_tok_s / peak_mem_bandwidth_gbs`` —
      the share of LPDDR bandwidth the measured decode actually used.
    * ``eff_flops`` for prefill = ``2 × params_b × prefill_tok_s / peak_flops[quant]`` — the share of
      advertised NPU throughput the measured prefill reached.

    Both are clamped to ``(0, 1]``. A rate above the declared ceiling means the *declaration* is wrong, and
    the plan says so in ``notes`` rather than silently reporting >1.
    """

    key = "qnn-dlc"
    priority = 5
    #: The published stage-intent values this plugin prices. Kept as strings so importing this module does
    #: not pull in ``standards`` (``StageIntent`` is a ``StrEnum``, so equality with these holds).
    supported_intents: tuple[str, ...] = ("prefill", "decode")

    def supports(
        self,
        target: Any,
        backend: Any,
        intent: Any,
        *,
        quant: Any | None = None,
    ) -> bool:
        """Needs an edge NPU target and a measured rate; anything else falls through."""
        if getattr(intent, "value", intent) not in self.supported_intents:
            return False
        if not isinstance(quant, MeasuredEdgeRate):
            return False
        if quant.provenance != "measured" or quant.params_b <= 0.0:
            return False
        if quant.asset.precision not in PRECISION_PROFILE:
            return False
        stage_rate = (
            quant.prefill_tok_s if getattr(intent, "value", intent) == "prefill" else quant.decode_tok_s
        )
        if stage_rate <= 0.0:
            return False
        if str(getattr(target, "isa", "")) not in {"npu", "ISA.NPU"}:
            return False
        peak_key = PRECISION_PROFILE[quant.asset.precision or ""][1]
        try:
            bandwidth = float(getattr(target, "mem_bandwidth_gbs", 0.0) or 0.0)
            peak = float((getattr(target, "peak_flops", {}) or {}).get(peak_key, 0.0) or 0.0)
        except (TypeError, ValueError):
            return False
        # The declared precision needs its own peak: a w4a16 plan needs int8, an fp16 asset needs fp16.
        return bandwidth > 0.0 and peak > 0.0

    def lower(
        self,
        target: Any,
        backend: Any,
        intent: Any,
        *,
        quant: Any | None = None,
    ) -> Any:
        """Build the plan for one stage from the measured rate.

        Raises:
            ValueError: When the target or rate is not one this plugin can price.
        """
        if not self.supports(target, backend, intent, quant=quant):
            raise ValueError(
                "unpriceable_edge_plan: need an NPU target with mem_bandwidth_gbs and a MeasuredEdgeRate"
            )
        from paretoplanner.targets.dsl_lowering import LoweredPlan

        rate: MeasuredEdgeRate = quant  # type: ignore[assignment]
        bytes_per_weight, peak_key = PRECISION_PROFILE[rate.asset.precision or ""]
        params = rate.params_b * 1e9
        peak_bw = float(target.mem_bandwidth_gbs)
        peak_flops = float((target.peak_flops or {}).get(peak_key, 0.0) or 0.0)
        if peak_flops <= 0.0:
            raise ValueError(
                f"unpriceable_edge_plan: target declares no {peak_key} peak throughput "
                f"(has {sorted(target.peak_flops or {})})"
            )

        # Both dials are derived from the measured rates: decode is bandwidth-bound and prefill is
        # compute-bound, but each stage still exercises the other resource. A placeholder in the inactive
        # dial would zero a roofline ``min(compute, bandwidth)`` by nine orders of magnitude.
        is_prefill = getattr(intent, "value", intent) == "prefill"
        weight_bytes = params * bytes_per_weight
        flops_per_token = 2.0 * params
        stage_tok_s = rate.prefill_tok_s if is_prefill else rate.decode_tok_s
        achieved_flops = flops_per_token * stage_tok_s
        # ``weight_bytes`` is bytes/token and ``stage_tok_s`` tokens/s, so the product is bytes/s; the
        # ceiling is GB/s. Dividing one by the other without the 1e9 made every measured run look 9
        # orders of magnitude too fast (and clamp to 1.0) — caught by its own test.
        achieved_gbs = weight_bytes * stage_tok_s / 1e9

        def share(value: float, ceiling: float) -> float:
            """Fraction of a declared ceiling, clamped into ``(0, 1]``."""
            return min(max(value / ceiling, 1e-9), 1.0)

        notes = [
            f"device={rate.device_name}",
            f"asset={rate.asset.describe()}",
            f"params={rate.params_b:.2f}B @ {rate.asset.precision} = {bytes_per_weight} B/weight",
            f"achieved {achieved_flops / 1e12:.2f} TOPS of {peak_flops / 1e12:.1f} {peak_key}; "
            f"{achieved_gbs:.1f} GB/s of {peak_bw:.1f} GB/s",
        ]
        if achieved_flops > peak_flops:
            notes.append("measured rate exceeds the declared compute ceiling")
        return LoweredPlan(
            intent=intent,
            target_key=f"{target.vendor}/{target.family}",
            backend_key=self.key,
            lowerer_key=self.key,
            technique=f"qnn_dlc:{rate.asset.kind}",
            eff_flops=share(achieved_flops, peak_flops),
            eff_bw=share(achieved_gbs, peak_bw),
            technique_verified=rate.asset.kind in ("dlc", "context_binary"),
            provenance=rate.provenance,
            notes="; ".join(notes),
        )


_EDGE_REGISTRY: Any = None


def edge_registry() -> Any:
    """The edge lowering registry, built on first use (keeps this module import-cycle-free)."""
    global _EDGE_REGISTRY
    if _EDGE_REGISTRY is None:
        from paretoplanner.targets.dsl_lowering import LoweringRegistry

        _EDGE_REGISTRY = LoweringRegistry()
        _EDGE_REGISTRY.register(QnnDlcLoweringPlugin())
    return _EDGE_REGISTRY


def edge_lowered_plan(
    target: Any,
    rate: MeasuredEdgeRate,
    *,
    intent: Any = "decode",
    registry: Any | None = None,
) -> Any:
    """Resolve an edge plan through :data:`EDGE_REGISTRY`.

    Raises:
        LoweringMissError: When no registered edge plugin can price ``(target, rate, intent)`` — the named
            failure rather than a default efficiency.
    """
    from paretoplanner.standards import StageIntent

    stage = intent if isinstance(intent, StageIntent) else StageIntent(str(intent))
    active = registry or edge_registry()
    for plugin in active.plugins_for(stage):
        if plugin.supports(target, None, stage, quant=rate):
            return plugin.lower(target, None, stage, quant=rate)
    from paretoplanner.targets.dsl_lowering import LoweringMissError

    raise LoweringMissError(
        "no_lowering_plugin",
        target_key=getattr(target, "slug", "unknown"),
        backend_key="qnn_dlc",
        intent=stage,
        candidates=active.candidates_for(stage),
    )


__all__ = [
    "CONTEXT_BINARY_MAGIC",
    "DEVICE_PROFILES",
    "DLC_MAGIC",
    "EDGE_MODELS",
    "EdgeModelCategory",
    "edge_registry",
    "EdgeModelSpec",
    "MeasuredEdgeRate",
    "QnnAsset",
    "QnnAssetError",
    "QnnAssetKind",
    "QnnDeviceProfile",
    "QnnDlcLoweringPlugin",
    "QnnPreparationReport",
    "device_profile",
    "edge_lowered_plan",
    "edge_models_for",
    "find_edge_model",
    "prepare_onnx_for_qnn",
    "probe_qnn_asset",
]
