"""The cross-vendor pipeline-stage standard: ``paretoplanner.stage-intent`` v1.

Why this exists
---------------
Every accelerator runtime names the stages of an inference pipeline differently, and none of them
publishes a portable vocabulary:

* HuggingFace ``transformers`` ships a *decoding strategy* enum (``greedy``/``sample``/``beam``) —
  it answers "how are tokens chosen", not "which stage of the pipeline is running".
* vLLM keeps ``is_prefill`` flags and ``EngineCoreRequestType`` as private scheduler internals that
  moved between the v0 and v1 engines.
* NVIDIA TensorRT-LLM's ``LlmRequestType`` exposes ``CONTEXT``/``GENERATION`` — the closest match,
  but two members out of five, and reachable only through a compiled NVIDIA-only runtime.
* ZML is a compiler (StableHLO/PJRT) and has no pipeline vocabulary; ONNX Runtime's
  ``ExecutionProvider`` enumerates *devices*, which is what ``RuntimeBackend`` already models.

Importing any one of those would (a) cover at most two of the five stages ParetoPlanner must price,
(b) drag a GPU/torch stack into the core package whose only runtime dependencies are pydantic and
PyYAML, and (c) pin a public data contract to a vendor's private churn. So this package **defines
and publishes** the standard instead, and vendor semantics are delegated inward at the adapter
boundary (:class:`VendorStageMapping`) — which is where importing a vendor SDK is correct.

Stability policy (v1)
---------------------
* **Additive only.** New members may be appended. Existing members are never renamed, removed, or
  given different semantics inside a major version.
* **Every member carries semantics.** :data:`STAGE_INTENT_SPEC` states which roofline dial the stage
  is bound by (``eff_flops`` vs ``eff_bw``), because a plugin that fills the wrong dial silently
  misprices the configuration.
* **Machine-readable.** :func:`stage_intent_schema` emits the same contract as plain JSON, so a
  non-Python adapter (a Go controller, a Rust serving layer) can conform without importing this
  package.
* **Conformance is enforced.** A vendor adapter declares its mapping via :class:`VendorStageMapping`
  and :func:`assert_vendor_coverage` fails closed when a stage is unaccounted for.

The machine-readable artifact is checked in at
``specs/13-runtime-middle-layer/stage-intent.v1.json`` and pinned by a test, so any accidental change
to the published contract fails CI rather than reaching an integrator.
"""

from __future__ import annotations

import threading
from enum import StrEnum
from types import MappingProxyType
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

#: Stable identifier of this standard, safe to key a conformance suite on.
STAGE_INTENT_STANDARD_ID: str = "paretoplanner.stage-intent"

#: Published version. ``major.minor.patch``; minor increments on additive member/metadata growth.
STAGE_INTENT_STANDARD_VERSION: str = "1.0.0"

#: The evolution guarantee an integrator may rely on for the v1 line.
STAGE_INTENT_STABILITY_POLICY: Literal["additive-only"] = "additive-only"


class StageIntent(StrEnum):
    """The five pipeline stages the planner prices, in pipeline order.

    A stage is a *position* in the execution graph, deliberately independent of any vendor, chip,
    or engine. A runtime adapter maps its own vocabulary onto these members
    (:class:`VendorStageMapping`); the simulator, the KV oracle, and the deployment renderers all
    speak only this vocabulary.

    Members:
        PREFILL: Prompt ingestion. Compute-bound at long context because attention work grows with
            the square of sequence length.
        DECODE: Autoregressive token generation, one token per step. Memory-bandwidth-bound because
            every step re-reads all weights plus the active KV cache.
        PREPROCESS: Front-end work before the model runs (tokenisation, image/audio normalisation).
            Host-throughput-bound data movement.
        POSTPROCESS: Back-end work after generation (detokenisation, grammar validation, safety
            filters). Host-throughput-bound data movement.
        ETL: Data-plane ingestion/transformation (the ``DataNode`` tier's ``dlt`` pipeline).
            Host-throughput-bound, and the stage Amdahl staging prices separately from serving.
    """

    PREFILL = "prefill"
    DECODE = "decode"
    PREPROCESS = "preprocess"
    POSTPROCESS = "postprocess"
    ETL = "etl"


class StageBound(StrEnum):
    """Which physical limit a stage is bound by.

    Reported because it tells a plugin *which* efficiency dial to fill, and because a verdict of
    "memory-bound" that is really "compute-bound" changes which optimisation is worth paying for.
    """

    #: Limited by arithmetic throughput (FLOP/s).
    COMPUTE = "compute"
    #: Limited by device-memory bandwidth (GB/s) — the decode regime.
    MEMORY_BANDWIDTH = "memory_bandwidth"
    #: Limited by host CPU, host memory, or link throughput — pre/postprocess and ETL.
    HOST_THROUGHPUT = "host_throughput"


#: Which :class:`~paretoplanner.deploy.qovery`-independent roofline dial a stage fills.
EfficiencyDial = Literal["eff_flops", "eff_bw"]


class StageIntentSpec(BaseModel):
    """Published semantics of one :class:`StageIntent` member.

    Attributes:
        intent: The stage this record describes.
        bound: The physical limit the stage is bound by.
        primary_efficiency: The roofline dial that dominates this stage (``eff_flops`` or
            ``eff_bw``). A plugin that fills the wrong dial misprices the configuration.
        secondary_efficiency: The dial that still matters but does not dominate.
        description: One-sentence, vendor-neutral explanation of the stage.
        required_metrics: Evidence-metric field names a record must populate to price this stage
            honestly. Empty when the stage is priced from declared throughput instead.
        deprecated: ``True`` once a member is scheduled for removal. Always ``False`` in v1; the
            field exists so a future major version can deprecate without a schema break.
    """

    model_config = ConfigDict(frozen=True)

    intent: StageIntent
    bound: StageBound
    primary_efficiency: EfficiencyDial
    secondary_efficiency: EfficiencyDial
    description: str = Field(min_length=1)
    required_metrics: tuple[str, ...] = ()
    deprecated: bool = False


#: Published semantics, one entry per member, in pipeline order.
STAGE_INTENT_SPEC: MappingProxyType[StageIntent, StageIntentSpec] = MappingProxyType(
    {
        StageIntent.PREFILL: StageIntentSpec(
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            primary_efficiency="eff_flops",
            secondary_efficiency="eff_bw",
            description=(
                "Prompt ingestion; attention work grows with the square of sequence length, so it "
                "is arithmetic-bound at long context."
            ),
            required_metrics=("prefill_tok_s_per_gpu", "ttft_p50_ms"),
        ),
        StageIntent.DECODE: StageIntentSpec(
            intent=StageIntent.DECODE,
            bound=StageBound.MEMORY_BANDWIDTH,
            primary_efficiency="eff_bw",
            secondary_efficiency="eff_flops",
            description=(
                "Autoregressive generation, one token per step; each step re-reads all weights "
                "plus the active KV cache, so it is device-memory-bandwidth-bound."
            ),
            required_metrics=("tok_s_per_gpu", "itl_p50_ms"),
        ),
        StageIntent.PREPROCESS: StageIntentSpec(
            intent=StageIntent.PREPROCESS,
            bound=StageBound.HOST_THROUGHPUT,
            primary_efficiency="eff_bw",
            secondary_efficiency="eff_flops",
            description=(
                "Front-end work before the model runs (tokenisation, image/audio normalisation); "
                "bounded by host CPU and data movement."
            ),
            required_metrics=(),
        ),
        StageIntent.POSTPROCESS: StageIntentSpec(
            intent=StageIntent.POSTPROCESS,
            bound=StageBound.HOST_THROUGHPUT,
            primary_efficiency="eff_bw",
            secondary_efficiency="eff_flops",
            description=(
                "Back-end work after generation (detokenisation, grammar validation, safety "
                "filters); bounded by host CPU and data movement."
            ),
            required_metrics=(),
        ),
        StageIntent.ETL: StageIntentSpec(
            intent=StageIntent.ETL,
            bound=StageBound.HOST_THROUGHPUT,
            primary_efficiency="eff_bw",
            secondary_efficiency="eff_flops",
            description=(
                "Data-plane ingestion and transformation (the DataNode dlt pipeline); priced as a "
                "distinct Amdahl stage rather than as serving work."
            ),
            required_metrics=(),
        ),
    }
)


def stage_intent_spec(intent: StageIntent) -> StageIntentSpec:
    """Return the published :class:`StageIntentSpec` for ``intent``.

    Args:
        intent: The stage whose semantics are requested.

    Returns:
        The frozen specification record for ``intent``.

    Raises:
        KeyError: If ``intent`` has no published specification (which would mean a member was added
            without its semantics — a standards violation).
    """
    try:
        return STAGE_INTENT_SPEC[intent]
    except KeyError as exc:
        raise KeyError(
            f"stage intent {intent!r} has no published specification; every StageIntent member must "
            "carry an entry in STAGE_INTENT_SPEC"
        ) from exc


def stage_intent_schema() -> dict[str, object]:
    """Emit the standard as plain JSON-serialisable data for non-Python integrators.

    Returns:
        A deterministic dictionary with the standard id, version, stability policy, and one
        ``members`` entry per :class:`StageIntent` in pipeline order.
    """
    return {
        "id": STAGE_INTENT_STANDARD_ID,
        "version": STAGE_INTENT_STANDARD_VERSION,
        "stability": STAGE_INTENT_STABILITY_POLICY,
        "members": [
            {
                "intent": spec.intent.value,
                "bound": spec.bound.value,
                "primary_efficiency": spec.primary_efficiency,
                "secondary_efficiency": spec.secondary_efficiency,
                "description": spec.description,
                "required_metrics": list(spec.required_metrics),
                "deprecated": spec.deprecated,
            }
            for spec in STAGE_INTENT_SPEC.values()
        ],
    }


@runtime_checkable
class VendorStageMapping(Protocol):
    """Conformance contract a vendor/runtime adapter implements to join the standard.

    A mapping is deliberately tiny: it translates one vendor's symbol into one
    :class:`StageIntent`, and it declares which members it can serve. That is enough to hold an
    adapter accountable without dictating how the adapter works.

    Attributes:
        vendor: Stable adapter name, e.g. ``"vllm"``, ``"tensorrt-llm"``, ``"zml"``.
    """

    vendor: str

    def to_stage_intent(self, vendor_symbol: str) -> StageIntent:
        """Translate one vendor symbol into a standard stage.

        Args:
            vendor_symbol: The vendor's own stage/phase name.

        Returns:
            The matching :class:`StageIntent`.

        Raises:
            KeyError: When the symbol is outside the published standard.
        """
        ...

    def covered_intents(self) -> frozenset[StageIntent]:
        """Return the set of standard stages this adapter can actually serve."""
        ...


_VENDOR_LOCK = threading.Lock()

#: Registered vendor conformances, keyed by :attr:`VendorStageMapping.vendor`.
VENDOR_STAGE_MAPPINGS: dict[str, VendorStageMapping] = {}


def register_vendor_mapping(mapping: VendorStageMapping, *, replace: bool = False) -> None:
    """Register a vendor's conformance with the stage-intent standard.

    Args:
        mapping: The adapter mapping to register.
        replace: Allow overwriting an existing registration under the same vendor name.

    Raises:
        ValueError: If ``mapping.vendor`` is empty, or is already registered and ``replace`` is
            ``False``.
    """
    vendor = getattr(mapping, "vendor", "")
    if not vendor or not isinstance(vendor, str):
        raise ValueError("VendorStageMapping.vendor must be a non-empty string")
    with _VENDOR_LOCK:
        if vendor in VENDOR_STAGE_MAPPINGS and not replace:
            raise ValueError(
                f"vendor mapping {vendor!r} is already registered; pass replace=True to override"
            )
        VENDOR_STAGE_MAPPINGS[vendor] = mapping


def vendor_mapping(vendor: str) -> VendorStageMapping:
    """Return the registered conformance mapping for ``vendor``.

    Raises:
        KeyError: If no mapping is registered for ``vendor``.
    """
    try:
        return VENDOR_STAGE_MAPPINGS[vendor]
    except KeyError as exc:
        raise KeyError(
            f"no stage-intent conformance registered for vendor {vendor!r}; "
            f"registered: {sorted(VENDOR_STAGE_MAPPINGS)}"
        ) from exc


def missing_intents(mapping: VendorStageMapping) -> frozenset[StageIntent]:
    """Return the standard stages ``mapping`` does not cover.

    Args:
        mapping: The conformance mapping to audit.

    Returns:
        Standard members absent from ``mapping.covered_intents()``. Empty means full conformance.
    """
    covered = frozenset(mapping.covered_intents())
    unknown = covered - frozenset(StageIntent)
    if unknown:
        raise ValueError(
            f"vendor mapping {mapping.vendor!r} declares unknown stage intents: {sorted(unknown)}"
        )
    return frozenset(StageIntent) - covered


def assert_vendor_coverage(vendor: str) -> None:
    """Fail closed unless ``vendor`` covers every published stage.

    Args:
        vendor: Registered vendor name.

    Raises:
        KeyError: If ``vendor`` is not registered.
        ValueError: If the mapping misses one or more published stages, naming them.
    """
    mapping = vendor_mapping(vendor)
    missing = missing_intents(mapping)
    if missing:
        raise ValueError(
            f"vendor mapping {vendor!r} does not cover stage intents "
            f"{sorted(m.value for m in missing)}; every published member must be mapped or "
            "explicitly declared unsupported in the adapter"
        )


__all__ = [
    "EfficiencyDial",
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
    "missing_intents",
    "register_vendor_mapping",
    "stage_intent_schema",
    "stage_intent_spec",
    "vendor_mapping",
]
