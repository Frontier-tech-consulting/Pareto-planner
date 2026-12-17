"""Progressive pipeline IR lowering — Spec 16 §4 / gate ``G-ir-lowering`` (ticket #7).

Converts a verified :class:`~paretoplanner.pipeline.ir.PipelineStageIR` DAG against an
adapter-injected :class:`~paretoplanner.pipeline.ir.ConversionTarget` without ever placing
vendor or ISA branches inside ``pipeline/``:

* Target adapters (for example, GPU, edge QNN, or ETL dataplane adapters) construct a
  :class:`ConversionTarget` and optionally register custom :class:`StageLegalizer` subclasses in a
  :class:`ConversionRegistry`.
* Every stage in topological order must legalize or fail closed with a named
  :class:`~paretoplanner.pipeline.errors.LoweringError`:
  ``illegal_stage_for_target``, ``unsupported_port_kind``, or ``missing_source_graph``.
  Unsupported stages are **never silently dropped**.
* When the optional ``xdsl`` MLIR SDK (``[mlir]`` extra) is installed,
  :class:`PipelineLoweringPass` inherits :class:`xdsl.passes.ModulePass` and applies
  ``RewritePattern`` legalization across :class:`PipelineStageOp` / :class:`PipelineInferOp`
  operations inside a :class:`PipelineModuleOp`.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from paretoplanner.evidence import EvidenceStatus, min_trust
from paretoplanner.pipeline.dialect import (
    MLIR_SDK_AVAILABLE,
    to_mlir_module,
    verify_operation,
)
from paretoplanner.pipeline.errors import LoweringError
from paretoplanner.pipeline.ir import (
    ConversionTarget,
    PipelineStageIR,
    PortArity,
    PortKind,
    topological_order,
)
from paretoplanner.standards import StageIntent

logger = logging.getLogger(__name__)

if MLIR_SDK_AVAILABLE:
    from xdsl.context import Context as _XdslContext
    from xdsl.dialects.builtin import StringAttr as _XdslStringAttr
    from xdsl.passes import ModulePass as _XdslModulePass
    from xdsl.pattern_rewriter import (
        GreedyRewritePatternApplier as _XdslGreedyApplier,
    )
    from xdsl.pattern_rewriter import (
        PatternRewriter as _XdslPatternRewriter,
    )
    from xdsl.pattern_rewriter import (
        PatternRewriteWalker as _XdslPatternWalker,
    )
    from xdsl.pattern_rewriter import (
        RewritePattern as _XdslRewritePattern,
    )
    from xdsl.pattern_rewriter import (
        op_type_rewrite_pattern as _xdsl_op_type_rewrite_pattern,
    )

    from paretoplanner.pipeline.dialect import PipelineInferOp, PipelineModuleOp, PipelineStageOp

    _PassBase: type[Any] = _XdslModulePass
else:  # pragma: no cover - bare install without [mlir] extra
    _PassBase = object


__all__ = [
    "ConversionRegistry",
    "DefaultConversionLegalizer",
    "LoweredPipeline",
    "LoweredStage",
    "PipelineLoweringPass",
    "StageLegalizer",
    "legalize_stage",
    "lower_pipeline",
]


class LoweredStage(BaseModel):
    """Immutable record of one pipeline operation legalized for a :class:`ConversionTarget`.

    Attributes:
        stage_id: Identifier of the source :class:`PipelineStageIR` operation.
        source_op: Source dialect operation name (``"pipeline.stage"`` or ``"pipeline.infer"``).
        target_dialect: Destination dialect name declared by ``ConversionTarget.dialect``.
        target_op: Lowered operation name in ``target_dialect``.
        intent: Published :class:`StageIntent` role of the stage.
        input_kinds: Concrete input :class:`PortKind` values legalized for this operation.
        output_kind: Output :class:`PortKind` emitted by this operation.
        expected_ms: Declared latency in milliseconds, or ``None`` if unrecorded (never invented).
        provenance: Weakest trust across the stage and the conversion target (``min_trust``).
        source_ref: Peer ``ExportedProgram`` reference when present.
        attrs_carried: Sorted attribute names verified against ``ConversionTarget.required_attrs``.
        legalizer: Name of the :class:`StageLegalizer` class that performed legalization.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage_id: str = Field(min_length=1)
    source_op: str = Field(min_length=1)
    target_dialect: str = Field(min_length=1)
    target_op: str = Field(min_length=1)
    intent: StageIntent
    input_kinds: frozenset[PortKind]
    output_kind: PortKind
    expected_ms: float | None = Field(default=None, gt=0.0)
    provenance: EvidenceStatus
    source_ref: str | None = None
    attrs_carried: tuple[str, ...] = ()
    legalizer: str = Field(min_length=1)


class LoweredPipeline(BaseModel):
    """Immutable lowered pipeline produced by :func:`lower_pipeline`.

    Attributes:
        target_dialect: Target dialect name from ``ConversionTarget.dialect``.
        target_provenance: Provenance labelling the conversion target itself.
        stages: Ordered tuple of legalized :class:`LoweredStage` entries.
        overall_provenance: Weakest :class:`EvidenceStatus` across all stages and target.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_dialect: str = Field(min_length=1)
    target_provenance: EvidenceStatus
    stages: tuple[LoweredStage, ...] = Field(min_length=1)
    overall_provenance: EvidenceStatus

    @model_validator(mode="after")
    def _provenance_must_not_exceed_inputs(self) -> LoweredPipeline:
        """Ensure ``overall_provenance`` equals ``min_trust`` over stages and target."""
        expected = min_trust(*(s.provenance for s in self.stages), self.target_provenance)
        if self.overall_provenance is not expected:
            raise PydanticCustomError(
                "meta_attribute_mismatch",
                "overall_provenance={actual!r} != min_trust={expected!r}",
                {"actual": self.overall_provenance.value, "expected": expected.value},
            )
        return self


def _required_port_kinds(stage: PipelineStageIR) -> tuple[tuple[str, PortKind], ...]:
    """Enumerate ``(role, PortKind)`` pairs that ``ConversionTarget.legal_types`` must cover."""
    required: list[tuple[str, PortKind]] = [("output", stage.output_kind)]
    for operand in stage.operands:
        required.append((f"operand:{operand.producer_id}", operand.kind))

    if stage.input_ports:
        for slot in stage.input_ports:
            if slot.arity is PortArity.SINGLE:
                for kind in sorted(slot.allowed_kinds, key=lambda k: k.value):
                    required.append((f"input_port:{slot.name}", kind))
    elif stage.accepted_input_kinds is not None:
        for kind in sorted(stage.accepted_input_kinds, key=lambda k: k.value):
            required.append(("accepted_input", kind))
    else:
        required.append(("input", stage.input_kind))
    return tuple(required)


def _attr_value_on_stage(stage: PipelineStageIR, attr_name: str) -> Any:
    """Resolve an attribute name declared in ``ConversionTarget.required_attrs``."""
    if attr_name == "source_ref":
        return stage.meta.source_ref
    return getattr(stage, attr_name, None)


def _verify_target_contract(stage: PipelineStageIR, target: ConversionTarget) -> tuple[str, ...]:
    """Validate ``stage`` against ``target``, raising named ``LoweringError`` on any gap."""
    if "source_ref" in target.required_attrs and stage.meta.source_ref is None:
        logger.error(
            "lowering failed stage=%s op=%s target=%s reason=missing_source_graph",
            stage.id,
            stage.op,
            target.dialect,
        )
        raise LoweringError(
            "missing_source_graph",
            f"stage {stage.id!r} ({stage.op}) cannot lower to {target.dialect!r}: "
            "target requires peer ExportedProgram source_ref",
        )

    if stage.op not in target.legal_ops:
        logger.error(
            "lowering failed stage=%s op=%s target=%s reason=illegal_stage_for_target "
            "(op not in legal_ops=%s)",
            stage.id,
            stage.op,
            target.dialect,
            sorted(target.legal_ops),
        )
        raise LoweringError(
            "illegal_stage_for_target",
            f"stage {stage.id!r} op {stage.op!r} is illegal for target {target.dialect!r}: "
            f"allowed ops={sorted(target.legal_ops)}",
        )

    for role, kind in _required_port_kinds(stage):
        if kind not in target.legal_types:
            logger.error(
                "lowering failed stage=%s op=%s target=%s role=%s port_kind=%s "
                "reason=unsupported_port_kind",
                stage.id,
                stage.op,
                target.dialect,
                role,
                kind.value,
            )
            raise LoweringError(
                "unsupported_port_kind",
                f"stage {stage.id!r} ({stage.op}) port {role!r} requires {kind.value!r}, "
                f"which target {target.dialect!r} does not legalise "
                f"(legal_types={sorted(k.value for k in target.legal_types)})",
            )

    carried: list[str] = []
    for attr_name in sorted(target.required_attrs):
        val = _attr_value_on_stage(stage, attr_name)
        is_empty_mapping = isinstance(val, dict) and len(val) == 0
        if val is None or is_empty_mapping or (attr_name == "range_constraints" and not val):
            logger.error(
                "lowering failed stage=%s op=%s target=%s attr=%s reason=illegal_stage_for_target",
                stage.id,
                stage.op,
                target.dialect,
                attr_name,
            )
            raise LoweringError(
                "illegal_stage_for_target",
                f"stage {stage.id!r} ({stage.op}) cannot legalize for {target.dialect!r}: "
                f"missing required attribute {attr_name!r}",
            )
        carried.append(attr_name)

    return tuple(carried)


class StageLegalizer(ABC):
    """Abstract base class for target-specific pipeline stage legalizers.

    Subclasses follow the same open/closed template pattern as ``targets/dsl_lowering.py``:
    ``supports()`` must be total (returning ``False`` instead of raising), while
    ``lower_stage()`` validates and rewrites the operation or raises :class:`LoweringError`.
    """

    @abstractmethod
    def supports(self, stage: PipelineStageIR, target: ConversionTarget) -> bool:
        """Return whether this legalizer handles ``(stage, target)`` without raising."""

    @abstractmethod
    def lower_stage(self, stage: PipelineStageIR, target: ConversionTarget) -> LoweredStage:
        """Legalize ``stage`` into ``target``, or raise :class:`LoweringError`."""


class DefaultConversionLegalizer(StageLegalizer):
    """Generic, vendor-agnostic legalizer driven strictly by ``ConversionTarget`` fields."""

    def supports(self, stage: PipelineStageIR, target: ConversionTarget) -> bool:
        """Check whether ``stage`` satisfies ``target`` without mutating state or raising."""
        try:
            _verify_target_contract(stage, target)
            return True
        except LoweringError:
            return False

    def lower_stage(self, stage: PipelineStageIR, target: ConversionTarget) -> LoweredStage:
        """Verify ``stage`` against ``target`` and emit a :class:`LoweredStage`."""
        carried = _verify_target_contract(stage, target)
        target_op = f"{target.dialect}.{stage.intent.value}"
        folded_trust = min_trust(stage.effective_provenance, target.provenance)
        logger.debug(
            "legalized stage=%s (%s -> %s) target=%s provenance=%s expected_ms=%s",
            stage.id,
            stage.op,
            target_op,
            target.dialect,
            folded_trust.value,
            stage.effective_ms,
        )
        return LoweredStage(
            stage_id=stage.id,
            source_op=stage.op,
            target_dialect=target.dialect,
            target_op=target_op,
            intent=stage.intent,
            input_kinds=stage.effective_accepted_input_kinds,
            output_kind=stage.output_kind,
            expected_ms=stage.effective_ms,
            provenance=folded_trust,
            source_ref=stage.meta.source_ref,
            attrs_carried=carried,
            legalizer=type(self).__name__,
        )


class ConversionRegistry:
    """Registry mapping ``(dialect, StageIntent)`` to adapter-injected :class:`StageLegalizer`s.

    Falls back to :class:`DefaultConversionLegalizer` when no specialized legalizer matches, so
    every stage is still checked against ``ConversionTarget`` and never silently dropped.
    """

    def __init__(self, *, default: StageLegalizer | None = None) -> None:
        self._by_dialect_intent: dict[tuple[str, StageIntent], list[StageLegalizer]] = {}
        self._default: StageLegalizer = default or DefaultConversionLegalizer()

    def register(
        self,
        dialect: str,
        intent: StageIntent,
        legalizer: StageLegalizer,
    ) -> None:
        """Register an adapter-provided legalizer for ``(dialect, intent)``."""
        key = (dialect, intent)
        self._by_dialect_intent.setdefault(key, []).append(legalizer)
        logger.debug(
            "registered stage legalizer=%s for dialect=%s intent=%s",
            type(legalizer).__name__,
            dialect,
            intent.value,
        )

    def resolve(self, stage: PipelineStageIR, target: ConversionTarget) -> StageLegalizer:
        """Return the highest-precedence legalizer for ``(stage, target)``."""
        for candidate in self._by_dialect_intent.get((target.dialect, stage.intent), ()):
            if candidate.supports(stage, target):
                return candidate
            logger.debug(
                "skipping candidate legalizer=%s for stage=%s target=%s",
                type(candidate).__name__,
                stage.id,
                target.dialect,
            )
        return self._default


def legalize_stage(
    stage: PipelineStageIR,
    target: ConversionTarget,
    *,
    registry: ConversionRegistry | None = None,
) -> LoweredStage:
    """Legalize a single :class:`PipelineStageIR` operation for ``target``.

    Args:
        stage: Pipeline operation to legalize.
        target: Adapter-injected :class:`ConversionTarget`.
        registry: Optional :class:`ConversionRegistry` holding adapter-specific legalizers.

    Returns:
        Frozen :class:`LoweredStage` describing the lowered operation.

    Raises:
        LoweringError: With reason ``"missing_source_graph"``, ``"unsupported_port_kind"``,
            or ``"illegal_stage_for_target"`` when ``stage`` cannot legalize for ``target``.
    """
    active = registry or ConversionRegistry()
    legalizer = active.resolve(stage, target)
    return legalizer.lower_stage(stage, target)


def lower_pipeline(
    stages: Sequence[PipelineStageIR],
    target: ConversionTarget,
    *,
    registry: ConversionRegistry | None = None,
) -> LoweredPipeline:
    """Progressively lower a full pipeline DAG into ``target``.

    Validates DAG ordering via :func:`topological_order` and dialect conformance via
    :func:`verify_operation`, then legalizes every operation in topological order. Never drops
    an unsupported stage silently.

    Args:
        stages: Pipeline operations in any order.
        target: Adapter-injected :class:`ConversionTarget`.
        registry: Optional :class:`ConversionRegistry` holding adapter-specific legalizers.

    Returns:
        Frozen :class:`LoweredPipeline` preserving ``min_trust`` provenance across all stages.

    Raises:
        TopologyError: If ``stages`` is empty, cyclic, or has duplicate/dangling edges.
        PortContractError: If an edge disagrees with its producer.
        LoweringError: If any stage cannot legalize for ``target``.
    """
    if not stages:
        raise LoweringError(
            "illegal_stage_for_target",
            f"cannot lower an empty pipeline to target {target.dialect!r}",
        )

    ordered = topological_order(stages)
    logger.info(
        "lowering pipeline (%d stages) to target=%s (provenance=%s)",
        len(ordered),
        target.dialect,
        target.provenance.value,
    )

    lowered_stages: list[LoweredStage] = []
    for stage in ordered:
        verify_operation(stage, regions=0)
        lowered_stages.append(legalize_stage(stage, target, registry=registry))

    overall = min_trust(*(s.provenance for s in lowered_stages), target.provenance)
    logger.info(
        "lowered pipeline to target=%s (%d/%d stages, overall_provenance=%s)",
        target.dialect,
        len(lowered_stages),
        len(ordered),
        overall.value,
    )
    return LoweredPipeline(
        target_dialect=target.dialect,
        target_provenance=target.provenance,
        stages=tuple(lowered_stages),
        overall_provenance=overall,
    )


if MLIR_SDK_AVAILABLE:

    class _LowerStagePattern(_XdslRewritePattern):
        """``xdsl`` rewrite pattern stamping lowered target attributes onto ``PipelineStageOp``."""

        def __init__(self, target_dialect: str, lowered_by_id: dict[str, LoweredStage]) -> None:
            self.target_dialect = target_dialect
            self.lowered_by_id = lowered_by_id

        @_xdsl_op_type_rewrite_pattern
        def match_and_rewrite(
            self, op: PipelineStageOp, rewriter: _XdslPatternRewriter
        ) -> None:
            if "target_dialect" in op.attributes:
                return
            id_attr = op.attributes.get("stage_id")
            sid = id_attr.data if isinstance(id_attr, _XdslStringAttr) else ""
            intent_attr = op.attributes.get("intent")
            intent_val = intent_attr.data if isinstance(intent_attr, _XdslStringAttr) else ""
            matched = self.lowered_by_id.get(sid) or next(
                (s for s in self.lowered_by_id.values() if s.intent.value == intent_val and s.source_op == "pipeline.stage"),
                None,
            )
            target_op = matched.target_op if matched else f"{self.target_dialect}.{intent_val}"
            op.attributes["target_dialect"] = _XdslStringAttr(self.target_dialect)
            op.attributes["target_op"] = _XdslStringAttr(target_op)

    class _LowerInferPattern(_XdslRewritePattern):
        """``xdsl`` rewrite pattern stamping lowered target attributes onto ``PipelineInferOp``."""

        def __init__(self, target_dialect: str, lowered_by_id: dict[str, LoweredStage]) -> None:
            self.target_dialect = target_dialect
            self.lowered_by_id = lowered_by_id

        @_xdsl_op_type_rewrite_pattern
        def match_and_rewrite(
            self, op: PipelineInferOp, rewriter: _XdslPatternRewriter
        ) -> None:
            if "target_dialect" in op.attributes:
                return
            id_attr = op.attributes.get("stage_id")
            sid = id_attr.data if isinstance(id_attr, _XdslStringAttr) else ""
            intent_attr = op.attributes.get("intent")
            intent_val = intent_attr.data if isinstance(intent_attr, _XdslStringAttr) else ""
            matched = self.lowered_by_id.get(sid) or next(
                (s for s in self.lowered_by_id.values() if s.intent.value == intent_val and s.source_op == "pipeline.infer"),
                None,
            )
            target_op = matched.target_op if matched else f"{self.target_dialect}.{intent_val}"
            op.attributes["target_dialect"] = _XdslStringAttr(self.target_dialect)
            op.attributes["target_op"] = _XdslStringAttr(target_op)


class PipelineLoweringPass(_PassBase):
    """MLIR ``xdsl.passes.ModulePass`` lowering a ``PipelineModuleOp`` for a ``ConversionTarget``.

    Verifies legality via :func:`lower_pipeline` first (fail-closed) and then runs
    ``xdsl.pattern_rewriter.GreedyRewritePatternApplier`` over the ``PipelineModuleOp``.
    """

    name = "pipeline-lower-to-target"

    def __init__(
        self,
        stages: Sequence[PipelineStageIR],
        target: ConversionTarget,
        *,
        registry: ConversionRegistry | None = None,
    ) -> None:
        self.stages = tuple(stages)
        self.target = target
        self.registry = registry

    def apply(self, ctx: Any, op: Any) -> None:
        """Run the lowering pass on an ``xdsl`` ``PipelineModuleOp``."""
        if not MLIR_SDK_AVAILABLE:  # pragma: no cover
            raise RuntimeError(
                "MLIR Python SDK (xdsl) is not installed. Install with: pip install 'paretoplanner[mlir]'"
            )
        lowered = lower_pipeline(self.stages, self.target, registry=self.registry)
        lowered_by_id = {s.stage_id: s for s in lowered.stages}
        walker = _XdslPatternWalker(
            _XdslGreedyApplier(
                [
                    _LowerStagePattern(self.target.dialect, lowered_by_id),
                    _LowerInferPattern(self.target.dialect, lowered_by_id),
                ]
            ),
            apply_recursively=False,
        )
        walker.rewrite_module(op)

    def run_on_stages(self) -> tuple[LoweredPipeline, Any]:
        """Legalize ``stages``, build ``PipelineModuleOp``, apply the pass, and verify IR."""
        if not MLIR_SDK_AVAILABLE:  # pragma: no cover
            raise RuntimeError(
                "MLIR Python SDK (xdsl) is not installed. Install with: pip install 'paretoplanner[mlir]'"
            )
        lowered = lower_pipeline(self.stages, self.target, registry=self.registry)
        module: PipelineModuleOp = to_mlir_module(self.stages)
        self.apply(_XdslContext(), module)
        module.verify()
        return lowered, module
