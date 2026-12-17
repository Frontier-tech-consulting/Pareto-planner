"""Fluent pipeline graph builder — Spec 16 §4 / gates ``G-ir-edges``, ``G-ir-federation``.

Provides :class:`PipelineBuilder` for constructing typed, topologically verified
:class:`~paretoplanner.pipeline.ir.PipelineStageIR` DAGs with automatic sequential wiring,
dual-slot ``decode`` binding (``kv`` + ``tokens``), single-node multi-domain ``pipeline.infer``
federation, and export to :class:`~paretoplanner.workload.WorkloadSpec` as well as real
compiler graph IRs:

* **MLIR / ``xdsl``** (``[mlir]`` extra): :class:`PipelineBuilder` inherits
  ``xdsl.builder.Builder`` and emits verified ``PipelineModuleOp`` modules via
  :meth:`PipelineBuilder.to_mlir_module`.
* **PyTorch ``torch.fx``** (``[ir-vendors]`` extra): :class:`PipelineFxGraph` subclasses
  ``torch.fx.Graph`` with guaranteed ``PipelineNodeMeta`` entries via
  :meth:`PipelineBuilder.to_fx_graph`.
* **Modular MAX** (``[graph-max]`` extra): :meth:`PipelineBuilder.to_max_graph` lazily
  imports ``max.graph`` and emits a real ``max.graph.Graph`` with ``TensorType``,
  ``DeviceRef``, symbolic ``Dim`` shapes, and ``ops.transfer_to`` across host CPU and GPU
  boundaries.

On a bare install (``pydantic + pyyaml`` only), all three optional compiler backends report
``*_AVAILABLE = False`` while :meth:`PipelineBuilder.build` and
:meth:`PipelineBuilder.to_workload_spec` continue to operate with zero stubs.
"""

from __future__ import annotations

import importlib.util
import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from paretoplanner.evidence import EvidenceStatus
from paretoplanner.pipeline.dialect import MLIR_SDK_AVAILABLE, to_mlir_module, verify_operation
from paretoplanner.pipeline.ir import (
    Aggregation,
    Arbitration,
    FederationMember,
    FederationSpec,
    PipelineNodeMeta,
    PipelineOperand,
    PipelineStageIR,
    PipelineValueMeta,
    PortConstraint,
    PortKind,
    RangeConstraint,
    TopologyError,
    topological_order,
)
from paretoplanner.standards import StageBound, StageIntent
from paretoplanner.workload import (
    ModelArchSpec,
    Stage,
    TrafficProfile,
    WorkloadConstraints,
    WorkloadProfile,
    WorkloadSpec,
)

# --- Optional compiler graph SDKs (real imports, clean degradation) ------------------------------

if MLIR_SDK_AVAILABLE:
    from xdsl.builder import Builder as _XdslBuilder
    from xdsl.builder import InsertPoint as _XdslInsertPoint
    from xdsl.ir import Block as _XdslBlock

    _MlirBuilderBase: type[Any] = _XdslBuilder
else:  # pragma: no cover - bare install without [mlir] extra
    _MlirBuilderBase = object

try:
    import torch.fx as _tfx

    class PipelineFxGraph(_tfx.Graph):
        """Real ``torch.fx.Graph`` subclass emitted by :meth:`PipelineBuilder.to_fx_graph`."""

    TORCH_FX_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - bare install without [ir-vendors]
    TORCH_FX_AVAILABLE = False

    class PipelineFxGraph:  # type: ignore[no-redef]
        """Unavailable placeholder when ``torch`` is not installed."""


def _has_module(dotted: str) -> bool:
    """Safely check whether a top-level or nested module is discoverable."""
    top = dotted.split(".", 1)[0]
    try:
        return (
            importlib.util.find_spec(top) is not None
            and importlib.util.find_spec(dotted) is not None
        )
    except ModuleNotFoundError:
        return False


# Modular MAX (`libmax` / LLVM) is checked via _has_module and imported lazily inside
# `to_max_graph()` so importing `paretoplanner.pipeline` never loads `libmax` into unrelated
# processes (e.g., pyarrow/dlt dataplane pipelines on macOS).
MAX_GRAPH_AVAILABLE: bool = _has_module("max.graph")


__all__ = [
    "MAX_GRAPH_AVAILABLE",
    "TORCH_FX_AVAILABLE",
    "PipelineBuilder",
    "PipelineFxGraph",
]

_DECODE_INPUT_PORTS: tuple[PortConstraint, ...] = (
    PortConstraint(name="kv", allowed_kinds=frozenset({PortKind.KV_CACHE})),
    PortConstraint(name="tokens", allowed_kinds=frozenset({PortKind.TOKEN_IDS})),
)


def _declaration_site(builder_name: str, stage_id: str) -> str:
    """Capture the caller's file and line number for ``PipelineNodeMeta.stack_trace``."""
    for frame in inspect.stack()[1:]:
        if frame.filename != __file__:
            return f"{Path(frame.filename).name}:{frame.lineno}:{builder_name}:{stage_id}"
    return f"PipelineBuilder:{builder_name}:{stage_id}"


def _fx_stage_op(intent: StageIntent, op: str) -> Any:
    """Target callable recorded on ``torch.fx.Node.target`` for a pipeline stage."""

    def _stage_kernel(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
        return args

    _stage_kernel.__name__ = f"{op.replace('.', '_')}__{intent.value}"
    return _stage_kernel


@dataclass
class _PendingStage:
    """Mutable draft of one operation collected before :meth:`PipelineBuilder.build`."""

    id: str
    op: str
    intent: StageIntent
    bound: StageBound
    input_kind: PortKind
    output_kind: PortKind
    provenance: EvidenceStatus
    stack_trace: str
    expected_ms: float | None = None
    arbitration: Arbitration | None = None
    federation: FederationSpec | None = None
    accepted_input_kinds: frozenset[PortKind] | None = None
    input_ports: tuple[PortConstraint, ...] = ()
    source_ref: str | None = None
    result_meta: PipelineValueMeta | None = None
    range_constraints: dict[str, RangeConstraint] = field(default_factory=dict)
    default_upstreams: tuple[tuple[str, str | None], ...] = ()


class PipelineBuilder(_MlirBuilderBase):
    """Fluent DAG builder for Spec 16 inference pipelines.

    Inherits :class:`xdsl.builder.Builder` when ``xdsl`` (``[mlir]`` extra) is installed and
    provides verified exports to :class:`torch.fx.Graph` (``to_fx_graph``) and
    :class:`max.graph.Graph` (``to_max_graph``) without requiring those SDKs on bare installs.

    Args:
        name: Logical pipeline identifier used in exported ``WorkloadSpec`` and graphs.
        default_provenance: Default :class:`EvidenceStatus` applied to stages whose
            ``provenance`` argument is omitted.
    """

    def __init__(
        self,
        name: str = "pipeline",
        *,
        default_provenance: EvidenceStatus = EvidenceStatus.MODELLED,
    ) -> None:
        self.name = name
        self.default_provenance = default_provenance
        self._stages: list[_PendingStage] = []
        self._upstream_overrides: dict[str, tuple[tuple[str, str | None], ...]] = {}
        if MLIR_SDK_AVAILABLE:
            self._mlir_block = _XdslBlock()
            super().__init__(_XdslInsertPoint.at_end(self._mlir_block))

    # -- internal helpers -------------------------------------------------------------------------

    def _last_id(self) -> str | None:
        return self._stages[-1].id if self._stages else None

    def _latest_producer_emitting(self, kind: PortKind) -> str | None:
        for pending in reversed(self._stages):
            if pending.output_kind is kind:
                return pending.id
        return None

    def _decode_default_upstreams(self) -> tuple[tuple[str, str | None], ...]:
        links: list[tuple[str, str | None]] = []
        kv_src = self._latest_producer_emitting(PortKind.KV_CACHE)
        if kv_src is not None:
            links.append((kv_src, "kv"))
        tok_src = self._latest_producer_emitting(PortKind.TOKEN_IDS)
        if tok_src is not None:
            links.append((tok_src, "tokens"))
        return tuple(links)

    # -- fluent stage builders --------------------------------------------------------------------

    def data(
        self,
        id: str = "etl",
        *,
        bound: StageBound = StageBound.HOST_THROUGHPUT,
        expected_ms: float | None = None,
        provenance: EvidenceStatus | None = None,
        source_ref: str | None = None,
        result_meta: PipelineValueMeta | None = None,
        range_constraints: Mapping[str, RangeConstraint] | None = None,
    ) -> PipelineBuilder:
        """Append an ``etl`` (data ingestion) operation emitting ``PortKind.BYTES``."""
        self._stages.append(
            _PendingStage(
                id=id,
                op="pipeline.stage",
                intent=StageIntent.ETL,
                bound=bound,
                input_kind=PortKind.BYTES,
                output_kind=PortKind.BYTES,
                provenance=provenance or self.default_provenance,
                stack_trace=_declaration_site(self.name, id),
                expected_ms=expected_ms,
                source_ref=source_ref,
                result_meta=result_meta,
                range_constraints=dict(range_constraints or {}),
                default_upstreams=(),
            )
        )
        return self

    def preprocess(
        self,
        id: str = "preprocess",
        *,
        input_kind: PortKind = PortKind.BYTES,
        output_kind: PortKind = PortKind.TOKEN_IDS,
        bound: StageBound = StageBound.HOST_THROUGHPUT,
        expected_ms: float | None = None,
        provenance: EvidenceStatus | None = None,
        source_ref: str | None = None,
        result_meta: PipelineValueMeta | None = None,
        range_constraints: Mapping[str, RangeConstraint] | None = None,
    ) -> PipelineBuilder:
        """Append a ``preprocess`` operation wired to the preceding stage (if any)."""
        prev = self._last_id()
        self._stages.append(
            _PendingStage(
                id=id,
                op="pipeline.stage",
                intent=StageIntent.PREPROCESS,
                bound=bound,
                input_kind=input_kind,
                output_kind=output_kind,
                provenance=provenance or self.default_provenance,
                stack_trace=_declaration_site(self.name, id),
                expected_ms=expected_ms,
                source_ref=source_ref,
                result_meta=result_meta,
                range_constraints=dict(range_constraints or {}),
                default_upstreams=((prev, None),) if prev is not None else (),
            )
        )
        return self

    def prefill(
        self,
        id: str = "prefill",
        *,
        input_kind: PortKind = PortKind.TOKEN_IDS,
        output_kind: PortKind = PortKind.KV_CACHE,
        bound: StageBound = StageBound.COMPUTE,
        expected_ms: float | None = None,
        provenance: EvidenceStatus | None = None,
        source_ref: str | None = None,
        result_meta: PipelineValueMeta | None = None,
        range_constraints: Mapping[str, RangeConstraint] | None = None,
    ) -> PipelineBuilder:
        """Append a ``prefill`` operation wired to the preceding stage."""
        prev = self._last_id()
        self._stages.append(
            _PendingStage(
                id=id,
                op="pipeline.stage",
                intent=StageIntent.PREFILL,
                bound=bound,
                input_kind=input_kind,
                output_kind=output_kind,
                provenance=provenance or self.default_provenance,
                stack_trace=_declaration_site(self.name, id),
                expected_ms=expected_ms,
                source_ref=source_ref,
                result_meta=result_meta,
                range_constraints=dict(range_constraints or {}),
                default_upstreams=((prev, None),) if prev is not None else (),
            )
        )
        return self

    def decode(
        self,
        id: str = "decode",
        *,
        output_kind: PortKind = PortKind.TOKEN_IDS,
        bound: StageBound = StageBound.MEMORY_BANDWIDTH,
        expected_ms: float | None = None,
        provenance: EvidenceStatus | None = None,
        source_ref: str | None = None,
        result_meta: PipelineValueMeta | None = None,
        range_constraints: Mapping[str, RangeConstraint] | None = None,
    ) -> PipelineBuilder:
        """Append a ``decode`` operation with ``PortConstraint`` slots for ``kv`` and ``tokens``."""
        upstreams = self._decode_default_upstreams()
        self._stages.append(
            _PendingStage(
                id=id,
                op="pipeline.stage",
                intent=StageIntent.DECODE,
                bound=bound,
                input_kind=PortKind.ANY,
                accepted_input_kinds=frozenset({PortKind.KV_CACHE, PortKind.TOKEN_IDS}),
                input_ports=_DECODE_INPUT_PORTS,
                output_kind=output_kind,
                provenance=provenance or self.default_provenance,
                stack_trace=_declaration_site(self.name, id),
                expected_ms=expected_ms,
                source_ref=source_ref,
                result_meta=result_meta,
                range_constraints=dict(range_constraints or {}),
                default_upstreams=upstreams,
            )
        )
        return self

    def postprocess(
        self,
        id: str = "postprocess",
        *,
        input_kind: PortKind = PortKind.TOKEN_IDS,
        output_kind: PortKind = PortKind.STRUCTURED,
        bound: StageBound = StageBound.HOST_THROUGHPUT,
        expected_ms: float | None = None,
        provenance: EvidenceStatus | None = None,
        source_ref: str | None = None,
        result_meta: PipelineValueMeta | None = None,
        range_constraints: Mapping[str, RangeConstraint] | None = None,
    ) -> PipelineBuilder:
        """Append a ``postprocess`` operation wired to the preceding stage."""
        prev = self._last_id()
        self._stages.append(
            _PendingStage(
                id=id,
                op="pipeline.stage",
                intent=StageIntent.POSTPROCESS,
                bound=bound,
                input_kind=input_kind,
                output_kind=output_kind,
                provenance=provenance or self.default_provenance,
                stack_trace=_declaration_site(self.name, id),
                expected_ms=expected_ms,
                source_ref=source_ref,
                result_meta=result_meta,
                range_constraints=dict(range_constraints or {}),
                default_upstreams=((prev, None),) if prev is not None else (),
            )
        )
        return self

    def infer(
        self,
        *,
        id: str = "infer",
        intent: StageIntent,
        members: Sequence[FederationMember],
        arbitration: Arbitration,
        aggregation: Aggregation | None = None,
        derived_ms: float | None = None,
        bound: StageBound | None = None,
        input_kind: PortKind | None = None,
        output_kind: PortKind | None = None,
        accepted_input_kinds: frozenset[PortKind] | None = None,
        input_ports: tuple[PortConstraint, ...] = (),
        source_ref: str | None = None,
        result_meta: PipelineValueMeta | None = None,
        range_constraints: Mapping[str, RangeConstraint] | None = None,
    ) -> PipelineBuilder:
        """Append a single federated ``pipeline.infer`` operation across ``>=2`` domains.

        Args:
            id: Unique operation identifier.
            intent: Stage intent (must be ``StageIntent.PREFILL`` or ``StageIntent.DECODE``).
            members: Participating :class:`FederationMember` domains.
            arbitration: Routing policy attribute (:class:`Arbitration`).
            aggregation: Latency aggregation rule; defaults to ``arbitration.expected_aggregation``.
            derived_ms: Declared aggregate latency in ms (or ``None`` when unrecorded).
            bound: Dominating roofline bound (defaults from ``intent``).
            input_kind: Input port kind override.
            output_kind: Output port kind override.
            accepted_input_kinds: Optional ``AnyTypeOf`` union narrowing ``PortKind.ANY``.
            input_ports: Optional per-slot :class:`PortConstraint` tuple.
            source_ref: Optional peer ``ExportedProgram`` reference.
            result_meta: Optional output :class:`PipelineValueMeta`.
            range_constraints: Optional symbolic dimension bounds.

        Returns:
            ``self`` for fluent chaining.
        """
        resolved_agg = aggregation if aggregation is not None else arbitration.expected_aggregation
        federation = FederationSpec(
            members=tuple(members),
            aggregation=resolved_agg,
            derived_ms=derived_ms,
        )
        if intent is StageIntent.DECODE:
            eff_bound = bound or StageBound.MEMORY_BANDWIDTH
            eff_in = input_kind or PortKind.ANY
            eff_out = output_kind or PortKind.TOKEN_IDS
            eff_ports = input_ports or _DECODE_INPUT_PORTS
            eff_accepted = (
                accepted_input_kinds
                if accepted_input_kinds is not None
                else frozenset({PortKind.KV_CACHE, PortKind.TOKEN_IDS})
            )
            default_upstreams = self._decode_default_upstreams()
        else:
            eff_bound = bound or StageBound.COMPUTE
            eff_in = input_kind or PortKind.TOKEN_IDS
            eff_out = output_kind or PortKind.KV_CACHE
            eff_ports = input_ports
            eff_accepted = accepted_input_kinds
            prev = self._last_id()
            default_upstreams = ((prev, None),) if prev is not None else ()

        self._stages.append(
            _PendingStage(
                id=id,
                op="pipeline.infer",
                intent=intent,
                bound=eff_bound,
                input_kind=eff_in,
                accepted_input_kinds=eff_accepted,
                input_ports=eff_ports,
                output_kind=eff_out,
                provenance=federation.trust(),
                stack_trace=_declaration_site(self.name, id),
                expected_ms=federation.derived_ms,
                arbitration=arbitration,
                federation=federation,
                source_ref=source_ref,
                result_meta=result_meta,
                range_constraints=dict(range_constraints or {}),
                default_upstreams=default_upstreams,
            )
        )
        return self

    def depends_on(
        self,
        stage_id: str,
        upstreams: Sequence[str | tuple[str, str]],
    ) -> PipelineBuilder:
        """Override upstream edges for ``stage_id``.

        Args:
            stage_id: Identifier of the downstream stage whose edges are overridden.
            upstreams: Sequence of producer IDs (``"prefill"``) or ``(producer_id, port_name)``
                pairs for named slot wiring (for example, ``[("prefill", "kv"), ("prep", "tokens")]``).

        Returns:
            ``self`` for fluent chaining.
        """
        normalized: list[tuple[str, str | None]] = []
        for entry in upstreams:
            if isinstance(entry, tuple):
                normalized.append((entry[0], entry[1]))
            else:
                normalized.append((entry, None))
        self._upstream_overrides[stage_id] = tuple(normalized)
        return self

    # -- materialization & export -----------------------------------------------------------------

    def build(self) -> tuple[PipelineStageIR, ...]:
        """Validate all edges, ports, and attributes, returning topologically ordered operations.

        Returns:
            Immutable tuple of :class:`PipelineStageIR` operations ordered from sources to sinks.

        Raises:
            TopologyError: On duplicate IDs, dangling ``depends_on`` targets/producers, or cycles.
            PortContractError: On incompatible edge or slot types.
        """
        by_id: dict[str, _PendingStage] = {}
        for pending in self._stages:
            if pending.id in by_id:
                raise TopologyError("duplicate_stage_id", f"stage id {pending.id!r} appears twice")
            by_id[pending.id] = pending

        for target_id in self._upstream_overrides:
            if target_id not in by_id:
                raise TopologyError(
                    "dangling_edge",
                    f"depends_on references unknown stage {target_id!r} "
                    f"(known: {', '.join(sorted(by_id)) or 'none'})",
                )

        built: list[PipelineStageIR] = []
        for pending in self._stages:
            links = self._upstream_overrides.get(pending.id, pending.default_upstreams)
            operands: list[PipelineOperand] = []
            merged_rc: dict[str, RangeConstraint] = {}
            for producer_id, port_name in links:
                producer = by_id.get(producer_id)
                if producer is None:
                    raise TopologyError(
                        "dangling_edge",
                        f"stage {pending.id!r} lists upstream {producer_id!r}, which is not in the "
                        f"pipeline ({len(by_id)} stages: {', '.join(sorted(by_id))})",
                    )
                if producer.result_meta is not None:
                    for sym in producer.result_meta.symbols():
                        if sym in producer.range_constraints and sym not in merged_rc:
                            merged_rc[sym] = producer.range_constraints[sym]
                operands.append(
                    PipelineOperand(
                        producer_id=producer_id,
                        kind=producer.output_kind,
                        port_name=port_name,
                        val=producer.result_meta,
                    )
                )
            merged_rc.update(pending.range_constraints)

            result_meta = pending.result_meta or PipelineValueMeta(port_kind=pending.output_kind)
            stage_ir = PipelineStageIR(
                id=pending.id,
                op=pending.op,  # type: ignore[arg-type]
                intent=pending.intent,
                bound=pending.bound,
                input_kind=pending.input_kind,
                accepted_input_kinds=pending.accepted_input_kinds,
                input_ports=pending.input_ports,
                output_kind=pending.output_kind,
                expected_ms=pending.expected_ms,
                provenance=pending.provenance,
                arbitration=pending.arbitration,
                operands=tuple(operands),
                result=result_meta,
                meta=PipelineNodeMeta(
                    stack_trace=pending.stack_trace,
                    val=result_meta,
                    provenance=pending.provenance,
                    expected_ms=pending.expected_ms,
                    source_ref=pending.source_ref,
                ),
                federation=pending.federation,
                range_constraints=merged_rc,
            )
            built.append(stage_ir)

        ordered = topological_order(built)
        for stage_ir in ordered:
            verify_operation(stage_ir, regions=0)
        return ordered

    def to_workload_spec(
        self,
        *,
        name: str | None = None,
        traffic: TrafficProfile | None = None,
        model_arch: ModelArchSpec | None = None,
        constraints: WorkloadConstraints | None = None,
    ) -> WorkloadSpec:
        """Export the validated pipeline to a :class:`WorkloadSpec`.

        Args:
            name: Workload name override (defaults to ``self.name``).
            traffic: Optional :class:`TrafficProfile` (defaults to library default).
            model_arch: Optional :class:`ModelArchSpec`.
            constraints: Optional :class:`WorkloadConstraints`.

        Returns:
            Validated :class:`WorkloadSpec` representing the built stages.
        """
        ordered = self.build()
        stages: list[Stage] = []
        for ir_stage in ordered:
            if ir_stage.op == "pipeline.infer":
                kind = "cluster"
            elif ir_stage.intent in (StageIntent.PREFILL, StageIntent.DECODE):
                kind = "serving"
            else:
                kind = "runtime"

            cfg: dict[str, Any] = {
                "intent": ir_stage.intent.value,
                "bound": ir_stage.bound.value,
                "input_kind": ir_stage.input_kind.value,
                "output_kind": ir_stage.output_kind.value,
            }
            if ir_stage.intent is StageIntent.ETL:
                cfg["etl"] = True
            if ir_stage.federation is not None:
                cfg["arbitration"] = ir_stage.arbitration.value if ir_stage.arbitration else None
                cfg["federation_targets"] = [m.target_key for m in ir_stage.federation.members]

            stages.append(Stage(name=ir_stage.id, kind=kind, config=cfg))

        return WorkloadSpec(
            name=name or self.name,
            profile=WorkloadProfile.AGENT_DAG if len(stages) > 1 else WorkloadProfile.SINGLE_MODEL,
            stages=stages,
            traffic=traffic or TrafficProfile(),
            constraints=constraints or WorkloadConstraints(),
            model_arch=model_arch,
        )

    def to_mlir_module(self) -> Any:
        """Lower the built pipeline into a verified ``xdsl`` :class:`PipelineModuleOp`."""
        return to_mlir_module(self.build())

    def to_fx_graph(self) -> PipelineFxGraph:
        """Export the built pipeline into a real, linted ``torch.fx.Graph`` subclass.

        Returns:
            :class:`PipelineFxGraph` whose ``Node.meta`` carries all guaranteed
            :class:`PipelineNodeMeta` keys.

        Raises:
            RuntimeError: If ``torch`` (``[ir-vendors]`` extra) is not installed.
        """
        if not TORCH_FX_AVAILABLE:  # pragma: no cover
            raise RuntimeError(
                "PyTorch (torch.fx) is not installed. Install with: pip install 'paretoplanner[ir-vendors]'"
            )
        ordered = self.build()
        graph = PipelineFxGraph()
        env: dict[str, Any] = {}
        consumed: set[str] = set()

        for stage in ordered:
            for operand in stage.operands:
                consumed.add(operand.producer_id)
            if not stage.operands:
                node = graph.placeholder(stage.id)
            else:
                args = tuple(env[operand.producer_id] for operand in stage.operands)
                node = graph.call_function(
                    _fx_stage_op(stage.intent, stage.op),
                    args=args,
                    name=stage.id,
                )
            node.meta["stack_trace"] = stage.meta.stack_trace
            node.meta["val"] = stage.meta.val
            node.meta["nn_module_stack"] = stage.meta.nn_module_stack
            node.meta["provenance"] = stage.meta.provenance.value
            node.meta["expected_ms"] = stage.meta.expected_ms
            node.meta["source_ref"] = stage.meta.source_ref
            env[stage.id] = node

        sinks = tuple(env[s.id] for s in ordered if s.id not in consumed)
        graph.output(sinks[0] if len(sinks) == 1 else sinks)
        graph.lint()
        return graph

    def to_max_graph(self) -> Any:
        """Export the built pipeline into a real ``max.graph.Graph`` with device transfers.

        Maps :class:`PipelineValueMeta` dimensions (literal ints and symbolic ``SymInt`` names)
        and ``StageBound`` residency onto ``max.graph.TensorType``, ``max.dtype.DType``, and
        ``max.graph.DeviceRef``, emitting ``max.graph.ops.transfer_to`` wherever execution crosses
        between ``DeviceRef.CPU()`` (``HOST_THROUGHPUT``) and ``DeviceRef.GPU()``
        (``COMPUTE`` / ``MEMORY_BANDWIDTH``).

        Returns:
            A real ``max.graph.Graph`` instance whose MLIR body captures symbolic shapes and
            host/accelerator device transfers.

        Raises:
            RuntimeError: If ``max`` (``[graph-max]`` extra) is not installed.
        """
        if not MAX_GRAPH_AVAILABLE:  # pragma: no cover
            raise RuntimeError(
                "Modular MAX (max.graph) is not installed. Install with: pip install 'paretoplanner[graph-max]'"
            )
        import max.dtype as _md
        import max.graph as _mg

        ordered = self.build()
        if not ordered:
            raise TopologyError("dangling_edge", "pipeline is empty; at least one stage is required")

        dtype_map = {
            "fp16": _md.DType.float16,
            "bf16": _md.DType.bfloat16,
            "fp32": _md.DType.float32,
            "int8": _md.DType.int8,
            "int32": _md.DType.int32,
            "int64": _md.DType.int64,
            "uint8": _md.DType.uint8,
        }

        def _device_for(stage: PipelineStageIR) -> Any:
            return (
                _mg.DeviceRef.CPU()
                if stage.bound is StageBound.HOST_THROUGHPUT
                else _mg.DeviceRef.GPU()
            )

        def _tensor_type_for(stage: PipelineStageIR) -> Any:
            default_dtype = (
                _md.DType.int64
                if stage.output_kind is PortKind.TOKEN_IDS
                else _md.DType.float16
            )
            dtype = dtype_map.get(stage.result.dtype or "", default_dtype)
            shape = list(stage.result.size) if stage.result.size is not None else [1]
            return _mg.TensorType(dtype, shape=shape, device=_device_for(stage))

        roots = [s for s in ordered if not s.operands]
        if not roots:
            roots = [ordered[0]]
        input_types = [_tensor_type_for(s) for s in roots]

        graph = _mg.Graph(self.name, input_types=input_types)
        with graph:
            env: dict[str, Any] = {
                root.id: graph.inputs[idx].tensor for idx, root in enumerate(roots)
            }
            consumed: set[str] = set()
            for stage in ordered:
                for operand in stage.operands:
                    consumed.add(operand.producer_id)
                if stage.id in env:
                    continue
                target_dev = _device_for(stage)
                transferred: list[Any] = []
                for operand in stage.operands:
                    val = env[operand.producer_id]
                    if val.device != target_dev:
                        val = _mg.ops.transfer_to(val, target_dev)
                    transferred.append(val)
                env[stage.id] = transferred[0]
            sinks = tuple(env[s.id] for s in ordered if s.id not in consumed)
            graph.output(sinks[0] if len(sinks) == 1 else sinks)
        return graph
