"""The ``pipeline`` MLIR dialect namespace registry — Spec 16 §3.1 (ticket #7).

This module defines the machine-readable registry for the ``pipeline`` dialect and, when the
optional MLIR Python SDK (``xdsl``, extra ``paretoplanner[mlir]``) is installed, defines real
MLIR-compatible dialect classes inheriting directly from ``xdsl``:

* **Dialect:** :data:`XDSL_PIPELINE_DIALECT` (``xdsl.ir.Dialect("pipeline", ...)``).
* **Operations** (inheriting :class:`xdsl.irdl.IRDLOperation`): :class:`PipelineModuleOp`
  (``pipeline.module``, 1 region), :class:`PipelineStageOp` (``pipeline.stage``, 1 result,
  0 regions), and :class:`PipelineInferOp` (``pipeline.infer``, 1 result, 0 regions).
* **Types** (inheriting :class:`xdsl.ir.ParametrizedAttribute` and :class:`xdsl.ir.TypeAttribute`):
  ``!pipeline.bytes``, ``!pipeline.tensor``, ``!pipeline.token_ids``, ``!pipeline.kv_cache``,
  ``!pipeline.structured``, and ``!pipeline.any`` — backed 1:1 by
  :class:`paretoplanner.pipeline.ir.PortKind`.
* **Attributes:** ``intent``, ``bound``, ``expected_ms``, ``provenance``, ``arbitration``,
  ``federation``, ``range_constraints``, ``source_ref``, and ``meta``.

On a bare install (without ``xdsl``), :data:`MLIR_SDK_AVAILABLE` is ``False`` and the Pydantic
registry (:data:`PIPELINE_DIALECT`) continues to operate cleanly.

See ``specs/16-pipeline-ir/SPEC.md`` §3.1 and ``docs/pipeline-ir-dialect.md``.
"""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from paretoplanner.pipeline.errors import DialectError
from paretoplanner.pipeline.ir import PipelineStageIR, PortKind, topological_order

# --- Optional MLIR Python SDK (xdsl) -----------------------------------------------------------
try:
    from xdsl.dialects.builtin import FloatAttr, StringAttr, f64
    from xdsl.ir import Block, Dialect, ParametrizedAttribute, Region, TypeAttribute
    from xdsl.irdl import (
        IRDLOperation,
        attr_def,
        irdl_attr_definition,
        irdl_op_definition,
        opt_attr_def,
        region_def,
        result_def,
        traits_def,
        var_operand_def,
    )
    from xdsl.printer import Printer
    from xdsl.traits import NoTerminator

    MLIR_SDK_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - bare install without [mlir] extra
    MLIR_SDK_AVAILABLE = False

__all__ = [
    "AttrSpec",
    "DIALECT_NAMESPACE",
    "MLIR_SDK_AVAILABLE",
    "OpSpec",
    "PIPELINE_DIALECT",
    "PipelineDialect",
    "TypeSpec",
    "format_mlir_op",
    "mlir_type",
    "port_kind_for",
    "print_mlir_module",
    "to_mlir_module",
    "verify_operation",
]

#: Unique MLIR dialect namespace for ParetoPlanner's pipeline IR.
DIALECT_NAMESPACE: str = "pipeline"

if MLIR_SDK_AVAILABLE:

    @irdl_attr_definition
    class PipelineBytesType(ParametrizedAttribute, TypeAttribute):
        """MLIR type ``!pipeline.bytes`` inheriting :class:`xdsl.ir.TypeAttribute`."""

        name = "pipeline.bytes"

    @irdl_attr_definition
    class PipelineTensorType(ParametrizedAttribute, TypeAttribute):
        """MLIR type ``!pipeline.tensor`` inheriting :class:`xdsl.ir.TypeAttribute`."""

        name = "pipeline.tensor"

    @irdl_attr_definition
    class PipelineTokenIdsType(ParametrizedAttribute, TypeAttribute):
        """MLIR type ``!pipeline.token_ids`` inheriting :class:`xdsl.ir.TypeAttribute`."""

        name = "pipeline.token_ids"

    @irdl_attr_definition
    class PipelineKvCacheType(ParametrizedAttribute, TypeAttribute):
        """MLIR type ``!pipeline.kv_cache`` inheriting :class:`xdsl.ir.TypeAttribute`."""

        name = "pipeline.kv_cache"

    @irdl_attr_definition
    class PipelineStructuredType(ParametrizedAttribute, TypeAttribute):
        """MLIR type ``!pipeline.structured`` inheriting :class:`xdsl.ir.TypeAttribute`."""

        name = "pipeline.structured"

    @irdl_attr_definition
    class PipelineAnyType(ParametrizedAttribute, TypeAttribute):
        """MLIR type ``!pipeline.any`` inheriting :class:`xdsl.ir.TypeAttribute`."""

        name = "pipeline.any"

    @irdl_op_definition
    class PipelineModuleOp(IRDLOperation):
        """MLIR ``pipeline.module`` container operation (0 results, 1 region, no terminator)."""

        name = "pipeline.module"
        traits = traits_def(NoTerminator())
        body = region_def()

    @irdl_op_definition
    class PipelineStageOp(IRDLOperation):
        """MLIR ``pipeline.stage`` operation (1 result, 0 regions) inheriting ``IRDLOperation``."""

        name = "pipeline.stage"
        inputs = var_operand_def()
        result = result_def()
        intent = attr_def(StringAttr)
        bound = attr_def(StringAttr)
        provenance = attr_def(StringAttr)
        expected_ms = opt_attr_def(FloatAttr)
        source_ref = opt_attr_def(StringAttr)
        stage_id = opt_attr_def(StringAttr)

    @irdl_op_definition
    class PipelineInferOp(IRDLOperation):
        """MLIR ``pipeline.infer`` federated operation (1 result, 0 regions, federation attr)."""

        name = "pipeline.infer"
        inputs = var_operand_def()
        result = result_def()
        intent = attr_def(StringAttr)
        bound = attr_def(StringAttr)
        provenance = attr_def(StringAttr)
        arbitration = attr_def(StringAttr)
        federation = attr_def(StringAttr)
        expected_ms = opt_attr_def(FloatAttr)
        source_ref = opt_attr_def(StringAttr)
        stage_id = opt_attr_def(StringAttr)

    #: Map from :class:`PortKind` to its concrete :class:`xdsl.ir.TypeAttribute` subclass.
    MLIR_TYPE_MAP: Mapping[PortKind, type[ParametrizedAttribute]] = MappingProxyType(
        {
            PortKind.BYTES: PipelineBytesType,
            PortKind.TENSOR: PipelineTensorType,
            PortKind.TOKEN_IDS: PipelineTokenIdsType,
            PortKind.KV_CACHE: PipelineKvCacheType,
            PortKind.STRUCTURED: PipelineStructuredType,
            PortKind.ANY: PipelineAnyType,
        }
    )

    #: Real :class:`xdsl.ir.Dialect` instance registering all ``pipeline`` ops and types.
    XDSL_PIPELINE_DIALECT: Dialect | None = Dialect(
        DIALECT_NAMESPACE,
        [PipelineModuleOp, PipelineStageOp, PipelineInferOp],
        list(MLIR_TYPE_MAP.values()),
    )

    __all__.extend(
        [
            "MLIR_TYPE_MAP",
            "PipelineAnyType",
            "PipelineBytesType",
            "PipelineInferOp",
            "PipelineKvCacheType",
            "PipelineModuleOp",
            "PipelineStageOp",
            "PipelineStructuredType",
            "PipelineTensorType",
            "PipelineTokenIdsType",
            "XDSL_PIPELINE_DIALECT",
        ]
    )
else:  # pragma: no cover - bare install without [mlir] extra
    MLIR_TYPE_MAP = MappingProxyType({})
    XDSL_PIPELINE_DIALECT = None


class OpSpec(BaseModel):
    """Specification of a single operation in the ``pipeline`` dialect.

    Attributes:
        name (str): Namespaced operation name (e.g., ``"pipeline.stage"``).
        num_results (int): Number of output results produced by the operation.
        num_regions (int): Number of nested regions allowed (``0`` for stage/infer ops).
        required_attrs (frozenset[str]): Attribute names that must be present on the op.
        optional_attrs (frozenset[str]): Attribute names that may be present on the op.
        forbidden_attrs (frozenset[str]): Attribute names disallowed on the op.
        summary (str): Short developer-facing description of the operation's role.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    num_results: int = Field(ge=0)
    num_regions: int = Field(ge=0)
    required_attrs: frozenset[str] = Field(default_factory=frozenset)
    optional_attrs: frozenset[str] = Field(default_factory=frozenset)
    forbidden_attrs: frozenset[str] = Field(default_factory=frozenset)
    summary: str = Field(min_length=1)


class TypeSpec(BaseModel):
    """Specification of a ``!pipeline.*`` dialect type backed by :class:`PortKind`.

    Attributes:
        mlir_name (str): MLIR-formatted type name (e.g., ``"!pipeline.token_ids"``).
        port_kind (PortKind): Corresponding :class:`paretoplanner.pipeline.ir.PortKind` member.
        summary (str): Short description of the payload crossing an edge.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mlir_name: str = Field(min_length=1)
    port_kind: PortKind
    summary: str = Field(min_length=1)


class AttrSpec(BaseModel):
    """Specification of a dialect attribute attached to ``pipeline`` operations.

    Attributes:
        name (str): Attribute identifier (e.g., ``"provenance"``, ``"expected_ms"``).
        value_type (str): Human-readable Python/IR type name for documentation.
        required_on (frozenset[str]): Operation names where this attribute is mandatory.
        summary (str): Short description of the attribute's meaning.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    value_type: str = Field(min_length=1)
    required_on: frozenset[str] = Field(default_factory=frozenset)
    summary: str = Field(min_length=1)


class PipelineDialect(BaseModel):
    """Immutable registry of operations, types, and attributes for the ``pipeline`` dialect.

    Attributes:
        namespace (str): Dialect prefix (``"pipeline"``).
        ops (Mapping[str, OpSpec]): Registered operations keyed by namespaced name.
        types (Mapping[str, TypeSpec]): Registered types keyed by ``!pipeline.<kind>``.
        attributes (Mapping[str, AttrSpec]): Registered attributes keyed by attribute name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    namespace: str = DIALECT_NAMESPACE
    ops: Mapping[str, OpSpec]
    types: Mapping[str, TypeSpec]
    attributes: Mapping[str, AttrSpec]

    @field_validator("ops", "types", "attributes", mode="after")
    @classmethod
    def _freeze_mappings(cls, value: Mapping[str, object]) -> Mapping[str, object]:
        """Wrap registry mappings in ``MappingProxyType`` to prevent post-init mutation.

        Args:
            value (Mapping[str, object]): Validated registry mapping.

        Returns:
            Mapping[str, object]: Read-only mapping proxy.
        """
        return MappingProxyType(dict(value))

    def get_op(self, name: str) -> OpSpec:
        """Look up an operation specification by its namespaced name.

        Args:
            name (str): Operation name (e.g., ``"pipeline.stage"``).

        Returns:
            OpSpec: The registered :class:`OpSpec`.

        Raises:
            DialectError: With reason ``"illegal_operation"`` if ``name`` is not registered.
        """
        if name not in self.ops:
            raise DialectError(
                "illegal_operation",
                f"operation {name!r} is not in the {self.namespace!r} dialect "
                f"(known: {', '.join(sorted(self.ops))})",
            )
        return self.ops[name]

    def mlir_type(self, port_kind: PortKind) -> str:
        """Format a :class:`PortKind` as its ``!pipeline.*`` dialect type string.

        Args:
            port_kind (PortKind): Port payload kind from :class:`paretoplanner.pipeline.ir.PortKind`.

        Returns:
            str: MLIR type string (e.g., ``"!pipeline.kv_cache"``).
        """
        return f"!{self.namespace}.{port_kind.value}"

    def port_kind_for(self, type_name: str) -> PortKind:
        """Resolve a ``!pipeline.*`` dialect type string back to its :class:`PortKind`.

        Args:
            type_name (str): MLIR type string (e.g., ``"!pipeline.tensor"``).

        Returns:
            PortKind: The corresponding :class:`paretoplanner.pipeline.ir.PortKind`.

        Raises:
            DialectError: With reason ``"port_kind_mismatch"`` if ``type_name`` is unknown.
        """
        spec = self.types.get(type_name)
        if spec is None:
            raise DialectError(
                "port_kind_mismatch",
                f"type {type_name!r} is not registered in the {self.namespace!r} dialect "
                f"(known: {', '.join(sorted(self.types))})",
            )
        return spec.port_kind

    def verify_operation(self, stage: PipelineStageIR, *, regions: int = 0) -> None:
        """Verify that a :class:`PipelineStageIR` satisfies the ``pipeline`` dialect contract.

        Args:
            stage (PipelineStageIR): Operation instance to validate.
            regions (int): Number of regions attached to the operation (must be ``0`` for
                ``pipeline.stage`` and ``pipeline.infer``).

        Raises:
            DialectError: With reason ``"illegal_operation"``, ``"operation_has_regions"``, or
                ``"port_kind_mismatch"`` on contract violation.
        """
        op_spec = self.get_op(stage.op)
        if regions != op_spec.num_regions:
            raise DialectError(
                "operation_has_regions",
                f"operation {stage.op!r} ({stage.id!r}) allows {op_spec.num_regions} region(s), "
                f"got {regions}; federation is an attribute, not a nested region",
            )
        result_type = self.mlir_type(stage.result.port_kind)
        if result_type not in self.types:
            raise DialectError(
                "port_kind_mismatch",
                f"result type {result_type!r} on {stage.id!r} is not in dialect {self.namespace!r}",
            )


_TYPE_SUMMARIES: Mapping[PortKind, str] = {
    PortKind.BYTES: "Raw byte stream (uploads, object storage, parquet row groups).",
    PortKind.TENSOR: "Dense numeric array (images, audio frames, hidden states).",
    PortKind.TOKEN_IDS: "Integer vocabulary indices consumed or emitted by LLM stages.",
    PortKind.KV_CACHE: "Attention key/value cache blocks whose movement is a first-class cost.",
    PortKind.STRUCTURED: "Decoded schema-carrying output (JSON, tool calls, grammar output).",
    PortKind.ANY: "Explicit wildcard for multi-input stages (e.g., decode reading KV + tokens).",
}

#: Canonical, immutable ``pipeline`` dialect registry (Spec 16 §3.1).
PIPELINE_DIALECT: PipelineDialect = PipelineDialect(
    namespace=DIALECT_NAMESPACE,
    ops={
        "pipeline.module": OpSpec(
            name="pipeline.module",
            num_results=0,
            num_regions=1,
            required_attrs=frozenset({"provenance"}),
            optional_attrs=frozenset({"range_constraints", "source_ref", "meta"}),
            forbidden_attrs=frozenset({"arbitration", "federation"}),
            summary="Top-level container holding one region (the topologically ordered block).",
        ),
        "pipeline.stage": OpSpec(
            name="pipeline.stage",
            num_results=1,
            num_regions=0,
            required_attrs=frozenset({"intent", "bound", "provenance", "meta"}),
            optional_attrs=frozenset({"expected_ms", "range_constraints", "source_ref"}),
            forbidden_attrs=frozenset({"arbitration", "federation"}),
            summary="Single-domain pipeline stage with one output port and zero regions.",
        ),
        "pipeline.infer": OpSpec(
            name="pipeline.infer",
            num_results=1,
            num_regions=0,
            required_attrs=frozenset(
                {"intent", "bound", "provenance", "arbitration", "federation", "meta"}
            ),
            optional_attrs=frozenset({"expected_ms", "range_constraints", "source_ref"}),
            forbidden_attrs=frozenset(),
            summary="Federated inference stage across >=2 domains with one result and zero regions.",
        ),
    },
    types={
        f"!{DIALECT_NAMESPACE}.{kind.value}": TypeSpec(
            mlir_name=f"!{DIALECT_NAMESPACE}.{kind.value}",
            port_kind=kind,
            summary=_TYPE_SUMMARIES[kind],
        )
        for kind in PortKind
    },
    attributes={
        "intent": AttrSpec(
            name="intent",
            value_type="StageIntent",
            required_on=frozenset({"pipeline.stage", "pipeline.infer"}),
            summary="Published stage role (prefill, decode, preprocess, postprocess, etl).",
        ),
        "bound": AttrSpec(
            name="bound",
            value_type="StageBound",
            required_on=frozenset({"pipeline.stage", "pipeline.infer"}),
            summary="Dominating roofline limit (compute, memory_bandwidth, host_throughput).",
        ),
        "expected_ms": AttrSpec(
            name="expected_ms",
            value_type="float | None",
            required_on=frozenset(),
            summary="Declared latency in milliseconds; None means not recorded.",
        ),
        "provenance": AttrSpec(
            name="provenance",
            value_type="EvidenceStatus",
            required_on=frozenset({"pipeline.module", "pipeline.stage", "pipeline.infer"}),
            summary="Mandatory evidence label (measured, modelled, vendor_claim, etc.).",
        ),
        "arbitration": AttrSpec(
            name="arbitration",
            value_type="Arbitration | None",
            required_on=frozenset({"pipeline.infer"}),
            summary="Federation routing policy (static_split, latency, failover, collaborate).",
        ),
        "federation": AttrSpec(
            name="federation",
            value_type="FederationSpec | None",
            required_on=frozenset({"pipeline.infer"}),
            summary="Attribute data listing >=2 execution domains and latency aggregation.",
        ),
        "range_constraints": AttrSpec(
            name="range_constraints",
            value_type="Mapping[str, RangeConstraint]",
            required_on=frozenset(),
            summary="Labelled [lower, upper] bounds for every SymInt symbol on the op.",
        ),
        "source_ref": AttrSpec(
            name="source_ref",
            value_type="str | None",
            required_on=frozenset(),
            summary="Reference to a peer torch.export ExportedProgram, when applicable.",
        ),
        "meta": AttrSpec(
            name="meta",
            value_type="PipelineNodeMeta",
            required_on=frozenset({"pipeline.stage", "pipeline.infer"}),
            summary="Guaranteed torch.export-aligned metadata projection on every operation.",
        ),
    },
)


def mlir_type(port_kind: PortKind) -> str:
    """Format a :class:`PortKind` as its ``!pipeline.*`` dialect type string.

    Args:
        port_kind (PortKind): Port payload kind from :class:`paretoplanner.pipeline.ir.PortKind`.

    Returns:
        str: MLIR type string (e.g., ``"!pipeline.token_ids"``).
    """
    return PIPELINE_DIALECT.mlir_type(port_kind)


def port_kind_for(type_name: str) -> PortKind:
    """Resolve a ``!pipeline.*`` dialect type string back to its :class:`PortKind`.

    Args:
        type_name (str): MLIR type string (e.g., ``"!pipeline.bytes"``).

    Returns:
        PortKind: The corresponding :class:`paretoplanner.pipeline.ir.PortKind`.

    Raises:
        DialectError: With reason ``"port_kind_mismatch"`` if ``type_name`` is unknown.
    """
    return PIPELINE_DIALECT.port_kind_for(type_name)


def verify_operation(stage: PipelineStageIR, *, regions: int = 0) -> None:
    """Verify a :class:`PipelineStageIR` against :data:`PIPELINE_DIALECT`.

    Args:
        stage (PipelineStageIR): Operation to check.
        regions (int): Number of regions attached (must be ``0`` for stage/infer ops).

    Raises:
        DialectError: If the operation violates the dialect contract.
    """
    PIPELINE_DIALECT.verify_operation(stage, regions=regions)


def to_mlir_module(stages: Sequence[PipelineStageIR]) -> Any:
    """Lower a sequence of :class:`PipelineStageIR` nodes into a verified ``xdsl`` MLIR module.

    Validates topological order first via :func:`paretoplanner.pipeline.ir.topological_order`,
    instantiates real :class:`PipelineStageOp` / :class:`PipelineInferOp` operations with
    :class:`xdsl.ir.TypeAttribute` result types, wraps them in :class:`PipelineModuleOp`, and
    runs ``module.verify()``.

    Args:
        stages (Sequence[PipelineStageIR]): Pipeline operations in any order.

    Returns:
        PipelineModuleOp: Verified :class:`xdsl.irdl.IRDLOperation` module.

    Raises:
        RuntimeError: If the optional ``xdsl`` package (``paretoplanner[mlir]``) is not installed.
        TopologyError: If ``stages`` contains a cycle, duplicate ID, or dangling edge.
        PortContractError: If an operand's kind disagrees with its producer.
    """
    if not MLIR_SDK_AVAILABLE:  # pragma: no cover
        raise RuntimeError(
            "MLIR Python SDK (xdsl) is not installed. Install with: pip install 'paretoplanner[mlir]'"
        )
    ordered = topological_order(stages)
    ssa_results: dict[str, Any] = {}
    ops: list[Any] = []

    for stage in ordered:
        verify_operation(stage, regions=0)
        operand_values = [ssa_results[op.producer_id] for op in stage.operands]
        result_type = MLIR_TYPE_MAP[stage.output_kind]()
        attrs: dict[str, Any] = {
            "stage_id": StringAttr(stage.id),
            "intent": StringAttr(stage.intent.value),
            "bound": StringAttr(stage.bound.value),
            "provenance": StringAttr(stage.provenance.value),
        }
        if stage.expected_ms is not None:
            attrs["expected_ms"] = FloatAttr(stage.expected_ms, f64)
        if stage.meta.source_ref is not None:
            attrs["source_ref"] = StringAttr(stage.meta.source_ref)

        if stage.op == "pipeline.infer":
            assert stage.arbitration is not None and stage.federation is not None
            attrs["arbitration"] = StringAttr(stage.arbitration.value)
            attrs["federation"] = StringAttr(stage.federation.model_dump_json())
            mlir_op = PipelineInferOp.build(
                operands=[operand_values],
                result_types=[result_type],
                attributes=attrs,
            )
        else:
            mlir_op = PipelineStageOp.build(
                operands=[operand_values],
                result_types=[result_type],
                attributes=attrs,
            )
        ssa_results[stage.id] = mlir_op.result
        ops.append(mlir_op)

    module = PipelineModuleOp.build(regions=[Region(Block(ops))])
    module.verify()
    return module


def print_mlir_module(stages: Sequence[PipelineStageIR]) -> str:
    """Render a pipeline as verified MLIR textual IR using ``xdsl.printer.Printer``.

    Args:
        stages (Sequence[PipelineStageIR]): Pipeline operations in any order.

    Returns:
        str: Standard MLIR textual representation of the ``pipeline.module``.
    """
    module = to_mlir_module(stages)
    buf = io.StringIO()
    Printer(stream=buf).print_op(module)
    return buf.getvalue()


def format_mlir_op(stage: PipelineStageIR) -> str:
    """Render a :class:`PipelineStageIR` as a single readable MLIR-style operation line.

    Works on bare installs without ``xdsl``; for full verified MLIR module output, use
    :func:`print_mlir_module`.

    Args:
        stage (PipelineStageIR): Operation to format.

    Returns:
        str: MLIR-style text representation (one result, zero regions, inline attributes).
    """
    operands = ", ".join(f"%{op.producer_id} : {mlir_type(op.kind)}" for op in stage.operands)
    attrs: list[str] = [
        f'intent = "{stage.intent.value}"',
        f'bound = "{stage.bound.value}"',
        f'provenance = "{stage.provenance.value}"',
    ]
    if stage.expected_ms is not None:
        attrs.append(f"expected_ms = {stage.expected_ms}")
    if stage.arbitration is not None:
        attrs.append(f'arbitration = "{stage.arbitration.value}"')
    if stage.federation is not None:
        attrs.append(f"members = {len(stage.federation.members)}")
    attr_block = ", ".join(attrs)
    return (
        f"%{stage.id} = {stage.op}({operands}) {{{attr_block}}} -> {mlir_type(stage.output_kind)}"
    )
