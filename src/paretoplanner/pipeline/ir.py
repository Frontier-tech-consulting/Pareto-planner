"""Typed DAG intermediate representation (IR) for end-to-end inference pipelines.

Models a pipeline as an MLIR-framed, ``torch.export``-aligned operation graph (Spec 16):

* ``PortKind`` & ``PortConstraint`` — payload types (``!pipeline.*``) and per-slot input contracts.
* ``PipelineStageIR`` — immutable operation node (``pipeline.stage`` or ``pipeline.infer``) with
  ``PipelineOperand`` edges, ``PipelineValueMeta`` (``FakeTensor``-style shape/dtype/device),
  ``RangeConstraint`` (``SymInt`` bounds), and mirrored ``PipelineNodeMeta``.
* ``FederationSpec`` & ``Arbitration`` — multi-domain routing attached to ``pipeline.infer``.
* ``port_kind_for_pytree`` & ``topological_order`` — Pytree compatibility and deterministic DAG sort.

Reuses ``StageIntent``, ``StageBound`` (``paretoplanner.standards``), ``EvidenceStatus``
(``paretoplanner.evidence``), and ``TARGETS`` (``paretoplanner.targets``). Contains no placement,
costing, or vendor branching; unrecorded latencies stay ``None``.

Example:
    >>> from paretoplanner.evidence import EvidenceStatus
    >>> from paretoplanner.pipeline.ir import (
    ...     PipelineNodeMeta, PipelineOperand, PipelineStageIR,
    ...     PipelineValueMeta, PortConstraint, PortKind, topological_order,
    ... )
    >>> from paretoplanner.standards import StageBound, StageIntent
    >>> meta = PipelineNodeMeta(stack_trace="doc:ex", provenance=EvidenceStatus.MODELLED)
    >>> prep = PipelineStageIR(
    ...     id="prep", intent=StageIntent.PREPROCESS, bound=StageBound.HOST_THROUGHPUT,
    ...     input_kind=PortKind.BYTES, output_kind=PortKind.TOKEN_IDS,
    ...     provenance=EvidenceStatus.MODELLED,
    ...     result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS), meta=meta,
    ... )
    >>> dec = PipelineStageIR(
    ...     id="decode", intent=StageIntent.DECODE, bound=StageBound.MEMORY_BANDWIDTH,
    ...     input_kind=PortKind.ANY, output_kind=PortKind.TOKEN_IDS,
    ...     input_ports=(PortConstraint(name="tokens", allowed_kinds=frozenset({PortKind.TOKEN_IDS})),),
    ...     operands=(PipelineOperand(producer_id="prep", kind=PortKind.TOKEN_IDS, port_name="tokens"),),
    ...     provenance=EvidenceStatus.MODELLED,
    ...     result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS), meta=meta,
    ... )
    >>> [s.id for s in topological_order([dec, prep])]
    ['prep', 'decode']

See Also:
    * ``specs/16-pipeline-ir/SPEC.md`` — pipeline IR contract and acceptance gates.
    * ``paretoplanner.pipeline.dialect`` — MLIR dialect registry and ``xdsl`` lowering.
    * ``paretoplanner.pipeline.errors`` — named ``PipelineIRError`` exception hierarchy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from paretoplanner.evidence import EvidenceStatus, min_trust
from paretoplanner.pipeline.errors import (
    ExportAlignmentError,
    PortContractError,
    TopologyError,
    reason_of,
)
from paretoplanner.standards import StageBound, StageIntent
from paretoplanner.targets import TARGETS

__all__ = [
    "Aggregation",
    "Arbitration",
    "ConversionTarget",
    "FederationMember",
    "FederationSpec",
    "PYTREE_PORT_TABLE",
    "PipelineNodeMeta",
    "PipelineOperand",
    "PipelineStageIR",
    "PipelineValueMeta",
    "PortArity",
    "PortConstraint",
    "PortKind",
    "PytreeCategory",
    "PytreePortRule",
    "RangeConstraint",
    "SymInt",
    "port_kind_for_pytree",
    "reason_of",
    "topological_order",
]


class PortKind(StrEnum):
    """Hardware-agnostic payload types that cross edges between pipeline stages.

    ``PortKind`` forms the MLIR type set (``!pipeline.<kind>``) of the ``pipeline`` dialect.
    It intentionally captures *what* flows across an edge rather than *which silicon* executes it
    (hardware targets belong in ``targets.TARGETS`` and ``FederationMember.target_key``) or exact
    tensor shapes/dtypes (which belong in ``PipelineValueMeta``).

    Attributes:
        BYTES: Raw unparsed bytes (uploads, object storage, parquet row groups).
        TENSOR: Dense numeric array with no implied device residency.
        TOKEN_IDS: Integer vocabulary token indices emitted by tokenizers or decode loops.
        KV_CACHE: Attention key/value blocks, tracked separately because KV movement across
            devices or WAN links carries first-class hand-off cost (Spec 13).
        STRUCTURED: Schema-carrying output such as JSON, tool calls, or typed scalars.
        ANY: Low-level dialect wildcard (``!pipeline.any``). For multi-input operations such as
            ``decode``, pair ``input_kind=PortKind.ANY`` with ``accepted_input_kinds`` or
            ``input_ports`` on ``PipelineStageIR`` so invalid payloads are still rejected.
    """

    BYTES = "bytes"
    TENSOR = "tensor"
    TOKEN_IDS = "token_ids"
    KV_CACHE = "kv_cache"
    STRUCTURED = "structured"
    ANY = "any"


class PortArity(StrEnum):
    """Cardinality of an operation's input port slot.

    Mirrors ONNX ``FormalParameterOption`` and MLIR ODS ``Optional`` / ``Variadic`` wrappers.

    Attributes:
        SINGLE: Exactly one incoming operand is required for this slot.
        OPTIONAL: Zero or one incoming operand may bind to this slot.
        VARIADIC: Zero or more incoming operands may bind to this slot.
    """

    SINGLE = "single"
    OPTIONAL = "optional"
    VARIADIC = "variadic"


class PortConstraint(BaseModel):
    """Typed signature for a single input port slot on a ``PipelineStageIR`` operation.

    Combines MLIR ODS's ``AnyTypeOf<[...]>`` type union with ONNX's named ``FormalParameter``
    slot. ``PortKind.ANY`` is rejected inside ``allowed_kinds`` so every declared port slot
    enforces an explicit set of concrete payload kinds.

    Attributes:
        name: Unique slot identifier within the operation (for example, ``"kv"`` or
            ``"tokens"``).
        allowed_kinds: Non-empty set of concrete ``PortKind`` values accepted by this slot.
        arity: Expected operand count for this slot (defaults to ``PortArity.SINGLE``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    allowed_kinds: frozenset[PortKind] = Field(min_length=1)
    arity: PortArity = PortArity.SINGLE

    @field_serializer("allowed_kinds")
    def _serialize_allowed_kinds(self, value: frozenset[PortKind]) -> list[str]:
        """Serialize ``allowed_kinds`` in sorted order for deterministic JSON digests."""
        return sorted(kind.value for kind in value)

    @model_validator(mode="after")
    def _reject_wildcard_in_constraint(self) -> PortConstraint:
        """Disallow ``PortKind.ANY`` inside an explicit slot constraint."""
        if PortKind.ANY in self.allowed_kinds:
            raise PydanticCustomError(
                "port_kind_mismatch",
                "port slot {name!r} may not include PortKind.ANY in allowed_kinds; "
                "list concrete PortKind values instead",
                {"name": self.name},
            )
        return self

    def accepts(self, kind: PortKind) -> bool:
        """Check whether a payload kind satisfies this slot's ``allowed_kinds``.

        Args:
            kind: Payload kind carried by a candidate ``PipelineOperand``.

        Returns:
            ``True`` if ``kind`` is present in ``allowed_kinds``, otherwise ``False``.
        """
        return kind in self.allowed_kinds


class PytreeCategory(StrEnum):
    """Classification of a ``torch.export`` Pytree node in Spec 16 §3.3.

    Attributes:
        LEAF: Atomic Pytree leaf such as ``Tensor``, ``int``, ``str``, or ``Device``.
        CONTAINER: Aggregate Pytree container such as ``Tuple``, ``List``, ``Dict``,
            ``NamedTuple``, or ``Dataclass``.
    """

    LEAF = "leaf"
    CONTAINER = "container"


class PytreePortRule(BaseModel):
    """Compatibility rule mapping one ``torch.export`` Pytree type to a ``PortKind``.

    Acts as a static type-compatibility table rather than a payload classifier: ``token_ids``
    and ``kv_cache`` are never inferred from tensor shape, dtype, or device, and are admitted
    only when explicitly declared by the caller and listed in ``allowed_refinements``.

    Attributes:
        pytree_type: ``torch.export`` leaf or container type name (for example, ``"Tensor"``).
        category: Whether the Pytree type is a leaf or container.
        default_port: Default ``PortKind`` returned when no refinement is declared.
        allowed_refinements: Explicit ``PortKind`` refinements permitted for this type.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pytree_type: str = Field(min_length=1)
    category: PytreeCategory
    default_port: PortKind
    allowed_refinements: frozenset[PortKind] = Field(default_factory=frozenset)

    @field_serializer("allowed_refinements")
    def _serialize_allowed_refinements(self, value: frozenset[PortKind]) -> list[str]:
        """Serialize ``allowed_refinements`` in sorted order for deterministic JSON digests."""
        return sorted(kind.value for kind in value)


_LEAF_STRUCTURED_TYPES: tuple[str, ...] = (
    "Scalar",
    "int",
    "float",
    "bool",
    "str",
    "ScalarType",
    "Layout",
    "MemoryFormat",
    "Device",
)
_CONTAINER_TYPES: tuple[str, ...] = (
    "Tuple",
    "List",
    "Dict",
    "NamedTuple",
    "Dataclass",
)

#: Immutable Pytree -> :class:`PortKind` compatibility table (Spec 16 §3.3).
PYTREE_PORT_TABLE: Mapping[str, PytreePortRule] = MappingProxyType(
    {
        "Tensor": PytreePortRule(
            pytree_type="Tensor",
            category=PytreeCategory.LEAF,
            default_port=PortKind.TENSOR,
            allowed_refinements=frozenset({PortKind.TOKEN_IDS, PortKind.KV_CACHE}),
        ),
        **{
            name: PytreePortRule(
                pytree_type=name,
                category=PytreeCategory.LEAF,
                default_port=PortKind.STRUCTURED,
            )
            for name in _LEAF_STRUCTURED_TYPES
        },
        **{
            name: PytreePortRule(
                pytree_type=name,
                category=PytreeCategory.CONTAINER,
                default_port=PortKind.STRUCTURED,
                allowed_refinements=frozenset({PortKind.TOKEN_IDS, PortKind.KV_CACHE}),
            )
            for name in _CONTAINER_TYPES
        },
    }
)


def port_kind_for_pytree(
    pytree_type: str,
    *,
    declared: PortKind | None = None,
) -> PortKind:
    """Resolve a ``torch.export`` Pytree type name to its compatible ``PortKind``.

    Args:
        pytree_type: Key in ``PYTREE_PORT_TABLE`` (for example, ``"Tensor"``, ``"Tuple"``,
            or ``"int"``).
        declared: Optional explicit ``PortKind`` refinement declared on the stage.

    Returns:
        The rule's ``default_port`` when ``declared`` is ``None``, or ``declared`` when it
        matches the default, ``PortKind.ANY``, or ``rule.allowed_refinements``.

    Raises:
        ExportAlignmentError: Raised with reason ``"port_kind_mismatch"`` if ``pytree_type``
            is unknown or ``declared`` is not permitted by the compatibility table.
    """
    rule = PYTREE_PORT_TABLE.get(pytree_type)
    if rule is None:
        raise ExportAlignmentError(
            "port_kind_mismatch",
            f"pytree type {pytree_type!r} is not in PYTREE_PORT_TABLE "
            f"(known: {', '.join(sorted(PYTREE_PORT_TABLE))})",
        )
    if declared is None:
        return rule.default_port
    if (
        declared is PortKind.ANY
        or declared is rule.default_port
        or declared in rule.allowed_refinements
    ):
        return declared
    raise ExportAlignmentError(
        "port_kind_mismatch",
        f"pytree type {pytree_type!r} defaults to {rule.default_port.value!r} and cannot refine "
        f"to {declared.value!r} (allowed: "
        f"{', '.join(sorted(k.value for k in rule.allowed_refinements)) or 'none'})",
    )


#: How a federation's per-member latencies become the operation's latency. Named, not implied, so a
#: reader can reproduce ``derived_ms`` and a gate can assert the rule that was applied.
Aggregation = Literal["max", "min", "primary", "sum"]


class Arbitration(StrEnum):
    """How federated members decide who serves a token or a request — an attribute of
    ``pipeline.infer``.

    The motivating case is an edge datacentre where one inference stage is served by an AMD domain
    *and* an NVIDIA domain at once. The policy is what makes that a decision rather than a topology
    drawing.

    Attributes:
        STATIC_SPLIT: A declared share of traffic goes to each member (``share_pct`` totals 100).
            Latency is ``max``; the members run concurrently.
        LATENCY: The fastest able member serves; latency is ``min``.
        FAILOVER: The primary member serves; a peer takes over only on failure. Latency is
            ``primary``.
        COLLABORATE: Members divide one request's work; latency is ``sum``. Whether such a split is
            *feasible* (KV hand-off, transport) is Spec 13's arithmetic, not this module's claim.
    """

    STATIC_SPLIT = "static_split"
    LATENCY = "latency"
    FAILOVER = "failover"
    COLLABORATE = "collaborate"

    @property
    def expected_aggregation(self) -> Aggregation:
        """Return the latency aggregation rule implied by this arbitration policy.

        Returns:
            One of ``"max"``, ``"min"``, ``"primary"``, or ``"sum"``.
        """
        return _AGGREGATION_FOR_ARBITRATION[self]


_AGGREGATION_FOR_ARBITRATION: Mapping[Arbitration, Aggregation] = {
    Arbitration.STATIC_SPLIT: "max",
    Arbitration.LATENCY: "min",
    Arbitration.FAILOVER: "primary",
    Arbitration.COLLABORATE: "sum",
}

#: A dimension that is either a literal integer or a symbolic name (a ``str``). A symbol must appear
#: in the operation's :attr:`PipelineStageIR.range_constraints`, so an unbounded dynamic dimension
#: cannot enter a plan unnoticed. This is torch.export's ``SymInt``.
SymInt = int | str


class RangeConstraint(BaseModel):
    """The declared bounds of one symbolic dimension.

    Mirrors torch.export's ``range_constraints``: a symbol such as ``"s0"`` is meaningless without the
    interval it ranges over, and a bound with no provenance is a guess.

    Attributes:
        lower: Inclusive lower bound.
        upper: Inclusive upper bound, or ``None`` for unbounded above.
        provenance: Where the bound came from. Mandatory — an unlabelled bound is refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    lower: int
    upper: int | None = None
    provenance: EvidenceStatus

    @model_validator(mode="before")
    @classmethod
    def _require_labelled_bounds(cls, data: Any) -> Any:
        """Fail with ``unlabelled_number`` / ``missing_provenance`` when ``provenance`` is absent."""
        if isinstance(data, Mapping) and data.get("provenance") is None:
            has_numeric = data.get("lower") is not None or data.get("upper") is not None
            reason = "unlabelled_number" if has_numeric else "missing_provenance"
            raise PydanticCustomError(
                reason,
                "range constraint lacks a provenance label",
            )
        return data

    @model_validator(mode="after")
    def _bounds_must_be_ordered_and_labelled(self) -> RangeConstraint:
        """``lower <= upper`` when bounded, and the bound must not be ``unverified``."""
        if self.upper is not None and self.upper < self.lower:
            raise PydanticCustomError(
                "invalid_range_constraint",
                "upper {upper} is below lower {lower}",
                {"upper": self.upper, "lower": self.lower},
            )
        if self.provenance is EvidenceStatus.UNVERIFIED:
            raise PydanticCustomError(
                "unverified_range_constraint",
                "range [{lower}, {upper}] carries provenance 'unverified'; label it",
                {"lower": self.lower, "upper": self.upper},
            )
        return self


class PipelineValueMeta(BaseModel):
    """Compile-time value metadata for a port, modelled on ``torch.export`` ``FakeTensor``.

    Carries symbolic shape, element dtype, and declared device residency without requiring a
    tensor runtime to be imported.

    Attributes:
        size: Tuple of literal integers or symbolic ``SymInt`` dimension names, or ``None``
            when shape metadata is not recorded.
        dtype: Declared element type (for example, ``"fp16"`` or ``"int64"``), or ``None``.
        device: Declared residency hint (for example, ``"metal"`` or ``"sm8750"``), or
            ``None``. Device placement decisions belong to Spec 13, not the IR.
        port_kind: The ``PortKind`` dialect type carried by this value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    size: tuple[SymInt, ...] | None = None
    dtype: str | None = None
    device: str | None = None
    port_kind: PortKind

    def symbols(self) -> frozenset[str]:
        """Collect all symbolic ``SymInt`` dimension names present in ``size``.

        Returns:
            Frozen set of string dimension symbols (empty when ``size`` is ``None`` or static).
        """
        if self.size is None:
            return frozenset()
        return frozenset(entry for entry in self.size if isinstance(entry, str))


class PipelineOperand(BaseModel):
    """Directed edge representing one upstream operation result consumed by a stage.

    Carrying ``kind`` and optional ``val`` directly on the edge lets a stage validate its
    port contract locally before whole-graph ordering runs.

    Attributes:
        producer_id: Identifier of the upstream ``PipelineStageIR`` producing this value.
        kind: ``PortKind`` payload crossing the edge.
        port_name: Optional target slot name matching a ``PortConstraint`` in the
            consumer's ``input_ports`` signature.
        val: Optional ``PipelineValueMeta`` describing the value shape, dtype, and device.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    producer_id: str = Field(min_length=1)
    kind: PortKind
    port_name: str | None = Field(default=None, min_length=1)
    val: PipelineValueMeta | None = None


class PipelineNodeMeta(BaseModel):
    """The guaranteed metadata schema on every operation — torch.export's ``Node.meta`` contract.

    torch.export guarantees that ``call_function`` nodes have and *only* have a fixed set of meta
    keys. The pipeline makes the same promise, so a consumer can rely on the schema rather than
    probing for keys.

    ``provenance`` and ``expected_ms`` **mirror** the operation's attributes rather than being a
    second source of truth; divergence raises ``meta_attribute_mismatch``.

    Attributes:
        stack_trace: Where the operation was declared — the builder call or the synthesis site. The
            analogue of torch.export's ``stack_trace``.
        val: The result value's metadata, or a pytree of metadata/symbols.
        nn_module_stack: The source module stack when a peer graph adapter supplied one; ``None``
            otherwise. Mirrors torch.export's ``nn_module_stack``.
        provenance: Mirrors the operation's ``provenance`` attribute.
        expected_ms: Mirrors the operation's ``expected_ms`` attribute; ``None`` means not recorded.
        source_ref: A reference to a peer ``ExportedProgram``, when the operation came from one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    stack_trace: str = Field(min_length=1)
    val: PipelineValueMeta | tuple[PipelineValueMeta | SymInt, ...] | None = None
    nn_module_stack: tuple[str, ...] | None = None
    provenance: EvidenceStatus
    expected_ms: float | None = None
    source_ref: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _require_guaranteed_meta_keys(cls, data: Any) -> Any:
        """Fail with ``missing_meta_field`` when required guaranteed schema keys are absent."""
        if isinstance(data, Mapping):
            for key in ("stack_trace", "provenance"):
                if data.get(key) is None:
                    raise PydanticCustomError(
                        "missing_meta_field",
                        "PipelineNodeMeta missing guaranteed field {field!r}",
                        {"field": key},
                    )
        return data


class FederationMember(BaseModel):
    """One execution domain participating in a federated stage.

    A member is a *domain*, not a device: an edge AMD node and a cloud NVIDIA pool are each one
    member, however many accelerators they contain — the per-device question is placement (Spec 13).

    Attributes:
        domain_id: Stable name for the domain, unique within its federation.
        target_key: A key of :data:`paretoplanner.targets.TARGETS` — validated, never invented.
        share_pct: Percentage of the stage's work, in ``(0, 100]``. Read in the light of the
            operation's :class:`Arbitration`.
        expected_ms: Declared latency in milliseconds; ``None`` means *not recorded*.
        provenance: Where ``expected_ms`` (and ``share_pct``) came from. Required.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain_id: str = Field(min_length=1)
    target_key: str = Field(description="A key of targets.TARGETS; validated on construction.")
    share_pct: float = Field(gt=0.0, le=100.0)
    expected_ms: float | None = Field(default=None, gt=0.0)
    provenance: EvidenceStatus

    @model_validator(mode="before")
    @classmethod
    def _require_member_provenance(cls, data: Any) -> Any:
        """Fail with ``unlabelled_number`` / ``missing_provenance`` when ``provenance`` is absent."""
        if isinstance(data, Mapping) and data.get("provenance") is None:
            has_numeric = (
                data.get("expected_ms") is not None or data.get("share_pct") is not None
            )
            reason = "unlabelled_number" if has_numeric else "missing_provenance"
            raise PydanticCustomError(
                reason,
                "federation member {domain_id!r} lacks a provenance label",
                {"domain_id": str(data.get("domain_id", "<unknown>"))},
            )
        return data
    model: str | None = Field(
        default=None,
        description=(
            "The model whose latency this is, when it differs from its peers. A federation "
            "aggregates comparable numbers; a member on a different model must declare it so a "
            "reader can see that the aggregate mixes workloads."
        ),
    )
    notes: str | None = Field(
        default=None,
        description=(
            "Evidence summary for this domain, in one line a reviewer can check against the job log "
            "— e.g. 'HTP 2081/2081 ops, int32 IO, 326.6 MB DLC, graph_exec 4.612 ms (job j5qj2nw4g)'. "
            "Free text, but it must name something re-derivable; a note that cannot be checked is "
            "worse than no note."
        ),
    )

    @model_validator(mode="after")
    def _target_must_exist(self) -> FederationMember:
        """Reject a ``target_key`` that :data:`TARGETS` does not define."""
        if self.target_key not in TARGETS:
            raise PydanticCustomError(
                "unknown_federation_target",
                "member {domain_id!r} names target {target!r}, which is not in targets.TARGETS "
                "({known} known targets)",
                {"domain_id": self.domain_id, "target": self.target_key, "known": len(TARGETS)},
            )
        return self

    @model_validator(mode="after")
    def _no_unlabelled_latency(self) -> FederationMember:
        """A numeric latency must be labelled stronger than ``unverified``."""
        if self.expected_ms is not None and self.provenance is EvidenceStatus.UNVERIFIED:
            raise PydanticCustomError(
                "unlabelled_latency",
                "member {domain_id!r} declares expected_ms={ms} with provenance 'unverified'",
                {"domain_id": self.domain_id, "ms": self.expected_ms},
            )
        return self


class FederationSpec(BaseModel):
    """Several execution domains serving **one** operation, and the arbitration between them.

    This is the ``pipeline.infer`` operation's member data. It is deliberately **not** sugar for
    ``prefill + decode``:

    * *"prefill on AMD, decode on NVIDIA"* is **two ordinary operations with an edge**. Those halves
      are bound by different physics and by a KV hand-off Spec 13 prices.
    * *"one stage served by AMD and NVIDIA together"* is **this**.

    A federation is also **not a second graph**: members live inside the operation as attribute data,
    so cycle detection and topological order stay properties of operations only. The arbitration
    policy lives on the operation (:attr:`PipelineStageIR.arbitration`), not here — an operation has
    one policy.

    Attributes:
        members: At least two domains. One member is not a federation.
        aggregation: How the members' latencies became :attr:`derived_ms`.
        derived_ms: The operation's latency, or ``None`` when a member's latency is unrecorded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    members: tuple[FederationMember, ...] = Field(min_length=1)
    aggregation: Aggregation
    derived_ms: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _needs_at_least_two_members(self) -> FederationSpec:
        """One member is a stage, not a federation."""
        if len(self.members) < 2:
            raise PydanticCustomError(
                "federation_needs_members",
                "a federation needs at least 2 domains, got {count} ({domains})",
                {
                    "count": len(self.members),
                    "domains": ", ".join(m.domain_id for m in self.members) or "none",
                },
            )
        return self

    @model_validator(mode="after")
    def _domain_ids_must_be_unique(self) -> FederationSpec:
        """Two members with one ``domain_id`` cannot be told apart in an error or a breakdown."""
        seen: set[str] = set()
        for member in self.members:
            if member.domain_id in seen:
                raise PydanticCustomError(
                    "duplicate_domain_id",
                    "federation reuses domain_id {domain_id!r}",
                    {"domain_id": member.domain_id},
                )
            seen.add(member.domain_id)
        return self

    @model_validator(mode="after")
    def _derived_ms_must_match_members(self) -> FederationSpec:
        """A declared latency must equal the aggregate of the members' latencies."""
        if self.derived_ms is None:
            return self
        computed = self.derived_ms_from_members()
        if computed is None:
            # A member's latency is unrecorded, so no aggregate exists. Accepting a numeric
            # derived_ms here would let a fabricated latency into the operation, because
            # `_federation_rules` only compares expected_ms to derived_ms — both could be fabricated.
            # Spec §3.5: "if any required member latency is None, derived_ms is None".
            raise PydanticCustomError(
                "federation_derived_mismatch",
                "derived_ms={declared} is declared but a member's expected_ms is unrecorded, so no "
                "aggregate exists; set derived_ms=None",
                {"declared": self.derived_ms},
            )
        if abs(computed - self.derived_ms) > 1e-9:
            raise PydanticCustomError(
                "federation_derived_mismatch",
                "derived_ms={declared} does not match {aggregation} over members ({computed})",
                {
                    "declared": self.derived_ms,
                    "aggregation": self.aggregation,
                    "computed": computed,
                },
            )
        return self

    def derived_ms_from_members(self) -> float | None:
        """Compute the aggregated latency in milliseconds from ``members``.

        Applies ``aggregation`` (``"max"``, ``"min"``, ``"sum"``, or ``"primary"`` using
        ``members[0]``). If any member's ``expected_ms`` is ``None``, returns ``None`` rather
        than estimating a missing measurement.

        Returns:
            Aggregated latency in milliseconds, or ``None`` if any member latency is missing.
        """
        values = [member.expected_ms for member in self.members]
        if any(value is None for value in values):
            return None
        recorded = [value for value in values if value is not None]
        if self.aggregation == "max":
            return max(recorded)
        if self.aggregation == "min":
            return min(recorded)
        if self.aggregation == "sum":
            return sum(recorded)
        return recorded[0]

    def trust(self) -> EvidenceStatus:
        """Return the weakest provenance across all federation members.

        Uses ``paretoplanner.evidence.min_trust`` so a single unmeasured or vendor-claimed
        member prevents the federation from being labelled ``measured``.

        Returns:
            The weakest ``EvidenceStatus`` among ``members``.
        """
        return min_trust(*(member.provenance for member in self.members))


class ConversionTarget(BaseModel):
    """What a per-target dialect considers legal — MLIR's conversion target.

    Injected by a target adapter at the adapter boundary (never constructed inside ``pipeline/``),
    so progressive lowering can be checked without the core knowing any vendor. An operation that
    cannot be legalized must fail with a named reason, never be silently dropped.

    Attributes:
        dialect: The target dialect's name, e.g. ``"qnn"``, ``"metal"``, ``"cuda"``.
        legal_ops: Operation names the target accepts.
        legal_types: :class:`PortKind` values the target accepts.
        required_attrs: Attribute names an operation must carry to be legal.
        provenance: Where the target description came from. Mandatory.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dialect: str = Field(min_length=1)
    legal_ops: frozenset[str]
    legal_types: frozenset[PortKind]
    required_attrs: frozenset[str]
    provenance: EvidenceStatus

    @field_serializer("legal_ops", "required_attrs")
    def _serialize_str_set(self, value: frozenset[str]) -> list[str]:
        """Serialize string sets in sorted order for deterministic JSON digests."""
        return sorted(value)

    @field_serializer("legal_types")
    def _serialize_legal_types(self, value: frozenset[PortKind]) -> list[str]:
        """Serialize ``legal_types`` in sorted order for deterministic JSON digests."""
        return sorted(kind.value for kind in value)

    @model_validator(mode="before")
    @classmethod
    def _require_target_provenance(cls, data: Any) -> Any:
        """Fail with ``missing_provenance`` when ``provenance`` is absent."""
        if isinstance(data, Mapping) and data.get("provenance") is None:
            raise PydanticCustomError(
                "missing_provenance",
                "conversion target {dialect!r} lacks mandatory provenance",
                {"dialect": str(data.get("dialect", "<unknown>"))},
            )
        return data

    @model_validator(mode="after")
    def _must_be_labelled(self) -> ConversionTarget:
        """A conversion target with no basis is a guess about what a vendor accepts."""
        if self.provenance is EvidenceStatus.UNVERIFIED:
            raise PydanticCustomError(
                "unlabelled_target",
                "conversion target {dialect!r} carries provenance 'unverified'; label it",
                {"dialect": self.dialect},
            )
        return self


class PipelineStageIR(BaseModel):
    """Single immutable operation in an inference pipeline DAG (aligned with ``torch.fx.Node``).

    Each ``PipelineStageIR`` represents either a single-domain stage (``"pipeline.stage"``) or
    a multi-domain federated stage (``"pipeline.infer"``) with **one output port and zero
    regions**. All fields are frozen on construction so serialized IR, topological order, and
    provenance-rolled metrics remain consistent.

    Operation lifecycle:
        1. **Port verification:** Incoming ``operands`` are checked against ``input_ports``
           (if declared), else ``accepted_input_kinds`` (``AnyTypeOf``), else ``input_kind``.
           ``result.port_kind`` must match ``output_kind``.
        2. **Evidence & meta mirroring:** Numeric ``expected_ms`` cannot use ``unverified``
           provenance, and ``meta.provenance`` / ``meta.expected_ms`` must match the top-level
           attributes.
        3. **Symbolic shape bounds:** Every ``SymInt`` string symbol in ``result.size``,
           ``operands[*].val.size``, or ``meta.val`` must appear in ``range_constraints``.
        4. **Federation rules:** When ``op == "pipeline.infer"``, ``intent`` must be
           ``prefill`` or ``decode``, ``arbitration`` and ``federation`` are required, and
           operation ``provenance`` must equal ``federation.trust()``.

    Attributes:
        id: Unique operation identifier within the pipeline.
        op: MLIR operation name (``"pipeline.stage"`` or ``"pipeline.infer"``).
        intent: Published stage role from ``StageIntent`` (``etl``, ``preprocess``,
            ``prefill``, ``decode``, ``postprocess``).
        bound: Dominating roofline limit from ``StageBound``.
        input_kind: Declared input ``PortKind``. Set to ``PortKind.ANY`` for heterogeneous
            multi-input operations and narrow via ``accepted_input_kinds`` or ``input_ports``.
        accepted_input_kinds: Optional unordered set of concrete ``PortKind`` values accepted
            by this operation (MLIR ``AnyTypeOf<[...]>``). Rejects ``PortKind.ANY``.
        input_ports: Optional ordered tuple of named ``PortConstraint`` slots defining a
            per-port input signature. Supports positional wiring (with at most one trailing
            ``optional``/``variadic`` slot) or explicit ``PipelineOperand.port_name`` wiring.
        output_kind: Declared ``PortKind`` emitted by ``result``.
        expected_ms: Declared stage latency in milliseconds, or ``None`` if unrecorded.
        provenance: Mandatory ``EvidenceStatus`` explaining the source of ``expected_ms``.
        arbitration: Federation routing policy (required iff ``op == "pipeline.infer"``).
        operands: Ordered tuple of incoming ``PipelineOperand`` edges.
        result: Single output port metadata (``PipelineValueMeta``).
        meta: Guaranteed ``PipelineNodeMeta`` projection mirroring ``provenance`` and
            ``expected_ms``.
        federation: Multi-domain ``FederationSpec`` attribute (required iff
            ``op == "pipeline.infer"``).
        range_constraints: Read-only mapping from ``SymInt`` symbol name to labelled
            ``RangeConstraint`` bounds.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    op: Literal["pipeline.stage", "pipeline.infer"] = "pipeline.stage"
    intent: StageIntent
    bound: StageBound
    input_kind: PortKind
    accepted_input_kinds: frozenset[PortKind] | None = None
    input_ports: tuple[PortConstraint, ...] = ()
    output_kind: PortKind
    expected_ms: float | None = Field(default=None, gt=0.0)
    provenance: EvidenceStatus
    arbitration: Arbitration | None = None
    operands: tuple[PipelineOperand, ...] = ()
    result: PipelineValueMeta
    meta: PipelineNodeMeta
    federation: FederationSpec | None = None
    range_constraints: Mapping[str, RangeConstraint] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _require_provenance_and_meta(cls, data: Any) -> Any:
        """Fail with named reasons when mandatory ``provenance`` or ``meta`` is absent."""
        if isinstance(data, Mapping):
            if data.get("provenance") is None:
                reason = (
                    "unlabelled_number"
                    if data.get("expected_ms") is not None
                    else "missing_provenance"
                )
                raise PydanticCustomError(
                    reason,
                    "stage {stage_id!r} lacks mandatory provenance",
                    {"stage_id": str(data.get("id", "<unknown>"))},
                )
            if data.get("meta") is None:
                raise PydanticCustomError(
                    "missing_meta_field",
                    "stage {stage_id!r} lacks guaranteed meta schema",
                    {"stage_id": str(data.get("id", "<unknown>"))},
                )
        return data

    @field_validator("range_constraints", mode="after")
    @classmethod
    def _freeze_range_constraints(
        cls, value: Mapping[str, RangeConstraint]
    ) -> Mapping[str, RangeConstraint]:
        """Wrap ``range_constraints`` in a read-only ``MappingProxyType``.

        Args:
            value: Validated mapping of symbolic dimension names to ``RangeConstraint``.

        Returns:
            Read-only mapping proxy preventing post-construction mutation.
        """
        return MappingProxyType(dict(value))

    @field_serializer("range_constraints")
    def _serialize_range_constraints(
        self, value: Mapping[str, RangeConstraint]
    ) -> dict[str, RangeConstraint]:
        """Serialize ``MappingProxyType`` as a plain ``dict`` for lossless JSON round-trips.

        Args:
            value: Read-only ``range_constraints`` mapping.

        Returns:
            Plain dictionary copy suitable for Pydantic JSON serialization.
        """
        return dict(value)

    @field_serializer("accepted_input_kinds")
    def _serialize_accepted_input_kinds(
        self, value: frozenset[PortKind] | None
    ) -> list[str] | None:
        """Serialize ``accepted_input_kinds`` in sorted order for deterministic JSON digests."""
        if value is None:
            return None
        return sorted(kind.value for kind in value)

    @property
    def upstream_ids(self) -> tuple[str, ...]:
        """Return upstream producer IDs in ``operands`` declaration order.

        Returns:
            Tuple of upstream operation identifiers forming incoming DAG edges.
        """
        return tuple(operand.producer_id for operand in self.operands)

    @property
    def effective_accepted_input_kinds(self) -> frozenset[PortKind]:
        """Return the effective set of ``PortKind`` values accepted on input.

        Prefers ``input_ports`` when declared, then ``accepted_input_kinds``, and falls back
        to ``{input_kind}``.

        Returns:
            Frozen set of accepted input ``PortKind`` values.
        """
        if self.input_ports:
            return frozenset().union(*(slot.allowed_kinds for slot in self.input_ports))
        if self.accepted_input_kinds is not None:
            return self.accepted_input_kinds
        return frozenset({self.input_kind})

    @property
    def effective_ms(self) -> float | None:
        """Return the effective latency in milliseconds for this operation.

        Returns ``federation.derived_ms`` when federated, otherwise ``expected_ms``.

        Returns:
            Latency in milliseconds, or ``None`` if not recorded.
        """
        if self.federation is not None and self.federation.derived_ms is not None:
            return self.federation.derived_ms
        return self.expected_ms

    @property
    def effective_provenance(self) -> EvidenceStatus:
        """Return the weakest provenance across this stage and its ``federation``.

        Uses ``paretoplanner.evidence.min_trust``.

        Returns:
            Weakest ``EvidenceStatus`` across the operation and any federation members.
        """
        if self.federation is None:
            return self.provenance
        return min_trust(self.provenance, self.federation.trust())

    # -- validators ---------------------------------------------------------------------------

    @model_validator(mode="after")
    def _result_kind_must_match_output_kind(self) -> PipelineStageIR:
        """The result's declared type must be the operation's ``output_kind``."""
        if self.result.port_kind is not self.output_kind:
            raise PydanticCustomError(
                "port_kind_mismatch",
                "result carries {result!r} but output_kind is {declared!r}",
                {"result": self.result.port_kind.value, "declared": self.output_kind.value},
            )
        return self

    @model_validator(mode="after")
    def _operand_kinds_must_satisfy_input_kind(self) -> PipelineStageIR:
        """Verify incoming operands against ``input_ports``, ``accepted_input_kinds``, or ``input_kind``.

        Precedence mirrors MLIR ODS / ONNX operator schemas:
        1. ``accepted_input_kinds`` (if given) must be non-empty, exclude ``PortKind.ANY``, and
           include ``input_kind`` when ``input_kind`` is concrete.
        2. ``input_ports`` (if non-empty) defines named/positional :class:`PortConstraint` slots
           and overrides the ``PortKind.ANY`` blanket escape hatch.
        3. Otherwise, ``accepted_input_kinds`` acts as an ``AnyTypeOf<[...]>`` union check, or
           ``input_kind`` is checked directly (with bare ``PortKind.ANY`` accepting anything).
        """
        if self.accepted_input_kinds is not None:
            if not self.accepted_input_kinds:
                raise PydanticCustomError(
                    "port_kind_mismatch",
                    "stage {stage!r} declared an empty accepted_input_kinds set",
                    {"stage": self.id},
                )
            if PortKind.ANY in self.accepted_input_kinds:
                raise PydanticCustomError(
                    "port_kind_mismatch",
                    "stage {stage!r} may not include PortKind.ANY in accepted_input_kinds",
                    {"stage": self.id},
                )
            if self.input_kind is not PortKind.ANY and self.input_kind not in self.accepted_input_kinds:
                raise PydanticCustomError(
                    "port_kind_mismatch",
                    "stage {stage!r} has input_kind={kind!r} outside accepted_input_kinds",
                    {"stage": self.id, "kind": self.input_kind.value},
                )

        if self.input_ports:
            self._validate_input_ports()
            return self

        if self.accepted_input_kinds is not None:
            for operand in self.operands:
                if operand.kind not in self.accepted_input_kinds:
                    allowed = ", ".join(sorted(k.value for k in self.accepted_input_kinds))
                    raise PydanticCustomError(
                        "port_kind_mismatch",
                        "operand from {producer!r} carries {kind!r} which is not in "
                        "{stage!r} accepted_input_kinds ({allowed})",
                        {
                            "producer": operand.producer_id,
                            "kind": operand.kind.value,
                            "stage": self.id,
                            "allowed": allowed,
                        },
                    )
            return self

        if self.input_kind is PortKind.ANY:
            return self
        for operand in self.operands:
            if operand.kind is not self.input_kind:
                raise PydanticCustomError(
                    "port_kind_mismatch",
                    "operand from {producer!r} carries {kind!r} but {stage!r} accepts {accepts!r}",
                    {
                        "producer": operand.producer_id,
                        "kind": operand.kind.value,
                        "stage": self.id,
                        "accepts": self.input_kind.value,
                    },
                )
        return self

    def _validate_input_ports(self) -> None:
        """Validate ``input_ports`` consistency and bind every operand to its slot."""
        by_name: dict[str, PortConstraint] = {}
        for slot in self.input_ports:
            if slot.name in by_name:
                raise PydanticCustomError(
                    "port_kind_mismatch",
                    "stage {stage!r} declares duplicate input port name {slot!r}",
                    {"stage": self.id, "slot": slot.name},
                )
            if self.accepted_input_kinds is not None and not slot.allowed_kinds <= self.accepted_input_kinds:
                raise PydanticCustomError(
                    "port_kind_mismatch",
                    "port {slot!r} on {stage!r} allows kinds outside accepted_input_kinds",
                    {"slot": slot.name, "stage": self.id},
                )
            by_name[slot.name] = slot

        union_kinds = frozenset().union(*(slot.allowed_kinds for slot in self.input_ports))
        if self.input_kind is not PortKind.ANY and self.input_kind not in union_kinds:
            raise PydanticCustomError(
                "port_kind_mismatch",
                "stage {stage!r} has input_kind={kind!r} incompatible with input_ports",
                {"stage": self.id, "kind": self.input_kind.value},
            )

        named_flags = [operand.port_name is not None for operand in self.operands]
        if any(named_flags) and not all(named_flags):
            raise PydanticCustomError(
                "port_kind_mismatch",
                "stage {stage!r} mixes named and positional operands; set port_name on all or none",
                {"stage": self.id},
            )

        if self.operands and all(named_flags):
            counts: dict[str, int] = {slot.name: 0 for slot in self.input_ports}
            for operand in self.operands:
                assert operand.port_name is not None
                slot = by_name.get(operand.port_name)
                if slot is None:
                    raise PydanticCustomError(
                        "port_kind_mismatch",
                        "operand from {producer!r} targets unknown port {slot!r} on {stage!r}",
                        {
                            "producer": operand.producer_id,
                            "slot": operand.port_name,
                            "stage": self.id,
                        },
                    )
                if not slot.accepts(operand.kind):
                    raise PydanticCustomError(
                        "port_kind_mismatch",
                        "operand from {producer!r} carries {kind!r} for port {slot!r} on "
                        "{stage!r}, which accepts {allowed}",
                        {
                            "producer": operand.producer_id,
                            "kind": operand.kind.value,
                            "slot": slot.name,
                            "stage": self.id,
                            "allowed": ", ".join(sorted(k.value for k in slot.allowed_kinds)),
                        },
                    )
                counts[slot.name] += 1
            for slot in self.input_ports:
                count = counts[slot.name]
                if slot.arity is PortArity.SINGLE and count != 1:
                    raise PydanticCustomError(
                        "port_kind_mismatch",
                        "port {slot!r} on {stage!r} requires 1 operand, got {count}",
                        {"slot": slot.name, "stage": self.id, "count": count},
                    )
                if slot.arity is PortArity.OPTIONAL and count > 1:
                    raise PydanticCustomError(
                        "port_kind_mismatch",
                        "optional port {slot!r} on {stage!r} accepts at most 1 operand, got {count}",
                        {"slot": slot.name, "stage": self.id, "count": count},
                    )
            return

        # Positional binding: only unambiguous when at most one non-SINGLE slot is at the tail.
        non_single_indices = [
            idx for idx, slot in enumerate(self.input_ports) if slot.arity is not PortArity.SINGLE
        ]
        if len(non_single_indices) > 1 or (
            len(non_single_indices) == 1 and non_single_indices[0] != len(self.input_ports) - 1
        ):
            raise PydanticCustomError(
                "port_kind_mismatch",
                "stage {stage!r} has non-trailing or multiple optional/variadic ports; "
                "specify PipelineOperand.port_name",
                {"stage": self.id},
            )

        required_slots = [s for s in self.input_ports if s.arity is PortArity.SINGLE]
        tail_slot = self.input_ports[-1] if non_single_indices else None
        if len(self.operands) < len(required_slots):
            missing = required_slots[len(self.operands)].name
            raise PydanticCustomError(
                "port_kind_mismatch",
                "stage {stage!r} missing required operand for port {slot!r}",
                {"stage": self.id, "slot": missing},
            )
        for slot, operand in zip(required_slots, self.operands, strict=False):
            if not slot.accepts(operand.kind):
                raise PydanticCustomError(
                    "port_kind_mismatch",
                    "operand from {producer!r} carries {kind!r} for port {slot!r} on "
                    "{stage!r}, which accepts {allowed}",
                    {
                        "producer": operand.producer_id,
                        "kind": operand.kind.value,
                        "slot": slot.name,
                        "stage": self.id,
                        "allowed": ", ".join(sorted(k.value for k in slot.allowed_kinds)),
                    },
                )

        remaining = self.operands[len(required_slots) :]
        if tail_slot is None:
            if remaining:
                raise PydanticCustomError(
                    "port_kind_mismatch",
                    "stage {stage!r} received {got} operands for {expected} input port(s)",
                    {
                        "stage": self.id,
                        "got": len(self.operands),
                        "expected": len(self.input_ports),
                    },
                )
            return

        if tail_slot.arity is PortArity.OPTIONAL and len(remaining) > 1:
            raise PydanticCustomError(
                "port_kind_mismatch",
                "optional port {slot!r} on {stage!r} accepts at most 1 operand, got {count}",
                {"slot": tail_slot.name, "stage": self.id, "count": len(remaining)},
            )
        for operand in remaining:
            if not tail_slot.accepts(operand.kind):
                raise PydanticCustomError(
                    "port_kind_mismatch",
                    "operand from {producer!r} carries {kind!r} for port {slot!r} on "
                    "{stage!r}, which accepts {allowed}",
                    {
                        "producer": operand.producer_id,
                        "kind": operand.kind.value,
                        "slot": tail_slot.name,
                        "stage": self.id,
                        "allowed": ", ".join(sorted(k.value for k in tail_slot.allowed_kinds)),
                    },
                )

    @model_validator(mode="after")
    def _no_unlabelled_latency(self) -> PipelineStageIR:
        """A numeric latency must be labelled stronger than ``unverified``."""
        if self.expected_ms is not None and self.provenance is EvidenceStatus.UNVERIFIED:
            raise PydanticCustomError(
                "unlabelled_latency",
                "stage {stage_id!r} declares expected_ms={ms} with provenance 'unverified'",
                {"stage_id": self.id, "ms": self.expected_ms},
            )
        return self

    @model_validator(mode="after")
    def _meta_must_mirror_attributes(self) -> PipelineStageIR:
        """``meta.provenance`` / ``meta.expected_ms`` are projections, not a second source of truth."""
        if self.meta.provenance is not self.provenance:
            raise PydanticCustomError(
                "meta_attribute_mismatch",
                "meta.provenance={meta!r} != provenance={attr!r} on {stage!r}",
                {
                    "meta": self.meta.provenance.value,
                    "attr": self.provenance.value,
                    "stage": self.id,
                },
            )
        if self.meta.expected_ms != self.expected_ms:
            raise PydanticCustomError(
                "meta_attribute_mismatch",
                "meta.expected_ms={meta} != expected_ms={attr} on {stage!r}",
                {"meta": self.meta.expected_ms, "attr": self.expected_ms, "stage": self.id},
            )
        return self

    @model_validator(mode="after")
    def _federation_rules(self) -> PipelineStageIR:
        """``pipeline.infer`` requires a federation and a policy; ``pipeline.stage`` forbids both."""
        if self.op == "pipeline.infer":
            if self.federation is None or self.arbitration is None:
                raise PydanticCustomError(
                    "illegal_federation_region",
                    "{stage!r} is pipeline.infer but has federation={fed} arbitration={arb}",
                    {
                        "stage": self.id,
                        "fed": self.federation is not None,
                        "arb": self.arbitration.value if self.arbitration else None,
                    },
                )
            if self.intent not in (StageIntent.PREFILL, StageIntent.DECODE):
                raise PydanticCustomError(
                    "federation_intent_not_infer",
                    "{stage!r} federates intent {intent!r}; only prefill or decode may federate",
                    {"stage": self.id, "intent": self.intent.value},
                )
            expected = self.arbitration.expected_aggregation
            if self.federation.aggregation != expected:
                raise PydanticCustomError(
                    "federation_aggregation_mismatch",
                    "arbitration {arbitration!r} implies aggregation {expected!r}, got {actual!r}",
                    {
                        "arbitration": self.arbitration.value,
                        "expected": expected,
                        "actual": self.federation.aggregation,
                    },
                )
            if self.expected_ms != self.federation.derived_ms:
                raise PydanticCustomError(
                    "federation_derived_mismatch",
                    "expected_ms={ms} != federation.derived_ms={derived} on {stage!r}",
                    {
                        "ms": self.expected_ms,
                        "derived": self.federation.derived_ms,
                        "stage": self.id,
                    },
                )
            # Spec §3.5: "Operation provenance is min_trust(*member_provenances); declared by the
            # federation rule, not inferred". Enforced here so the dossier's `provenance` attribute
            # (not the `effective_provenance` property) cannot overstate the federation.
            weakest = self.federation.trust()
            if self.provenance is not weakest:
                raise PydanticCustomError(
                    "federation_provenance_mismatch",
                    "operation provenance {declared!r} != weakest member {weakest!r} on {stage!r}",
                    {"declared": self.provenance.value, "weakest": weakest.value, "stage": self.id},
                )
        elif self.federation is not None or self.arbitration is not None:
            raise PydanticCustomError(
                "illegal_federation_region",
                "{stage!r} is pipeline.stage but carries federation/arbitration",
                {"stage": self.id},
            )
        return self

    @model_validator(mode="after")
    def _static_split_must_account_for_all_traffic(self) -> PipelineStageIR:
        """For ``static_split``, shares must total 100 % (±0.5)."""
        if self.arbitration is not Arbitration.STATIC_SPLIT or self.federation is None:
            return self
        total = sum(member.share_pct for member in self.federation.members)
        if abs(total - 100.0) > 0.5:
            raise PydanticCustomError(
                "federation_share_total",
                "static_split shares total {total} %, expected 100 +/- 0.5 (members: {members})",
                {
                    "total": round(total, 3),
                    "members": ", ".join(
                        f"{m.domain_id}={m.share_pct}" for m in self.federation.members
                    ),
                },
            )
        return self

    @model_validator(mode="after")
    def _symbols_must_be_bounded(self) -> PipelineStageIR:
        """Every symbolic dimension must have a declared range constraint."""
        symbols: set[str] = set(self.result.symbols())
        # `meta.val` may be a single value or a pytree of values/symbols; both must be bounded.
        if isinstance(self.meta.val, PipelineValueMeta):
            symbols |= set(self.meta.val.symbols())
        elif isinstance(self.meta.val, tuple):
            for entry in self.meta.val:
                if isinstance(entry, PipelineValueMeta):
                    symbols |= set(entry.symbols())
                elif isinstance(entry, str):
                    symbols.add(entry)
        for operand in self.operands:
            if operand.val is not None:
                symbols |= set(operand.val.symbols())
        unbounded = sorted(symbols - set(self.range_constraints))
        if unbounded:
            raise PydanticCustomError(
                "unknown_symint",
                "symbolic dimensions {symbols} have no range_constraints on {stage!r}",
                {"symbols": ", ".join(unbounded), "stage": self.id},
            )
        return self

    @model_validator(mode="after")
    def _must_not_depend_on_itself(self) -> PipelineStageIR:
        """A self-edge is a one-operation cycle; catching it here names the stage directly."""
        if self.id in self.upstream_ids:
            raise PydanticCustomError(
                "cycle_detected",
                "stage {stage_id!r} lists itself as an upstream ({stage_id} -> {stage_id})",
                {"stage_id": self.id},
            )
        return self


def topological_order(stages: Sequence[PipelineStageIR]) -> tuple[PipelineStageIR, ...]:
    """Validate pipeline graph invariants and return operations in topological order.

    Runs deterministic Kahn's topological sort (breaking ties alphabetically by ``id``) so
    every producer precedes its consumers, then verifies that every ``PipelineOperand.kind``
    matches its producer's ``result.port_kind``.

    Args:
        stages: Unordered sequence of ``PipelineStageIR`` operations forming a pipeline DAG.

    Returns:
        Tuple of ``PipelineStageIR`` operations ordered from sources to sinks.

    Raises:
        TopologyError: Raised with reason ``"duplicate_stage_id"``, ``"dangling_edge"``, or
            ``"cycle_detected"`` (including the full cycle path) when the graph is malformed.
        PortContractError: Raised with reason ``"operand_mismatch"`` when an edge's declared
            ``PipelineOperand.kind`` disagrees with the producer's ``result.port_kind``.
    """
    by_id: dict[str, PipelineStageIR] = {}
    for stage in stages:
        if stage.id in by_id:
            raise TopologyError("duplicate_stage_id", f"stage id {stage.id!r} appears twice")
        by_id[stage.id] = stage

    for stage in stages:
        for operand in stage.operands:
            if operand.producer_id not in by_id:
                raise TopologyError(
                    "dangling_edge",
                    f"stage {stage.id!r} lists upstream {operand.producer_id!r}, which is not in the "
                    f"pipeline ({len(by_id)} stages: {', '.join(sorted(by_id))})",
                )

    remaining: dict[str, set[str]] = {stage.id: set(stage.upstream_ids) for stage in stages}
    ordered: list[PipelineStageIR] = []
    while remaining:
        ready = sorted(stage_id for stage_id, ups in remaining.items() if not ups)
        if not ready:
            cycle = _find_cycle(remaining)
            raise TopologyError(
                "cycle_detected", " -> ".join([*cycle, cycle[0]]) if cycle else "unknown cycle"
            )
        for stage_id in ready:
            ordered.append(by_id[stage_id])
            del remaining[stage_id]
        for ups in remaining.values():
            ups.difference_update(ready)

    # The payload contract is checked **after** the graph is known to be orderable: a cyclic graph is
    # the more fundamental defect, and reporting a port mismatch from inside a cycle would send the
    # reader to the wrong place.
    for stage in stages:
        for operand in stage.operands:
            producer = by_id[operand.producer_id]
            # The operand's declared kind must match what the producer actually emits, or an edge
            # can carry a payload neither end agreed on.
            if operand.kind is not producer.result.port_kind:
                raise PortContractError(
                    "operand_mismatch",
                    f"operand from {operand.producer_id!r} claims {operand.kind.value!r} but that "
                    f"operation's result is {producer.result.port_kind.value!r}",
                )
    return tuple(ordered)


def _find_cycle(remaining: Mapping[str, Iterable[str]]) -> list[str]:
    """Find a concrete cycle path among operations that failed topological ordering.

    Args:
        remaining: Unscheduled operation IDs mapped to their remaining unsatisfied upstream IDs.

    Returns:
        Ordered list of stage IDs forming a single cycle without repeating the starting ID.
    """
    state: dict[str, int] = {}  # 0 = unseen, 1 = on stack, 2 = done
    path: list[str] = []

    def visit(node: str) -> list[str] | None:
        if state.get(node) == 1:
            return path[path.index(node) :]
        if state.get(node) == 2:
            return None
        state[node] = 1
        path.append(node)
        for upstream in remaining.get(node, ()):
            found = visit(upstream)
            if found is not None:
                return found
        path.pop()
        state[node] = 2
        return None

    for start in sorted(remaining):
        found = visit(start)
        if found is not None:
            return found
    return []
