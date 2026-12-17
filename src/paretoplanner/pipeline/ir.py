"""The typed topology of an end-to-end inference pipeline — Spec 16 (ticket #7).

The planner prices a *stage* and then a *node*, but it held no description of the pipeline those
stages form. ``WorkloadSpec.stages`` is not that description: its ``kind`` is a **port** kind
(``serving|runtime|kernel|cluster|edge``), so nothing records that tokenisation precedes prefill, or
that a bottleneck upstream of the GPU is invisible in the dossier.

This module is the contract, and it is expressed as an **MLIR dialect** with **torch.export IR**
alignment:

* ``PortKind`` is the dialect's **type** set; ``expected_ms``, ``provenance`` and ``arbitration`` are
  **attributes**; a stage is an **operation** whose operands are its upstream results and whose single
  result is its output port. See :class:`PipelineStageIR`.
* ``PipelineStageIR`` mirrors torch.export's ``Node``: an op identity, typed operands and result, and
  a :class:`PipelineNodeMeta` with a **guaranteed schema**. :class:`PipelineValueMeta` carries the
  ``FakeTensor`` idea (``size``/``dtype``/``device``); :data:`SymInt` and :class:`RangeConstraint`
  carry dynamic dimensions.

It says nothing about *placement* (Spec 13, ``simulate/partition.py``), *costing* (Spec 13 roofline),
*measurement* (Spec 14), or *ETL execution* (``dataplane/``).

Vocabulary is borrowed, never re-declared
-----------------------------------------
* **what a node is** — :class:`paretoplanner.standards.StageIntent` v1 (``prefill, decode,
  preprocess, postprocess, etl``). So *ingest* is ``ETL``, and **``infer`` is not a stage**: it is a
  :class:`FederationSpec` attached to the ``pipeline.infer`` operation.
* **which limit dominates** — :class:`paretoplanner.standards.StageBound`.
* **where a number came from** — :class:`paretoplanner.evidence.EvidenceStatus`.

Only :class:`PortKind` is new, because nothing in the repository names what crosses an edge.

The IR never invents a latency
------------------------------
``expected_ms`` is ``None`` when nothing recorded it, and a numeric value requires a provenance
stronger than ``unverified``. A fabricated millisecond in a dossier is indistinguishable from a
measurement to the reviewer reading it. (``compile_workload``, which will synthesise a chain with
``expected_ms=None`` throughout, is a later subtask and is not part of this module yet.)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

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
    """What crosses an edge between two stages — the dialect's type set.

    Deliberately coarse: enough to catch a *contract* mismatch (a stage that expects token ids being
    handed raw bytes), not a dtype-and-shape description, which belongs to :class:`PipelineValueMeta`
    and the kernel layer (Spec 01).

    Attributes:
        BYTES: Raw bytes with no structure understood by the reader — an upload, a parquet row group.
        TENSOR: A dense numeric array. Device residency is *not* implied.
        TOKEN_IDS: Integer token indices in a vocabulary.
        KV_CACHE: Key/value blocks for attention. Named separately because its *movement* is a
            first-class cost (Spec 13's hand-off arithmetic).
        STRUCTURED: A decoded, schema-carrying result — JSON, tool-call arguments.
        ANY: The stage accepts whatever arrives. Declared explicitly rather than left implicit,
            because a stage that genuinely takes several kinds at once (decode reads the KV cache
            *and* the new token ids) cannot name a single one without mis-stating the others.
    """

    BYTES = "bytes"
    TENSOR = "tensor"
    TOKEN_IDS = "token_ids"
    KV_CACHE = "kv_cache"
    STRUCTURED = "structured"
    ANY = "any"


class PytreeCategory(StrEnum):
    """Category of a ``torch.export`` Pytree type in Spec 16 §3.3."""

    LEAF = "leaf"
    CONTAINER = "container"


class PytreePortRule(BaseModel):
    """Compatibility rule mapping one ``torch.export`` Pytree type to :class:`PortKind`.

    This is a **type compatibility table**, never a payload classifier: ``token_ids`` and
    ``kv_cache`` are never inferred from dtype, device, or shape — they must be explicitly
    declared and permitted by :attr:`allowed_refinements`.

    Attributes:
        pytree_type (str): ``torch.export`` leaf or container type name (e.g., ``"Tensor"``).
        category (PytreeCategory): Whether the type is a leaf or a container.
        default_port (PortKind): Default dialect type when no refinement is declared.
        allowed_refinements (frozenset[PortKind]): Explicit :class:`PortKind` refinements
            permitted when declared by the caller.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pytree_type: str = Field(min_length=1)
    category: PytreeCategory
    default_port: PortKind
    allowed_refinements: frozenset[PortKind] = Field(default_factory=frozenset)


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
    """Resolve a ``torch.export`` Pytree type to its compatible :class:`PortKind`.

    Args:
        pytree_type (str): Pytree leaf or container type name (key in :data:`PYTREE_PORT_TABLE`).
        declared (PortKind | None): Optional explicit refinement declared on the stage.

    Returns:
        PortKind: ``rule.default_port`` when ``declared is None``, or ``declared`` if compatible.

    Raises:
        ExportAlignmentError: With reason ``"port_kind_mismatch"`` if ``pytree_type`` is unknown
            or ``declared`` is not a permitted refinement for ``pytree_type``.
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
        """Return the latency aggregation implied by this arbitration policy.

        Returns:
            Aggregation: One of ``"max"``, ``"min"``, ``"primary"``, or ``"sum"``, matching
            :data:`_AGGREGATION_FOR_ARBITRATION`.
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
    """A value's metadata — the ``FakeTensor`` idea.

    torch.export describes a tensor's compile-time metadata as ``size: List[SymInt]``, ``dtype``,
    ``device``. The pipeline needs the same for a port, without a tensor library: ``size`` may hold
    :data:`SymInt` symbols, ``dtype`` and ``device`` are declared strings, and ``port_kind`` is the
    dialect type.

    Attributes:
        size: Shape, with symbolic entries for dynamic dimensions; ``None`` when not recorded.
        dtype: Declared element type (``"fp16"``, ``"int8"``); ``None`` when not recorded.
        device: Declared residency (``"metal"``, ``"sm8750"``); ``None`` when not recorded. Note this
            is *declared*, not resolved — placement is Spec 13's.
        port_kind: The dialect type this value carries.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    size: tuple[SymInt, ...] | None = None
    dtype: str | None = None
    device: str | None = None
    port_kind: PortKind

    def symbols(self) -> frozenset[str]:
        """Return all symbolic (``str``) dimension names in :attr:`size`.

        Returns:
            frozenset[str]: Symbolic dimension names (empty if :attr:`size` is ``None`` or static).
        """
        if self.size is None:
            return frozenset()
        return frozenset(entry for entry in self.size if isinstance(entry, str))


class PipelineOperand(BaseModel):
    """One typed upstream result consumed by an operation.

    An operand is an edge: it names the producing operation and carries the value's metadata. Making
    the edge explicit (rather than a bare id) is what lets a consumer check the payload contract
    without re-reading the producer.

    Attributes:
        producer_id: The ``id`` of the operation whose result this is.
        kind: The payload kind crossing the edge.
        val: The value's metadata, when known.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    producer_id: str = Field(min_length=1)
    kind: PortKind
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
        """Compute the operation latency in milliseconds from :attr:`members`.

        Applies :attr:`aggregation` (``"max"``, ``"min"``, ``"sum"``, or ``"primary"`` using
        ``members[0]``). Returns ``None`` if any member has ``expected_ms is None``.

        Returns:
            float | None: Aggregated latency in milliseconds, or ``None`` if incomplete.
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

        Uses :func:`paretoplanner.evidence.min_trust` so one unmeasured member cannot be masked
        by measured peers.

        Returns:
            EvidenceStatus: Weakest :class:`paretoplanner.evidence.EvidenceStatus` among
            :attr:`members`.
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
    """One MLIR operation in an inference pipeline's DAG — the analogue of torch.export's ``Node``.

    Frozen and typed so a compiled pipeline can be serialised, digested and compared without anyone
    being able to mutate it into disagreement with the numbers derived from it.

    Attributes:
        id: Unique operation identifier within the pipeline.
        op: ``"pipeline.stage"`` or ``"pipeline.infer"``. The operation has one result and **zero
            regions** — a federation is attribute data, not a nested graph.
        intent: The published stage vocabulary (:class:`StageIntent` v1). ``ETL`` covers *ingest*.
        bound: The limit the operation is up against (:class:`StageBound`).
        input_kind / output_kind: The declared payload contract on each side.
        expected_ms: Declared latency, or ``None`` when not recorded. Never ``0.0``.
        provenance: Where :attr:`expected_ms` came from. Required.
        arbitration: The federation policy. Required iff ``op == "pipeline.infer"``; forbidden
            otherwise.
        operands: Typed upstream results — the incoming edges.
        result: The single output port's metadata.
        meta: The guaranteed metadata schema (mirrors the attributes above).
        federation: Set when several domains serve this one operation.
        range_constraints: Bounds for every symbolic dimension in the operands/result.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    op: Literal["pipeline.stage", "pipeline.infer"] = "pipeline.stage"
    intent: StageIntent
    bound: StageBound
    input_kind: PortKind
    output_kind: PortKind
    expected_ms: float | None = Field(default=None, gt=0.0)
    provenance: EvidenceStatus
    arbitration: Arbitration | None = None
    operands: tuple[PipelineOperand, ...] = ()
    result: PipelineValueMeta
    meta: PipelineNodeMeta
    federation: FederationSpec | None = None
    range_constraints: Mapping[str, RangeConstraint] = Field(default_factory=dict)

    @field_validator("range_constraints", mode="after")
    @classmethod
    def _freeze_range_constraints(
        cls, value: Mapping[str, RangeConstraint]
    ) -> Mapping[str, RangeConstraint]:
        """Freeze ``range_constraints`` in a read-only ``MappingProxyType``.

        Args:
            value (Mapping[str, RangeConstraint]): Validated symbolic dimension bounds.

        Returns:
            Mapping[str, RangeConstraint]: Read-only mapping proxy preventing post-init mutation.
        """
        return MappingProxyType(dict(value))

    @field_serializer("range_constraints")
    def _serialize_range_constraints(
        self, value: Mapping[str, RangeConstraint]
    ) -> dict[str, RangeConstraint]:
        """Serialize ``MappingProxyType`` as a plain ``dict`` for lossless JSON round-trips."""
        return dict(value)

    @property
    def upstream_ids(self) -> tuple[str, ...]:
        """Return producing operation IDs in :attr:`operands` declaration order.

        Returns:
            tuple[str, ...]: Upstream operation identifiers forming incoming DAG edges.
        """
        return tuple(operand.producer_id for operand in self.operands)

    @property
    def effective_ms(self) -> float | None:
        """Return the latency in milliseconds contributed by this operation.

        Returns :attr:`FederationSpec.derived_ms` when federated, otherwise :attr:`expected_ms`.

        Returns:
            float | None: Latency in milliseconds, or ``None`` if not recorded.
        """
        if self.federation is not None and self.federation.derived_ms is not None:
            return self.federation.derived_ms
        return self.expected_ms

    @property
    def effective_provenance(self) -> EvidenceStatus:
        """Return the weakest provenance across the operation and its :attr:`federation`.

        Uses :func:`paretoplanner.evidence.min_trust`.

        Returns:
            EvidenceStatus: Weakest :class:`paretoplanner.evidence.EvidenceStatus`.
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
        """Every operand's payload must be what the operation declares it accepts.

        This is the port-contract check: ``input_kind`` is what the operation accepts, ``operand.kind``
        is what the edge carries. ``ANY`` accepts everything.
        """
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
    """Validate DAG edges and port contracts, and return operations in topological order.

    Performs deterministic Kahn's topological sort (breaking ties alphabetically by ``id``), then
    verifies each :class:`PipelineOperand` matches its producer's :attr:`PipelineStageIR.result`.

    Args:
        stages (Sequence[PipelineStageIR]): Pipeline operations (:class:`PipelineStageIR`) in any
            order.

    Returns:
        tuple[PipelineStageIR, ...]: Operations ordered so every producer precedes its consumers.

    Raises:
        TopologyError: Raised from :class:`paretoplanner.pipeline.errors.TopologyError` with
            reason ``"duplicate_stage_id"``, ``"dangling_edge"``, or ``"cycle_detected"``.
        PortContractError: Raised from :class:`paretoplanner.pipeline.errors.PortContractError`
            with reason ``"operand_mismatch"`` when an operand's ``kind`` disagrees with its
            producer's ``result.port_kind``.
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
        remaining (Mapping[str, Iterable[str]]): Unscheduled operation IDs mapped to their
            remaining unsatisfied upstream IDs.

    Returns:
        list[str]: Stage IDs along the cycle in traversal order without repeating the start node.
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
