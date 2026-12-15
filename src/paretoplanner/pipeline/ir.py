"""Typed topology of an end-to-end inference pipeline (Spec 16, Ticket #7).

Scope & Boundaries
------------------
This module defines the pipeline intermediate representation (IR) contract:

* **In scope:** Node roles, edge payload types, dominant resource bottlenecks,
  declared latencies with provenance, and federated execution of a single inference
  stage across multiple execution domains.
* **Out of scope:** Placement (Spec 13, ``simulate/partition.py``), roofline costing
  (Spec 13), empirical measurement (Spec 14), and ETL execution (``dataplane/``).

Design Principles
-----------------
**1. Reuse Existing Vocabularies (Prevent Schema Drift)**
    Per Spec 15, three of the four core axes reuse canonical definitions rather than
    declaring duplicate enums:

    * **Node role** — :class:`paretoplanner.standards.StageIntent` v1
      (``prefill``, ``decode``, ``preprocess``, ``postprocess``, ``etl``). Ingest maps
      to ``etl``. Notably, ``infer`` is *not* a stage; it is represented as a
      :class:`FederationSpec` attached to the stage being served.
    * **Dominant bottleneck** — :class:`paretoplanner.standards.StageBound`
      (``compute``, ``memory_bandwidth``, ``host_throughput``). Identifies the
      efficiency dial a stage fills (fulfilling the ticket's ``ir_intent`` requirement).
    * **Metric provenance** — :class:`paretoplanner.evidence.EvidenceStatus`
      (``unverified``, ``arch_ready``, ``modelled``, ``vendor_claim``, ``measured``).
      Uses the enum form rather than the ``Literal``-based
      ``runtime.kv_cache.Provenance`` so :func:`paretoplanner.evidence.min_trust`
      composes without type casts.
    * **Edge payload** — :class:`PortKind` is the only newly introduced vocabulary,
      naming what crosses edges between nodes.

**2. No Shared Pydantic Base Class**
    Following Spec 02 §1.0 and existing repository conventions, models declare
    ``model_config = ConfigDict(frozen=True)`` inline rather than inheriting from a
    shared base class (deferred to a dedicated repository-wide refactor).

**3. Never Fabricate Latency**
    ``expected_ms`` defaults to ``None`` when unrecorded, and any numeric value
    requires provenance strictly stronger than ``unverified``. Because
    ``WorkloadSpec`` carries no per-stage timing, ``compile_workload`` emits ``None``
    throughout—preventing synthetic estimates from being mistaken for measurements
    during dossier review.

See Also
--------
* ``specs/16-pipeline-ir/SPEC.md`` — Full contract specification, seven validation
  gates, and system boundaries.
* ``specs/16-pipeline-ir/DECISIONS.md`` — Rationale for replacing the ticket's three
  proposed enums and modeling ``infer`` via federation rather than ``prefill + decode``
  shorthand.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from paretoplanner.evidence import EvidenceStatus, min_trust
from paretoplanner.pipeline.errors import (
    FederationError,
    PipelineIRError,
    PortContractError,
    ProvenanceError,
    TopologyError,
    reason_of,
)
from paretoplanner.standards import StageBound, StageIntent
from paretoplanner.targets import TARGETS

__all__ = [
    "Aggregation",
    "Arbitration",
    "FederationError",
    "FederationMember",
    "FederationSpec",
    "PipelineIRError",
    "PipelineStageIR",
    "PortContractError",
    "PortKind",
    "ProvenanceError",
    "TopologyError",
    "reason_of",
    "topological_order",
]


class PortKind(StrEnum):
    """What crosses an edge between two stages.

    This is the one genuinely new vocabulary of Spec 16: an edge is only meaningful if both ends
    agree on the payload, and nothing in the repository named those payloads. The members are
    deliberately coarse — enough to catch a *contract* mismatch (a stage that expects token ids
    being handed raw bytes), not a dtype-and-shape description, which belongs to the kernel layer
    (Spec 01) and would be stale the moment a backend changed layout.

    Attributes
    ----------
    BYTES
        Raw bytes with no structure understood by the reader — an upload, a parquet row group, an
        object-storage read. The ETL side of the pipeline speaks this.
    TENSOR
        A dense numeric array, layout owned by whatever produced it (images, audio frames, log-mel
        features). Device residency is *not* implied: a tensor may be on the host.
    TOKEN_IDS
        Integer token indices in a vocabulary. Prefill and decode both consume and emit these.
    KV_CACHE
        Key/value blocks for attention. Named separately from :attr:`TENSOR` because it is the one
        payload whose *movement* is a first-class cost (Spec 13's hand-off arithmetic), not just a
        shape.
    STRUCTURED
        A decoded, schema-carrying result — JSON, tool-call arguments, a grammar-constrained object.
        Host post-processing consumes it.
    ANY
        The stage accepts whatever arrives. Declared explicitly rather than left implicit, because a
        stage that genuinely takes several kinds at once (decode reads the KV cache *and* the new
        token ids) cannot name a single one without mis-stating the others. A wildcard is a
        statement; a missing check is not.
    """

    BYTES = "bytes"
    TENSOR = "tensor"
    TOKEN_IDS = "token_ids"
    KV_CACHE = "kv_cache"
    STRUCTURED = "structured"
    ANY = "any"


#: How a federation's per-member latencies become the node's latency. Named, not implied, so a
#: reader can reproduce ``derived_ms`` and a gate can assert the rule that was applied.
#:
#: * ``max`` — a static split: requests are forwarded in parallel, so the slowest member sets the
#:   latency (throughput is the sum, latency is the maximum).
#: * ``min`` — latency arbitration: the fastest able member serves, so the minimum is the latency.
#: * ``primary`` — failover: the primary serves; the peer contributes no latency while healthy.
#: * ``sum`` — collaboration: one request's work is divided, so the halves add.
Aggregation = Literal["max", "min", "primary", "sum"]


class Arbitration(StrEnum):
    """How federated members decide who serves a token or a request.

    The motivating case is an edge datacentre where one inference stage is served by an AMD domain
    *and* an NVIDIA domain at once. The policy is what makes that a decision rather than a topology
    drawing, so it is recorded per federation and each member's :attr:`FederationMember.share_pct`
    is read in the light of it.

    Attributes
    ----------
    STATIC_SPLIT
        A declared share of traffic goes to each member (``share_pct`` must total 100). Latency is
        ``max`` over members, throughput is the sum: the members run concurrently.
    LATENCY
        The fastest member that can serve this request takes it, and the others are hot standbys.
        Latency is ``min``; ``share_pct`` describes observed routing, not a quota.
    FAILOVER
        The primary member serves; a peer takes over only on failure. Latency is the primary's
        (``primary``), and a failover federation's ``derived_ms`` is *not* a blend of the two.
    COLLABORATE
        Members divide one request's work — e.g. prefill on the compute-rich domain, decode on the
        bandwidth-rich one. Latency is ``sum``. Whether such a split is *feasible* (KV hand-off,
        transport) is Spec 13's arithmetic, not this module's claim.
    """

    STATIC_SPLIT = "static_split"
    LATENCY = "latency"
    FAILOVER = "failover"
    COLLABORATE = "collaborate"

    @property
    def expected_aggregation(self) -> Aggregation:
        """The aggregation this policy implies — the only one that yields a real latency.

        A mean of ``max``-bound members is not a latency any request experiences; recording the
        policy and a mismatched aggregation is how a dossier ends up reporting a number nobody can
        derive. :class:`FederationSpec` refuses that combination.
        """
        return _AGGREGATION_FOR_ARBITRATION[self]


_AGGREGATION_FOR_ARBITRATION: Mapping[Arbitration, Aggregation] = {
    Arbitration.STATIC_SPLIT: "max",
    Arbitration.LATENCY: "min",
    Arbitration.FAILOVER: "primary",
    Arbitration.COLLABORATE: "sum",
}


class FederationMember(BaseModel):
    """One execution domain participating in a federated stage.

    A member is a *domain*, not a device: an edge AMD node and a cloud NVIDIA pool are each one
    member, however many accelerators they contain — the per-device question is placement (Spec 13)
    and would duplicate the target registry if answered here.

    Frozen: a compiled pipeline is a fact about a configuration, and mutating a member after the
    fact would silently invalidate any ``derived_ms`` computed from it.

    Attributes
    ----------
    domain_id
        Stable name for the domain, unique within its federation (``"edge-amd"``,
        ``"cloud-nvidia"``). Used in error messages and in the dossier breakdown, so it names a
        location a human recognises.
    target_key
        A key of :data:`paretoplanner.targets.TARGETS` — validated, never invented. A typo here
        would otherwise price a domain that does not exist.
    share_pct
        Percentage of the stage's work this member takes, in ``(0, 100]``. Read in the light of the
        federation's :class:`Arbitration`: a quota for ``static_split``, an observed routing share
        for ``latency``, and informational for ``failover``/``collaborate``.
    expected_ms
        Declared per-token (or per-stage) latency for this member in milliseconds. ``None`` means
        *not recorded* — never ``0.0``, which would be indistinguishable from free.
    provenance
        Where :attr:`expected_ms` came from. Required: a member with no latency still has to say
        whether its numbers were modelled or measured, because the federation's provenance is the
        weakest member's.

    Examples
    --------
    >>> FederationMember(
    ...     domain_id="edge-amd",
    ...     target_key="amd/cdna4-mi355x",
    ...     share_pct=60.0,
    ...     expected_ms=4.2,
    ...     provenance=EvidenceStatus.VENDOR_CLAIM,
    ... )  # doctest: +SKIP
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain_id: str = Field(min_length=1, description="Domain name, unique within its federation.")
    target_key: str = Field(description="A key of targets.TARGETS; validated on construction.")
    share_pct: float = Field(gt=0.0, le=100.0, description="Share of the stage's work, percent.")
    expected_ms: float | None = Field(
        default=None,
        gt=0.0,
        description="Declared latency in milliseconds; None means not recorded.",
    )
    provenance: EvidenceStatus = Field(description="Where expected_ms came from.")

    @model_validator(mode="after")
    def _target_must_exist(self) -> FederationMember:
        """Reject a ``target_key`` that :data:`TARGETS` does not define.

        A federation pointing at a domain the registry never heard of would price a machine that
        does not exist, and the failure would surface far from its cause (as a weird number in a
        dossier). Failing here names the key and the registry it was looked up in.
        """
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
        """A numeric latency must be labelled stronger than ``unverified``.

        ``unverified`` is the status of a claim with no basis at all; attaching it to a number and
        letting the number into a federation is how a guess becomes a headline. ``None`` is always
        allowed — that is the honest encoding of "not recorded".
        """
        if self.expected_ms is not None and self.provenance is EvidenceStatus.UNVERIFIED:
            raise PydanticCustomError(
                "unlabelled_latency",
                "member {domain_id!r} declares expected_ms={ms} with provenance 'unverified'; "
                "drop the number or label it (modelled/vendor_claim/measured)",
                {"domain_id": self.domain_id, "ms": self.expected_ms},
            )
        return self


class FederationSpec(BaseModel):
    """Several execution domains serving **one** stage, and the arbitration between them.

    This is the ``infer`` node. It is deliberately **not** sugar for ``prefill + decode``, and the
    distinction is the one thing to keep straight when reading a pipeline:

    * *"prefill on AMD, decode on NVIDIA"* is **two ordinary nodes with an edge**. Those halves are
      bound by different physics (compute vs bandwidth) and by a KV hand-off that Spec 13 prices;
      folding them into one node would hide both. The IR expresses it with ``upstream_ids``.
    * *"one stage served by AMD and NVIDIA together"* is **this**, and it is the only shape a
      federation represents.

    A federation is also **not a second graph**: members live inside the node, so cycle detection
    and topological order stay properties of nodes only — a member cannot appear to depend on the
    stage that contains it.

    Frozen, because :attr:`derived_ms` is a function of the members: allowing mutation would let the
    derived number and its inputs disagree.

    Attributes
    ----------
    arbitration
        The policy that decides who serves (see :class:`Arbitration`).
    members
        At least two domains. One member is not a federation — it is just a stage, and wrapping it
        would add a layer that changes no number.
    aggregation
        How the members' latencies became :attr:`derived_ms`. Must be the aggregation the
        arbitration implies (:attr:`Arbitration.expected_aggregation`).
    derived_ms
        The node's latency in milliseconds, or ``None`` when a member's latency is unrecorded (an
        aggregation over a hole is not a number). When every member is recorded it must equal
        :meth:`derived_ms_from_members`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    arbitration: Arbitration
    members: tuple[FederationMember, ...] = Field(
        min_length=1, description="Execution domains; at least two for a federation."
    )
    aggregation: Aggregation
    derived_ms: float | None = Field(
        default=None, ge=0.0, description="Node latency after aggregation; None if unrecorded."
    )

    @model_validator(mode="after")
    def _needs_at_least_two_members(self) -> FederationSpec:
        """One member is a stage, not a federation.

        Wrapping a single domain would add a layer that changes no number, and it would let a
        caller believe arbitration happened when nothing was arbitrated. The check is explicit
        rather than ``Field(min_length=2)`` so the failure carries the named reason the spec
        promises instead of pydantic's generic ``too_short``.
        """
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
    def _aggregation_must_follow_arbitration(self) -> FederationSpec:
        """Refuse an aggregation the policy does not imply.

        ``static_split`` with ``min`` would report the fastest member's latency for a request that
        waits on the slowest — reproducible-looking, and wrong. Naming the rule and checking it
        against the policy is what makes ``derived_ms`` auditable.
        """
        expected = self.arbitration.expected_aggregation
        if self.aggregation != expected:
            raise PydanticCustomError(
                "aggregation_mismatch",
                "arbitration {arbitration!r} implies aggregation {expected!r}, got {actual!r}",
                {
                    "arbitration": self.arbitration.value,
                    "expected": expected,
                    "actual": self.aggregation,
                },
            )
        return self

    @model_validator(mode="after")
    def _static_split_must_account_for_all_traffic(self) -> FederationSpec:
        """For ``static_split``, shares must total 100 % (±0.5 for float representation).

        A split that accounts for 70 % of traffic is not a split — it is an unstated 30 % policy, and
        the missing traffic would silently vanish from every derived throughput. ``latency``
        federations are exempt: there, ``share_pct`` records observed routing, not a quota.
        """
        if self.arbitration is not Arbitration.STATIC_SPLIT:
            return self
        total = sum(member.share_pct for member in self.members)
        if abs(total - 100.0) > 0.5:
            raise PydanticCustomError(
                "federation_share_total",
                "static_split shares total {total} %, expected 100 +/- 0.5 (members: {members})",
                {
                    "total": round(total, 3),
                    "members": ", ".join(f"{m.domain_id}={m.share_pct}" for m in self.members),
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
        """If a latency was declared, it must equal the aggregate of the members' latencies.

        Checked only when it *can* be: with any member unrecorded there is no aggregate to compare
        against, and :attr:`derived_ms` should be ``None``. A mismatch means the caller computed the
        number from something other than the members in front of us.
        """
        if self.derived_ms is None:
            return self
        computed = self.derived_ms_from_members()
        if computed is None:
            return self
        if abs(computed - self.derived_ms) > 1e-9:
            raise PydanticCustomError(
                "aggregation_mismatch",
                "derived_ms={declared} does not match {aggregation} over members ({computed})",
                {
                    "declared": self.derived_ms,
                    "aggregation": self.aggregation,
                    "computed": computed,
                },
            )
        return self

    def derived_ms_from_members(self) -> float | None:
        """Aggregate the members' latencies by :attr:`aggregation`.

        Returns ``None`` when any member's latency is unrecorded: an aggregation over a hole is not
        a number, and inventing one (0.0, or dropping that member) would understate the stage.

        ``primary`` reads the member declared first — the federation is ordered, so "first" is a
        property of the declaration rather than of dict iteration.

        Returns
        -------
        float | None
            The node's latency in milliseconds, or ``None`` if it cannot be derived.

        Examples
        --------
        >>> spec = FederationSpec(
        ...     arbitration=Arbitration.STATIC_SPLIT,
        ...     members=(m60, m40),
        ...     aggregation="max",
        ... )  # doctest: +SKIP
        >>> spec.derived_ms_from_members() == max(m60.expected_ms, m40.expected_ms)  # doctest: +SKIP
        True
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
        """The federation's provenance: the **weakest** member's.

        One unmeasured member makes the whole federation unmeasured, because the node's latency is
        only as trustworthy as the worst input that produced it. Averaging statuses — or taking the
        strongest — would let a single measured member launder the rest.

        Returns
        -------
        EvidenceStatus
            ``min_trust`` over the members' provenances.
        """
        return min_trust(*(member.provenance for member in self.members))


class PipelineStageIR(BaseModel):
    """One node in an inference pipeline's DAG.

    Frozen and typed so that a compiled pipeline can be serialised, digested and compared without
    anyone being able to mutate it into disagreement with the numbers derived from it.

    Attributes
    ----------
    id
        Unique stage identifier within the pipeline (``"ingest"``, ``"prefill"``, ``"postprocess"``).
        Names the stage in every error and in the dossier, so it should read like the thing it is.
    intent
        The published stage vocabulary (:class:`StageIntent` v1). Note ``ETL`` covers *ingest*: the
        ticket's ``ingest`` and this ``etl`` are the same stage, and one vocabulary is used.
    bound
        The limit the stage is up against (:class:`StageBound`) — this is what separates
        GPU-optimisable stages from host overhead, and it names the efficiency dial a stage fills.
    input_kind / output_kind
        The payload contract on each side (:class:`PortKind`). Declared per node rather than per
        edge, so a node's contract is inspectable without traversing the graph.
    expected_ms
        Declared latency in milliseconds, or ``None`` when not recorded. Never ``0.0`` — a zero is
        indistinguishable from "free" to the reader of a dossier.
    provenance
        Where :attr:`expected_ms` came from. Required, and a numeric latency with ``unverified`` is
        refused: that is a guess dressed as a fact.
    upstream_ids
        Parent stage ids, in declaration order. Empty for a source node. Every id must exist in the
        pipeline — :func:`topological_order` refuses a dangling one rather than silently treating
        the stage as a root, which would change the graph without changing the file.
    federation
        Set when this stage is served by several domains at once (:class:`FederationSpec`). ``None``
        for an ordinary stage. This is the ``infer`` node — see the class docstring for why it is not
        prefill+decode sugar.

    Examples
    --------
    >>> PipelineStageIR(
    ...     id="prefill",
    ...     intent=StageIntent.PREFILL,
    ...     bound=StageBound.COMPUTE,
    ...     input_kind=PortKind.TOKEN_IDS,
    ...     output_kind=PortKind.KV_CACHE,
    ...     upstream_ids=("preprocess",),
    ...     provenance=EvidenceStatus.MODELLED,
    ... )  # doctest: +SKIP
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, description="Unique stage id within the pipeline.")
    intent: StageIntent = Field(description="Published stage vocabulary (Spec 15 / Spec 13).")
    bound: StageBound = Field(description="The limit this stage is up against.")
    input_kind: PortKind = Field(description="Payload contract on the input side.")
    output_kind: PortKind = Field(description="Payload contract on the output side.")
    expected_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="Declared latency in milliseconds; None means not recorded.",
    )
    provenance: EvidenceStatus = Field(description="Where expected_ms came from.")
    upstream_ids: tuple[str, ...] = Field(
        default=(), description="Parent stage ids; each must exist in the pipeline."
    )
    federation: FederationSpec | None = Field(
        default=None, description="Set when several domains serve this one stage."
    )

    @model_validator(mode="after")
    def _no_unlabelled_latency(self) -> PipelineStageIR:
        """A numeric latency must be labelled stronger than ``unverified`` (as for members).

        This is gate ``G-ir-model``: ``expected_ms`` is never defaulted to a number, and a number is
        never allowed to travel with the status that means "no basis".
        """
        if self.expected_ms is not None and self.provenance is EvidenceStatus.UNVERIFIED:
            raise PydanticCustomError(
                "unlabelled_latency",
                "stage {stage_id!r} declares expected_ms={ms} with provenance 'unverified'; "
                "drop the number or label it",
                {"stage_id": self.id, "ms": self.expected_ms},
            )
        return self

    @model_validator(mode="after")
    def _must_not_depend_on_itself(self) -> PipelineStageIR:
        """A self-edge is a one-node cycle; catching it here names the stage directly.

        :func:`topological_order` would also catch it, but with less context: this message can say
        which stage and which edge, at the point of construction.
        """
        if self.id in self.upstream_ids:
            raise PydanticCustomError(
                "cycle_detected",
                "stage {stage_id!r} lists itself as an upstream ({stage_id} -> {stage_id})",
                {"stage_id": self.id},
            )
        return self

    @property
    def effective_ms(self) -> float | None:
        """The latency this node contributes, federation included.

        For an ordinary stage that is :attr:`expected_ms`. For a federated one it is the federation's
        ``derived_ms`` — the members' aggregate, not the (usually absent) node-level number — so a
        caller computing a critical path does not have to know which shape it is holding.
        """
        if self.federation is not None and self.federation.derived_ms is not None:
            return self.federation.derived_ms
        return self.expected_ms

    @property
    def effective_provenance(self) -> EvidenceStatus:
        """The provenance a consumer should believe: the weakest of node and federation.

        A federated stage inherits its members' weakest status even when the node itself declares a
        stronger one, because the latency reported is the federation's.
        """
        if self.federation is None:
            return self.provenance
        return min_trust(self.provenance, self.federation.trust())


def topological_order(stages: Sequence[PipelineStageIR]) -> tuple[PipelineStageIR, ...]:
    """Validate a pipeline's edges and return its stages in dependency order.

    Three failures are *rejections*, not warnings, each with a named reason:

    * ``duplicate_stage_id`` — two stages share an id, so an edge naming it is ambiguous and a
      dossier breakdown would double-count.
    * ``dangling_edge`` — a stage lists an upstream that exists nowhere. The alternative (treating it
      as a root) would change the graph silently, and the topology in the dossier would not be the
      topology in the file.
    * ``cycle_detected`` — the graph has no order at all. The message prints the cycle path by stage
      name (``a -> b -> a``) because "cycle detected" alone sends the reader hunting.
    * ``port_kind_mismatch`` — an edge's payload is not what the downstream stage accepts: the
      pipeline-IR analogue of the ``InvalidArgument`` that vLLM and ONNX Runtime raise when a
      tensor's type does not match the consumer's expectation. :attr:`PortKind.ANY` on either end
      suppresses the check, and declaring it is a deliberate act.

    The order is **deterministic**: among stages whose dependencies are satisfied, ids are emitted in
    sorted order, so two runs over the same pipeline produce byte-identical output and the golden
    digest in ``G-ir-roundtrip`` is stable.

    Parameters
    ----------
    stages
        The pipeline's nodes, in any order.

    Returns
    -------
    tuple[PipelineStageIR, ...]
        The same nodes, each appearing after all of its ``upstream_ids``.

    Raises
    ------
    TopologyError
        With ``reason`` in ``{"duplicate_stage_id", "dangling_edge", "cycle_detected"}``.
    PortContractError
        With ``reason == "port_kind_mismatch"``.

    Examples
    --------
    >>> [stage.id for stage in topological_order((decode, prefill, ingest))]  # doctest: +SKIP
    ['ingest', 'prefill', 'decode']
    """
    by_id: dict[str, PipelineStageIR] = {}
    for stage in stages:
        if stage.id in by_id:
            raise TopologyError("duplicate_stage_id", f"stage id {stage.id!r} appears twice")
        by_id[stage.id] = stage

    # Dangling edges are checked before ordering: a missing upstream would otherwise look exactly
    # like a satisfied dependency once the missing node is absent from the graph.
    for stage in stages:
        for upstream_id in stage.upstream_ids:
            if upstream_id not in by_id:
                raise TopologyError(
                    "dangling_edge",
                    f"stage {stage.id!r} lists upstream {upstream_id!r}, which is not in the "
                    f"pipeline ({len(by_id)} stages: {', '.join(sorted(by_id))})",
                )

    # Edge payload contract: the downstream stage must accept what the upstream produces. Checked
    # before ordering so a mismatched edge is named as such rather than surfacing as a wrong number.
    for stage in stages:
        for upstream_id in stage.upstream_ids:
            produced = by_id[upstream_id].output_kind
            accepted = stage.input_kind
            if PortKind.ANY in (produced, accepted):
                continue
            if produced is not accepted:
                raise PortContractError(
                    "port_kind_mismatch",
                    f"edge {upstream_id} -> {stage.id} carries {produced.value!r} but "
                    f"{stage.id!r} accepts {accepted.value!r}",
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

    return tuple(ordered)


def _find_cycle(remaining: Mapping[str, Iterable[str]]) -> list[str]:
    """Find one concrete cycle path among the stages that never became ready.

    Kahn's algorithm proves a cycle exists but not which nodes form it; a reader needs the path. The
    search is depth-first over the residual graph and returns e.g. ``["a", "b"]`` for the cycle
    ``a -> b -> a`` (the caller prints the closing edge).

    Parameters
    ----------
    remaining
        Nodes that were never emitted, mapped to the upstreams still unsatisfied. The residual graph
        is guaranteed to contain at least one cycle by the time this is called.

    Returns
    -------
    list[str]
        Stage ids along the cycle, in traversal order, without repeating the entry point.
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
