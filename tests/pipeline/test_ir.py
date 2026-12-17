"""Every class and every named failure of the pipeline IR — Spec 16 §3.

One test per contract, not per line. The reasons are asserted by their **name** (via ``reason_of``),
never by matching message prose, so a rewording cannot make a test pass that should fail.
"""

from __future__ import annotations

import itertools

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    PYTREE_PORT_TABLE,
    Arbitration,
    ConversionTarget,
    ExportAlignmentError,
    FederationMember,
    FederationSpec,
    PipelineNodeMeta,
    PipelineOperand,
    PipelineStageIR,
    PipelineValueMeta,
    PortArity,
    PortConstraint,
    PortContractError,
    PortKind,
    PytreeCategory,
    PytreePortRule,
    RangeConstraint,
    TopologyError,
    port_kind_for_pytree,
    reason_of,
    topological_order,
)
from paretoplanner.standards import StageBound, StageIntent

# --- helpers -----------------------------------------------------------------------------------


def node_meta(prov=E.MODELLED, ms=None, ref=None, val=None, stack="builder:test"):
    return PipelineNodeMeta(
        stack_trace=stack, provenance=prov, expected_ms=ms, source_ref=ref, val=val
    )


def stage(
    sid,
    intent=StageIntent.PREFILL,
    ik=PortKind.TOKEN_IDS,
    ok=PortKind.TOKEN_IDS,
    ups=(),
    prov=E.MODELLED,
    ms=None,
    val=None,
    operand_kind=None,
    **kw,
):
    """A minimal valid pipeline.stage.

    ``operand_kind`` is what the upstream actually emits, which must match the producer's result —
    it defaults to ``ik`` only because most fixtures chain same-kind stages.
    """
    return PipelineStageIR(
        id=sid,
        intent=intent,
        bound=StageBound.COMPUTE,
        input_kind=ik,
        output_kind=ok,
        provenance=prov,
        expected_ms=ms,
        operands=tuple(PipelineOperand(producer_id=u, kind=operand_kind or ik) for u in ups),
        result=PipelineValueMeta(port_kind=ok, dtype="fp16", device="metal"),
        meta=node_meta(prov, ms, val=val),
        **kw,
    )


def member(domain, target, share, ms, prov):
    return FederationMember(
        domain_id=domain, target_key=target, share_pct=share, expected_ms=ms, provenance=prov
    )


def fails(fn, reason):
    """Assert fn() raises a pipeline failure whose named reason is ``reason``."""
    with pytest.raises((ValidationError, TopologyError, PortContractError)) as exc:
        fn()
    assert reason_of(exc.value) == reason, f"expected {reason}, got {reason_of(exc.value)}"


# --- PortKind ----------------------------------------------------------------------------------


def test_port_kind_members_are_the_dialect_type_set():
    assert [k.value for k in PortKind] == [
        "bytes",
        "tensor",
        "token_ids",
        "kv_cache",
        "structured",
        "any",
    ]


def test_port_kind_is_a_strenum_so_it_serialises_as_its_value():
    assert PortKind.KV_CACHE == "kv_cache"
    assert PipelineValueMeta(port_kind=PortKind.TOKEN_IDS).model_dump(mode="json")["port_kind"] == (
        "token_ids"
    )


# --- Pytree -> PortKind compatibility table (Spec 16 §3.3) -------------------------------------

# Spec 16 §3.3, transcribed: category, default dialect type, and the explicit refinements the
# table permits. `token_ids` / `kv_cache` are never a default for any type — only `Tensor` and the
# container types may refine to them, and only when the caller declares it.
_SPEC_PYTREE_ROWS: dict[str, tuple[PytreeCategory, PortKind, frozenset[PortKind]]] = {
    "Tensor": (
        PytreeCategory.LEAF,
        PortKind.TENSOR,
        frozenset({PortKind.TOKEN_IDS, PortKind.KV_CACHE}),
    ),
    **{
        name: (PytreeCategory.LEAF, PortKind.STRUCTURED, frozenset())
        for name in (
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
    },
    **{
        name: (
            PytreeCategory.CONTAINER,
            PortKind.STRUCTURED,
            frozenset({PortKind.TOKEN_IDS, PortKind.KV_CACHE}),
        )
        for name in ("Tuple", "List", "Dict", "NamedTuple", "Dataclass")
    },
}


def test_pytree_table_is_exactly_the_spec_3_3_mapping():
    assert set(PYTREE_PORT_TABLE) == set(_SPEC_PYTREE_ROWS)
    for name, (category, default_port, refinements) in _SPEC_PYTREE_ROWS.items():
        rule = PYTREE_PORT_TABLE[name]
        assert rule.pytree_type == name
        assert rule.category is category
        assert rule.default_port is default_port
        assert rule.allowed_refinements == refinements


def test_pytree_table_is_immutable():
    with pytest.raises(TypeError):
        PYTREE_PORT_TABLE["Tensor"] = PYTREE_PORT_TABLE["Tensor"]  # type: ignore[index]


def test_pytree_rule_is_frozen_and_refuses_unknown_fields():
    rule = PYTREE_PORT_TABLE["Tensor"]
    with pytest.raises(ValidationError):
        rule.default_port = PortKind.BYTES
    with pytest.raises(ValidationError):
        PytreePortRule(
            pytree_type="Tensor",
            category=PytreeCategory.LEAF,
            default_port=PortKind.TENSOR,
            surprise=True,
        )


@pytest.mark.parametrize("pytree_type", sorted(_SPEC_PYTREE_ROWS))
def test_port_kind_for_pytree_never_guesses_a_refinement(pytree_type):
    """With no declaration the resolver returns the default; it infers nothing from the type."""
    assert port_kind_for_pytree(pytree_type) is _SPEC_PYTREE_ROWS[pytree_type][1]


@pytest.mark.parametrize("declared", [PortKind.TOKEN_IDS, PortKind.KV_CACHE])
def test_port_kind_for_pytree_accepts_a_permitted_refinement(declared):
    # `Tensor` is a leaf whose element is itself; a container's leaf composition is the caller's
    # contract (§3.3), so the type-only resolver admits the declared refinement it permits.
    assert port_kind_for_pytree("Tensor", declared=declared) is declared
    assert port_kind_for_pytree("Tuple", declared=declared) is declared


def test_port_kind_for_pytree_accepts_the_default_and_the_wildcard():
    assert port_kind_for_pytree("Tensor", declared=PortKind.TENSOR) is PortKind.TENSOR
    assert port_kind_for_pytree("int", declared=PortKind.ANY) is PortKind.ANY


def test_port_kind_for_pytree_refuses_an_unknown_type():
    with pytest.raises(ExportAlignmentError) as exc:
        port_kind_for_pytree("FakeTensor")
    assert reason_of(exc.value) == "port_kind_mismatch"


@pytest.mark.parametrize("pytree_type", ["Scalar", "int", "float", "bool", "str", "Device"])
def test_port_kind_for_pytree_refuses_a_refinement_the_table_does_not_permit(pytree_type):
    with pytest.raises(ExportAlignmentError) as exc:
        port_kind_for_pytree(pytree_type, declared=PortKind.TOKEN_IDS)
    assert reason_of(exc.value) == "port_kind_mismatch"


# --- Arbitration / Aggregation -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("policy", "aggregation"),
    [
        (Arbitration.STATIC_SPLIT, "max"),
        (Arbitration.LATENCY, "min"),
        (Arbitration.FAILOVER, "primary"),
        (Arbitration.COLLABORATE, "sum"),
    ],
)
def test_each_arbitration_policy_implies_exactly_one_aggregation(policy, aggregation):
    assert policy.expected_aggregation == aggregation


# --- RangeConstraint / SymInt ------------------------------------------------------------------


def test_range_constraint_accepts_a_bounded_interval():
    rc = RangeConstraint(lower=1, upper=4096, provenance=E.MODELLED)
    assert (rc.lower, rc.upper) == (1, 4096)


def test_range_constraint_rejects_inverted_bounds():
    fails(
        lambda: RangeConstraint(lower=10, upper=2, provenance=E.MODELLED),
        "invalid_range_constraint",
    )


def test_range_constraint_rejects_an_unlabelled_bound():
    fails(
        lambda: RangeConstraint(lower=1, upper=2, provenance=E.UNVERIFIED),
        "unverified_range_constraint",
    )


def test_range_constraint_allows_unbounded_above():
    assert RangeConstraint(lower=1, upper=None, provenance=E.MODELLED).upper is None


# --- PipelineValueMeta -------------------------------------------------------------------------


def test_value_meta_reports_its_symbolic_dimensions():
    vm = PipelineValueMeta(size=(1, "s0", 128), port_kind=PortKind.TENSOR)
    assert vm.symbols() == frozenset({"s0"})


def test_value_meta_without_a_size_has_no_symbols():
    assert PipelineValueMeta(port_kind=PortKind.BYTES).symbols() == frozenset()


# --- PipelineOperand ---------------------------------------------------------------------------


def test_operand_names_its_producer_and_kind():
    op = PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS)
    assert (op.producer_id, op.kind, op.val) == ("preprocess", PortKind.TOKEN_IDS, None)


# --- FederationMember --------------------------------------------------------------------------


def test_member_rejects_an_unknown_target_key():
    fails(
        lambda: member("x", "nvidia/nonexistent", 50, 1.0, E.MODELLED), "unknown_federation_target"
    )


def test_member_rejects_a_number_with_unverified_provenance():
    fails(lambda: member("x", "nvidia/ada-l4", 50, 1.0, E.UNVERIFIED), "unlabelled_latency")


def test_member_allows_a_missing_latency():
    assert member("x", "nvidia/ada-l4", 50, None, E.MODELLED).expected_ms is None


def test_member_rejects_share_outside_the_unit_interval():
    with pytest.raises(ValidationError):
        member("x", "nvidia/ada-l4", 0.0, 1.0, E.MODELLED)


# --- FederationSpec ----------------------------------------------------------------------------


def test_federation_requires_at_least_two_members():
    fails(
        lambda: FederationSpec(
            members=(member("a", "nvidia/ada-l4", 100, 1.0, E.MODELLED),), aggregation="max"
        ),
        "federation_needs_members",
    )


def test_federation_rejects_a_reused_domain_id():
    fails(
        lambda: FederationSpec(
            members=(
                member("a", "nvidia/ada-l4", 50, 1.0, E.MODELLED),
                member("a", "amd/cdna4-mi355x", 50, 2.0, E.MODELLED),
            ),
            aggregation="max",
        ),
        "duplicate_domain_id",
    )


def test_federation_derived_ms_must_equal_the_aggregate():
    fails(
        lambda: FederationSpec(
            members=(
                member("a", "nvidia/ada-l4", 50, 1.0, E.MEASURED),
                member("b", "amd/cdna4-mi355x", 50, 3.0, E.MEASURED),
            ),
            aggregation="max",
            derived_ms=1.0,
        ),
        "federation_derived_mismatch",
    )


@pytest.mark.parametrize(
    ("aggregation", "expected"),
    [("max", 3.0), ("min", 1.0), ("sum", 4.0), ("primary", 1.0)],
)
def test_derived_ms_from_members_follows_the_named_aggregation(aggregation, expected):
    fed = FederationSpec(
        members=(
            member("a", "nvidia/ada-l4", 50, 1.0, E.MEASURED),
            member("b", "amd/cdna4-mi355x", 50, 3.0, E.MEASURED),
        ),
        aggregation=aggregation,
    )
    assert fed.derived_ms_from_members() == expected


def test_derived_ms_is_none_when_any_member_is_unrecorded():
    fed = FederationSpec(
        members=(
            member("a", "nvidia/ada-l4", 50, 1.0, E.MEASURED),
            member("b", "amd/cdna4-mi355x", 50, None, E.MODELLED),
        ),
        aggregation="max",
    )
    assert fed.derived_ms_from_members() is None


def test_federation_provenance_is_the_weakest_member():
    fed = FederationSpec(
        members=(
            member("a", "nvidia/ada-l4", 50, 1.0, E.MEASURED),
            member("b", "amd/cdna4-mi355x", 50, 3.0, E.VENDOR_CLAIM),
        ),
        aggregation="max",
    )
    assert fed.trust() is E.VENDOR_CLAIM


# --- ConversionTarget --------------------------------------------------------------------------


def test_conversion_target_accepts_a_labelled_description():
    ct = ConversionTarget(
        dialect="metal",
        legal_ops=frozenset({"pipeline.stage"}),
        legal_types=frozenset({PortKind.TOKEN_IDS}),
        required_attrs=frozenset({"provenance"}),
        provenance=E.MEASURED,
    )
    assert ct.dialect == "metal"


def test_conversion_target_rejects_an_unlabelled_description():
    fails(
        lambda: ConversionTarget(
            dialect="metal",
            legal_ops=frozenset(),
            legal_types=frozenset(),
            required_attrs=frozenset(),
            provenance=E.UNVERIFIED,
        ),
        "unlabelled_target",
    )


# --- PipelineStageIR ---------------------------------------------------------------------------


def test_a_minimal_stage_is_valid_and_has_no_upstream():
    s = stage("prefill")
    assert s.upstream_ids == ()
    assert s.op == "pipeline.stage"
    assert s.arbitration is None


def test_result_kind_must_match_the_declared_output_kind():
    fails(
        lambda: PipelineStageIR(
            id="x",
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.TOKEN_IDS,
            output_kind=PortKind.KV_CACHE,
            provenance=E.MODELLED,
            result=PipelineValueMeta(port_kind=PortKind.BYTES),
            meta=node_meta(),
        ),
        "port_kind_mismatch",
    )


def test_an_operand_kind_must_satisfy_the_input_kind():
    """The stage declares what it accepts; an operand carrying something else is a port mismatch."""
    fails(
        lambda: PipelineStageIR(
            id="x",
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.TOKEN_IDS,
            output_kind=PortKind.KV_CACHE,
            provenance=E.MODELLED,
            operands=(PipelineOperand(producer_id="p", kind=PortKind.BYTES),),
            result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
            meta=node_meta(),
        ),
        "port_kind_mismatch",
    )


def test_the_any_wildcard_accepts_any_operand_kind():
    s = PipelineStageIR(
        id="decode",
        intent=StageIntent.DECODE,
        bound=StageBound.MEMORY_BANDWIDTH,
        input_kind=PortKind.ANY,
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(
            PipelineOperand(producer_id="kv", kind=PortKind.KV_CACHE),
            PipelineOperand(producer_id="tok", kind=PortKind.TOKEN_IDS),
        ),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=node_meta(),
    )
    assert s.upstream_ids == ("kv", "tok")
    assert s.effective_accepted_input_kinds == frozenset({PortKind.ANY})


# --- PortConstraint / accepted_input_kinds / input_ports (AnyTypeOf + per-port signature) ------


def test_port_constraint_rejects_wildcard_and_empty_sets():
    fails(
        lambda: PortConstraint(name="x", allowed_kinds=frozenset({PortKind.ANY})),
        "port_kind_mismatch",
    )
    with pytest.raises(ValidationError):
        PortConstraint(name="x", allowed_kinds=frozenset())


def test_accepted_input_kinds_narrows_any_without_disabling_checks():
    s = PipelineStageIR(
        id="decode",
        intent=StageIntent.DECODE,
        bound=StageBound.MEMORY_BANDWIDTH,
        input_kind=PortKind.ANY,
        accepted_input_kinds=frozenset({PortKind.KV_CACHE, PortKind.TOKEN_IDS}),
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(
            PipelineOperand(producer_id="kv", kind=PortKind.KV_CACHE),
            PipelineOperand(producer_id="tok", kind=PortKind.TOKEN_IDS),
        ),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=node_meta(),
    )
    assert s.effective_accepted_input_kinds == frozenset({PortKind.KV_CACHE, PortKind.TOKEN_IDS})

    # Unrelated payloads (like BYTES) are still refused even though input_kind is ANY.
    fails(
        lambda: PipelineStageIR(
            id="decode",
            intent=StageIntent.DECODE,
            bound=StageBound.MEMORY_BANDWIDTH,
            input_kind=PortKind.ANY,
            accepted_input_kinds=frozenset({PortKind.KV_CACHE, PortKind.TOKEN_IDS}),
            output_kind=PortKind.TOKEN_IDS,
            provenance=E.MODELLED,
            operands=(
                PipelineOperand(producer_id="kv", kind=PortKind.KV_CACHE),
                PipelineOperand(producer_id="raw", kind=PortKind.BYTES),
            ),
            result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
            meta=node_meta(),
        ),
        "port_kind_mismatch",
    )


def test_accepted_input_kinds_rejects_empty_wildcard_or_contradictory_input_kind():
    fails(
        lambda: stage("x", ik=PortKind.ANY, accepted_input_kinds=frozenset()),
        "port_kind_mismatch",
    )
    fails(
        lambda: stage("x", ik=PortKind.ANY, accepted_input_kinds=frozenset({PortKind.ANY})),
        "port_kind_mismatch",
    )
    fails(
        lambda: stage("x", ik=PortKind.BYTES, accepted_input_kinds=frozenset({PortKind.TOKEN_IDS})),
        "port_kind_mismatch",
    )


def test_input_ports_binds_decode_positionally_and_by_name():
    slots = (
        PortConstraint(name="kv", allowed_kinds=frozenset({PortKind.KV_CACHE})),
        PortConstraint(name="tokens", allowed_kinds=frozenset({PortKind.TOKEN_IDS})),
    )
    positional = PipelineStageIR(
        id="decode",
        intent=StageIntent.DECODE,
        bound=StageBound.MEMORY_BANDWIDTH,
        input_kind=PortKind.ANY,
        input_ports=slots,
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(
            PipelineOperand(producer_id="prefill", kind=PortKind.KV_CACHE),
            PipelineOperand(producer_id="prep", kind=PortKind.TOKEN_IDS),
        ),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=node_meta(),
    )
    assert positional.effective_accepted_input_kinds == frozenset(
        {PortKind.KV_CACHE, PortKind.TOKEN_IDS}
    )

    # Named operands may arrive in any order as long as each port_name matches its constraint.
    named = PipelineStageIR(
        id="decode",
        intent=StageIntent.DECODE,
        bound=StageBound.MEMORY_BANDWIDTH,
        input_kind=PortKind.ANY,
        input_ports=slots,
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(
            PipelineOperand(producer_id="prep", kind=PortKind.TOKEN_IDS, port_name="tokens"),
            PipelineOperand(producer_id="prefill", kind=PortKind.KV_CACHE, port_name="kv"),
        ),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=node_meta(),
    )
    assert named.upstream_ids == ("prep", "prefill")

    # Swapping positional operands fails with port_kind_mismatch.
    fails(
        lambda: PipelineStageIR(
            id="decode",
            intent=StageIntent.DECODE,
            bound=StageBound.MEMORY_BANDWIDTH,
            input_kind=PortKind.ANY,
            input_ports=slots,
            output_kind=PortKind.TOKEN_IDS,
            provenance=E.MODELLED,
            operands=(
                PipelineOperand(producer_id="prep", kind=PortKind.TOKEN_IDS),
                PipelineOperand(producer_id="prefill", kind=PortKind.KV_CACHE),
            ),
            result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
            meta=node_meta(),
        ),
        "port_kind_mismatch",
    )

    # Missing required slot fails, and extra positional operand fails.
    fails(
        lambda: PipelineStageIR(
            id="decode",
            intent=StageIntent.DECODE,
            bound=StageBound.MEMORY_BANDWIDTH,
            input_kind=PortKind.ANY,
            input_ports=slots,
            output_kind=PortKind.TOKEN_IDS,
            provenance=E.MODELLED,
            operands=(PipelineOperand(producer_id="prefill", kind=PortKind.KV_CACHE),),
            result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
            meta=node_meta(),
        ),
        "port_kind_mismatch",
    )
    fails(
        lambda: PipelineStageIR(
            id="decode",
            intent=StageIntent.DECODE,
            bound=StageBound.MEMORY_BANDWIDTH,
            input_kind=PortKind.ANY,
            input_ports=slots,
            output_kind=PortKind.TOKEN_IDS,
            provenance=E.MODELLED,
            operands=(
                PipelineOperand(producer_id="prefill", kind=PortKind.KV_CACHE),
                PipelineOperand(producer_id="prep", kind=PortKind.TOKEN_IDS),
                PipelineOperand(producer_id="extra", kind=PortKind.TOKEN_IDS),
            ),
            result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
            meta=node_meta(),
        ),
        "port_kind_mismatch",
    )


def test_input_ports_optional_variadic_and_error_cases():
    # Trailing optional / variadic works positionally; multiple variable-arity slots require port_name.
    variadic_slots = (
        PortConstraint(name="primary", allowed_kinds=frozenset({PortKind.KV_CACHE})),
        PortConstraint(
            name="aux",
            allowed_kinds=frozenset({PortKind.TOKEN_IDS, PortKind.TENSOR}),
            arity=PortArity.VARIADIC,
        ),
    )
    s = PipelineStageIR(
        id="decode",
        intent=StageIntent.DECODE,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.ANY,
        input_ports=variadic_slots,
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(
            PipelineOperand(producer_id="kv", kind=PortKind.KV_CACHE),
            PipelineOperand(producer_id="tok", kind=PortKind.TOKEN_IDS),
            PipelineOperand(producer_id="vis", kind=PortKind.TENSOR),
        ),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=node_meta(),
    )
    assert len(s.operands) == 3

    # Optional slot rejects >1 operand.
    opt_slots = (
        PortConstraint(
            name="opt",
            allowed_kinds=frozenset({PortKind.TOKEN_IDS}),
            arity=PortArity.OPTIONAL,
        ),
    )
    fails(
        lambda: PipelineStageIR(
            id="x",
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.TOKEN_IDS,
            input_ports=opt_slots,
            output_kind=PortKind.KV_CACHE,
            provenance=E.MODELLED,
            operands=(
                PipelineOperand(producer_id="a", kind=PortKind.TOKEN_IDS),
                PipelineOperand(producer_id="b", kind=PortKind.TOKEN_IDS),
            ),
            result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
            meta=node_meta(),
        ),
        "port_kind_mismatch",
    )

    # Ambiguous positional multi-optional requires port_name.
    ambig_slots = (
        PortConstraint(
            name="a", allowed_kinds=frozenset({PortKind.TOKEN_IDS}), arity=PortArity.OPTIONAL
        ),
        PortConstraint(
            name="b", allowed_kinds=frozenset({PortKind.KV_CACHE}), arity=PortArity.OPTIONAL
        ),
    )
    fails(
        lambda: PipelineStageIR(
            id="x",
            intent=StageIntent.DECODE,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.ANY,
            input_ports=ambig_slots,
            output_kind=PortKind.TOKEN_IDS,
            provenance=E.MODELLED,
            operands=(PipelineOperand(producer_id="p", kind=PortKind.TOKEN_IDS),),
            result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
            meta=node_meta(),
        ),
        "port_kind_mismatch",
    )
    # Named binding resolves the ambiguity cleanly.
    resolved = PipelineStageIR(
        id="x",
        intent=StageIntent.DECODE,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.ANY,
        input_ports=ambig_slots,
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(PipelineOperand(producer_id="p", kind=PortKind.KV_CACHE, port_name="b"),),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=node_meta(),
    )
    assert resolved.operands[0].port_name == "b"

    # Mixed named + positional, unknown port_name, duplicate slot name, and contradictory sets all fail.
    single_two = (
        PortConstraint(name="kv", allowed_kinds=frozenset({PortKind.KV_CACHE})),
        PortConstraint(name="tokens", allowed_kinds=frozenset({PortKind.TOKEN_IDS})),
    )
    fails(
        lambda: PipelineStageIR(
            id="x",
            intent=StageIntent.DECODE,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.ANY,
            input_ports=single_two,
            output_kind=PortKind.TOKEN_IDS,
            provenance=E.MODELLED,
            operands=(
                PipelineOperand(producer_id="a", kind=PortKind.KV_CACHE, port_name="kv"),
                PipelineOperand(producer_id="b", kind=PortKind.TOKEN_IDS),
            ),
            result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
            meta=node_meta(),
        ),
        "port_kind_mismatch",
    )
    fails(
        lambda: PipelineStageIR(
            id="x",
            intent=StageIntent.DECODE,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.ANY,
            input_ports=single_two,
            output_kind=PortKind.TOKEN_IDS,
            provenance=E.MODELLED,
            operands=(
                PipelineOperand(producer_id="a", kind=PortKind.KV_CACHE, port_name="nope"),
            ),
            result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
            meta=node_meta(),
        ),
        "port_kind_mismatch",
    )
    fails(
        lambda: PipelineStageIR(
            id="x",
            intent=StageIntent.DECODE,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.ANY,
            input_ports=(
                PortConstraint(name="dup", allowed_kinds=frozenset({PortKind.KV_CACHE})),
                PortConstraint(name="dup", allowed_kinds=frozenset({PortKind.TOKEN_IDS})),
            ),
            output_kind=PortKind.TOKEN_IDS,
            provenance=E.MODELLED,
            result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
            meta=node_meta(),
        ),
        "port_kind_mismatch",
    )


def test_a_numeric_latency_with_unverified_provenance_is_refused():
    fails(lambda: stage("x", ms=1.5, prov=E.UNVERIFIED), "unlabelled_latency")


def test_meta_must_mirror_the_provenance_attribute():
    fails(
        lambda: PipelineStageIR(
            id="x",
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.TOKEN_IDS,
            output_kind=PortKind.KV_CACHE,
            provenance=E.MEASURED,
            result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
            meta=node_meta(E.MODELLED),
        ),
        "meta_attribute_mismatch",
    )


def test_meta_must_mirror_the_expected_ms_attribute():
    fails(
        lambda: PipelineStageIR(
            id="x",
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.TOKEN_IDS,
            output_kind=PortKind.KV_CACHE,
            provenance=E.MODELLED,
            expected_ms=2.0,
            result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
            meta=node_meta(E.MODELLED, 3.0),
        ),
        "meta_attribute_mismatch",
    )


def test_a_symbolic_dimension_without_a_range_constraint_is_refused():
    fails(
        lambda: stage("x", val=PipelineValueMeta(size=(1, "s0"), port_kind=PortKind.TENSOR)),
        "unknown_symint",
    )


def test_a_bounded_symbolic_dimension_is_accepted():
    s = PipelineStageIR(
        id="x",
        intent=StageIntent.PREFILL,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.TENSOR,
        output_kind=PortKind.TENSOR,
        provenance=E.MODELLED,
        result=PipelineValueMeta(size=(1, "s0"), port_kind=PortKind.TENSOR),
        meta=node_meta(),
        range_constraints={"s0": RangeConstraint(lower=1, upper=512, provenance=E.MODELLED)},
    )
    assert s.range_constraints["s0"].upper == 512


def test_a_stage_may_not_depend_on_itself():
    fails(lambda: stage("x", ups=("x",)), "cycle_detected")


# --- the federation operation ------------------------------------------------------------------


def federation(**kw):
    return FederationSpec(
        members=(
            member("m4-metal", "apple/m4-pro", 60, 0.794, E.MEASURED),
            member("qc-s24", "qualcomm/snapdragon-8gen3-adreno-750", 40, 1.5, E.VENDOR_CLAIM),
        ),
        aggregation="max",
        derived_ms=1.5,
        **kw,
    )


def infer_stage(
    prov=E.VENDOR_CLAIM,
    ms=1.5,
    arbitration=Arbitration.STATIC_SPLIT,
    fed=None,
    intent=StageIntent.PREFILL,
    **kw,
):
    fed = fed if fed is not None else federation()
    return PipelineStageIR(
        id="infer",
        op="pipeline.infer",
        intent=intent,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=PortKind.KV_CACHE,
        provenance=prov,
        expected_ms=ms,
        arbitration=arbitration,
        operands=(PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS),),
        result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
        meta=node_meta(prov, ms),
        federation=fed,
        **kw,
    )


def test_a_federation_operation_is_valid_and_effective():
    s = infer_stage()
    assert s.effective_ms == 1.5
    assert s.effective_provenance is E.VENDOR_CLAIM  # weakest member


def test_infer_requires_a_federation():
    fails(
        lambda: PipelineStageIR(
            id="infer",
            op="pipeline.infer",
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.TOKEN_IDS,
            output_kind=PortKind.KV_CACHE,
            provenance=E.MODELLED,
            arbitration=Arbitration.STATIC_SPLIT,
            result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
            meta=node_meta(),
        ),
        "illegal_federation_region",
    )


def test_infer_requires_an_arbitration_policy():
    fails(lambda: infer_stage(arbitration=None), "illegal_federation_region")


def test_a_plain_stage_may_not_carry_a_federation():
    fails(
        lambda: PipelineStageIR(
            id="x",
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.TOKEN_IDS,
            output_kind=PortKind.KV_CACHE,
            provenance=E.MODELLED,
            arbitration=Arbitration.LATENCY,
            result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
            meta=node_meta(),
        ),
        "illegal_federation_region",
    )


def test_only_prefill_and_decode_may_federate():
    fails(lambda: infer_stage(intent=StageIntent.POSTPROCESS), "federation_intent_not_infer")


def test_aggregation_must_follow_the_arbitration_policy():
    fails(lambda: infer_stage(arbitration=Arbitration.LATENCY), "federation_aggregation_mismatch")


def test_expected_ms_must_equal_the_federation_derived_ms():
    fails(lambda: infer_stage(ms=9.9), "federation_derived_mismatch")


def test_static_split_shares_must_total_one_hundred():
    fed = FederationSpec(
        members=(
            member("a", "nvidia/ada-l4", 50, 1.0, E.MEASURED),
            member("b", "amd/cdna4-mi355x", 30, 2.0, E.MEASURED),
        ),
        aggregation="max",
        derived_ms=2.0,
    )
    # Both members are MEASURED, so the operation's provenance must be too; otherwise the
    # provenance rule fires before the share rule and the test would assert the wrong reason.
    fails(lambda: infer_stage(fed=fed, ms=2.0, prov=E.MEASURED), "federation_share_total")


# --- topological_order -------------------------------------------------------------------------


def test_a_chain_orders_dependencies_first():
    chain = [
        stage("etl", StageIntent.ETL, PortKind.BYTES, PortKind.TENSOR),
        stage("preprocess", StageIntent.PREPROCESS, PortKind.TENSOR, PortKind.TOKEN_IDS, ("etl",)),
        stage(
            "prefill", StageIntent.PREFILL, PortKind.TOKEN_IDS, PortKind.KV_CACHE, ("preprocess",)
        ),
    ]
    assert [s.id for s in topological_order(chain)] == ["etl", "preprocess", "prefill"]


def test_duplicate_ids_are_rejected():
    fails(lambda: topological_order([stage("a"), stage("a")]), "duplicate_stage_id")


def test_a_dangling_edge_names_the_missing_producer():
    fails(lambda: topological_order([stage("a", ups=("ghost",))]), "dangling_edge")


def test_a_cycle_is_reported_with_its_path():
    with pytest.raises(TopologyError) as exc:
        topological_order([stage("a", ups=("b",)), stage("b", ups=("a",))])
    assert reason_of(exc.value) == "cycle_detected"
    assert "a -> b -> a" in str(exc.value)


def test_an_edge_whose_payload_is_not_accepted_is_refused():
    fails(
        lambda: topological_order(
            [
                stage("a", ik=PortKind.BYTES, ok=PortKind.BYTES),
                stage(
                    "b",
                    ik=PortKind.TOKEN_IDS,
                    ok=PortKind.TOKEN_IDS,
                    ups=("a",),
                    operand_kind=PortKind.BYTES,
                ),
            ]
        ),
        "port_kind_mismatch",
    )


def test_an_any_input_suppresses_the_payload_check():
    assert [
        s.id
        for s in topological_order(
            [
                stage("a", ik=PortKind.BYTES, ok=PortKind.BYTES),
                stage(
                    "b",
                    ik=PortKind.ANY,
                    ok=PortKind.TOKEN_IDS,
                    ups=("a",),
                    operand_kind=PortKind.BYTES,
                ),
            ]
        )
    ] == ["a", "b"]


def test_the_order_is_deterministic_over_every_permutation():
    diamond = [stage("a"), stage("b", ups=("a",)), stage("c", ups=("b",)), stage("d", ups=("a",))]
    orders = {
        tuple(s.id for s in topological_order(list(p))) for p in itertools.permutations(diamond)
    }
    assert orders == {("a", "b", "d", "c")}


# --- frozen + round-trip -----------------------------------------------------------------------


def test_models_are_frozen():
    s = stage("x")
    with pytest.raises(ValidationError):
        s.id = "y"


def test_unknown_fields_are_refused():
    with pytest.raises(ValidationError):
        PipelineValueMeta(port_kind=PortKind.BYTES, surprise=1)


def test_a_federated_operation_survives_a_json_round_trip():
    s = infer_stage()
    assert PipelineStageIR.model_validate_json(s.model_dump_json()) == s


@pytest.mark.unit
def test_operand_mismatch_is_raised_when_edge_claim_disagrees_with_producer():
    """Unit check: topological_order raises operand_mismatch when edge kind != producer port_kind."""
    prefill = stage("prefill", StageIntent.PREFILL, PortKind.TOKEN_IDS, PortKind.KV_CACHE)
    decode = PipelineStageIR(
        id="decode",
        intent=StageIntent.DECODE,
        bound=StageBound.MEMORY_BANDWIDTH,
        input_kind=PortKind.ANY,
        accepted_input_kinds=frozenset({PortKind.KV_CACHE, PortKind.TOKEN_IDS}),
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(PipelineOperand(producer_id="prefill", kind=PortKind.TOKEN_IDS),),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=node_meta(),
    )
    with pytest.raises(PortContractError) as exc:
        topological_order([prefill, decode])
    assert reason_of(exc.value) == "operand_mismatch"


@pytest.mark.unit
def test_missing_provenance_unlabelled_number_and_missing_meta_field_reasons():
    """Unit check: omitted provenance or guaranteed meta keys emit named reasons, not 'missing'."""
    # missing_provenance: unmeasured stage or ConversionTarget lacking provenance
    fails(
        lambda: PipelineStageIR.model_validate(
            {
                "id": "prep",
                "intent": StageIntent.PREPROCESS,
                "bound": StageBound.HOST_THROUGHPUT,
                "input_kind": PortKind.BYTES,
                "output_kind": PortKind.TOKEN_IDS,
                "result": {"port_kind": PortKind.TOKEN_IDS},
                "meta": {"stack_trace": "unit:prep", "provenance": E.MODELLED},
            }
        ),
        "missing_provenance",
    )
    fails(
        lambda: ConversionTarget.model_validate(
            {
                "dialect": "rocm",
                "legal_ops": frozenset({"pipeline.stage"}),
                "legal_types": frozenset({PortKind.TOKEN_IDS}),
                "required_attrs": frozenset({"provenance"}),
            }
        ),
        "missing_provenance",
    )

    # unlabelled_number: numeric expected_ms / RangeConstraint / FederationMember without provenance
    fails(
        lambda: PipelineStageIR.model_validate(
            {
                "id": "prefill",
                "intent": StageIntent.PREFILL,
                "bound": StageBound.COMPUTE,
                "input_kind": PortKind.TOKEN_IDS,
                "output_kind": PortKind.KV_CACHE,
                "expected_ms": 2.5,
                "result": {"port_kind": PortKind.KV_CACHE},
                "meta": {"stack_trace": "unit:prefill", "provenance": E.MODELLED, "expected_ms": 2.5},
            }
        ),
        "unlabelled_number",
    )
    fails(lambda: RangeConstraint.model_validate({"lower": 1, "upper": 2048}), "unlabelled_number")
    fails(
        lambda: FederationMember.model_validate(
            {"domain_id": "amd", "target_key": "amd/cdna4-mi355x", "share_pct": 50.0}
        ),
        "unlabelled_number",
    )

    # missing_meta_field: PipelineNodeMeta missing stack_trace or provenance, or stage missing meta
    fails(lambda: PipelineNodeMeta.model_validate({"provenance": E.MODELLED}), "missing_meta_field")
    fails(lambda: PipelineNodeMeta.model_validate({"stack_trace": "unit:x"}), "missing_meta_field")
    fails(
        lambda: PipelineStageIR.model_validate(
            {
                "id": "prep",
                "intent": StageIntent.PREPROCESS,
                "bound": StageBound.HOST_THROUGHPUT,
                "input_kind": PortKind.BYTES,
                "output_kind": PortKind.TOKEN_IDS,
                "provenance": E.MODELLED,
                "result": {"port_kind": PortKind.TOKEN_IDS},
            }
        ),
        "missing_meta_field",
    )


def test_multi_input_port_constraints_survive_json_round_trip_and_topological_order():
    prep = stage("preprocess", StageIntent.PREPROCESS, PortKind.BYTES, PortKind.TOKEN_IDS)
    prefill = stage(
        "prefill", StageIntent.PREFILL, PortKind.TOKEN_IDS, PortKind.KV_CACHE, ups=("preprocess",)
    )
    decode = PipelineStageIR(
        id="decode",
        intent=StageIntent.DECODE,
        bound=StageBound.MEMORY_BANDWIDTH,
        input_kind=PortKind.ANY,
        accepted_input_kinds=frozenset({PortKind.KV_CACHE, PortKind.TOKEN_IDS}),
        input_ports=(
            PortConstraint(name="kv", allowed_kinds=frozenset({PortKind.KV_CACHE})),
            PortConstraint(name="tokens", allowed_kinds=frozenset({PortKind.TOKEN_IDS})),
        ),
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(
            PipelineOperand(producer_id="prefill", kind=PortKind.KV_CACHE, port_name="kv"),
            PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS, port_name="tokens"),
        ),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=node_meta(),
    )
    ordered = topological_order([decode, prefill, prep])
    assert [op.id for op in ordered] == ["preprocess", "prefill", "decode"]
    assert PipelineStageIR.model_validate_json(decode.model_dump_json()) == decode
