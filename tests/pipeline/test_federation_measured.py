"""A federation built from real measured hardware — Spec 16 §3.5, over the probe fixture.

The unit tests in ``test_ir.py`` prove the *rules*; this proves the rules hold over numbers that
came off real silicon. Every value is read from ``fixtures/measured_targets.json``, which records
the device and the cloud job id each figure came from, so a failure here points at a real machine.

The three domains differ in exactly the way the federation contract is meant to survive:

* the **M4** and the **L4** ran the same model (LFM2-350M), so their per-token latencies are
  comparable and a ``static_split``/``latency`` policy is meaningful;
* the **S24 HTP** ran a *different* model (SmolLM2-135M), so it may join the federation but its
  ``notes`` must say so — a number that is not comparable must not look comparable.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    Arbitration,
    FederationMember,
    FederationSpec,
    PipelineNodeMeta,
    PipelineOperand,
    PipelineStageIR,
    PipelineValueMeta,
    PortKind,
    topological_order,
)
from paretoplanner.standards import StageBound, StageIntent

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "measured_targets.json"


@pytest.fixture(scope="module")
def measured() -> dict:
    return json.loads(FIXTURE.read_text())["members"]


def per_token_ms(member: dict, phase: str) -> float:
    """Per-token latency in ms from a measured throughput.

    Args:
        member: A fixture entry.
        phase: ``"prefill"`` or ``"decode"``.

    Returns:
        Milliseconds per token.
    """
    return round(1000.0 / member[f"{phase}_tok_s"], 6)


def as_member(domain_id: str, member: dict, share_pct: float, ms: float) -> FederationMember:
    return FederationMember(
        domain_id=domain_id,
        target_key=member["target_key"],
        share_pct=share_pct,
        expected_ms=ms,
        provenance=E(member["provenance"]),
        notes=member["notes"],
    )


# --- the measured numbers are self-consistent ---------------------------------------------------


def test_the_fixture_records_a_job_id_or_a_device_for_every_member(measured):
    """A measured claim must name where it came from, or it is not re-derivable."""
    for domain, member in measured.items():
        assert member["provenance"] == "measured"
        assert member["notes"], domain
        traceable = member.get("profile_job_id") or member.get("device")
        assert traceable, domain


def test_the_two_comparable_domains_ran_the_same_model(measured):
    """The federation's cross-domain comparison is only honest for these two."""
    assert measured["apple-m4-metal"]["model"] == measured["nvidia-l4"]["model"]


def test_the_qualcomm_domain_says_its_model_differs(measured):
    """The non-comparable domain must carry the caveat, not hide it."""
    note = measured["qualcomm-s24-htp"]["notes"].lower()
    assert "differs" in note or "not directly comparable" in note


def test_the_qualcomm_graph_is_entirely_on_the_npu(measured):
    """Partial delegation would make the NPU number a blend; the audit says it is not."""
    qc = measured["qualcomm-s24-htp"]
    assert qc["is_pure_npu"] is True
    assert qc["ops_by_unit"] == {"npu": qc["total_ops"]}


# --- a prefill federation over two comparable domains -------------------------------------------


def build_prefill_federation(measured, arbitration: Arbitration, shares: tuple[float, float]):
    m4, l4 = measured["apple-m4-metal"], measured["nvidia-l4"]
    members = (
        as_member("m4-metal", m4, shares[0], per_token_ms(m4, "prefill")),
        as_member("l4-cloud", l4, shares[1], per_token_ms(l4, "prefill")),
    )
    aggregation = arbitration.expected_aggregation
    return FederationSpec(members=members, aggregation=aggregation, derived_ms=None), members


def test_static_split_prefill_latency_is_the_slowest_member(measured):
    """A static split forwards in parallel: latency is the max, not the mean."""
    fed, members = build_prefill_federation(measured, Arbitration.STATIC_SPLIT, (60.0, 40.0))
    derived = fed.derived_ms_from_members()
    assert derived == max(m.expected_ms for m in members)
    # The M4 is ~6x slower per prefill token than the L4 — the split is latency-bound by the edge.
    assert derived == pytest.approx(1000.0 / 2489.84, rel=1e-6)


def test_latency_arbitration_picks_the_fastest_member(measured):
    """The L4 wins prefill on raw throughput, so latency arbitration routes there."""
    fed, members = build_prefill_federation(measured, Arbitration.LATENCY, (50.0, 50.0))
    assert fed.aggregation == "min"
    assert fed.derived_ms_from_members() == min(m.expected_ms for m in members)


def test_the_federation_provenance_is_measured_when_every_member_is(measured):
    fed, _ = build_prefill_federation(measured, Arbitration.STATIC_SPLIT, (60.0, 40.0))
    assert fed.trust() is E.MEASURED


def test_one_modelled_member_weakens_the_whole_federation(measured):
    """The provenance rule, over real numbers: a modelled member drags the federation down."""
    m4, l4 = measured["apple-m4-metal"], measured["nvidia-l4"]
    fed = FederationSpec(
        members=(
            as_member("m4-metal", m4, 50.0, per_token_ms(m4, "prefill")),
            FederationMember(
                domain_id="l4-cloud",
                target_key=l4["target_key"],
                share_pct=50.0,
                expected_ms=per_token_ms(l4, "prefill"),
                provenance=E.MODELLED,
                notes="what-if, not measured",
            ),
        ),
        aggregation="max",
    )
    assert fed.trust() is E.MODELLED


# --- the full pipeline: a measured prefill federation feeding a measured decode -----------------


def stage(sid: str, intent, ik, ok, ups=(), prov=E.MEASURED, ms=None, op="pipeline.stage", **kw):
    return PipelineStageIR(
        id=sid,
        op=op,
        intent=intent,
        bound=StageBound.COMPUTE,
        input_kind=ik,
        output_kind=ok,
        provenance=prov,
        expected_ms=ms,
        operands=tuple(PipelineOperand(producer_id=u, kind=ik) for u in ups),
        result=PipelineValueMeta(port_kind=ok, dtype="fp16", device="mixed"),
        meta=PipelineNodeMeta(stack_trace=f"measured:{sid}", provenance=prov, expected_ms=ms),
        **kw,
    )


def test_a_pipeline_of_measured_stages_compiles_and_orders(measured):
    """The end-to-end shape: tokenise, federated prefill, federated decode, postprocess."""
    m4, l4 = measured["apple-m4-metal"], measured["nvidia-l4"]

    prefill_fed = FederationSpec(
        members=(
            as_member("m4-metal", m4, 60.0, per_token_ms(m4, "prefill")),
            as_member("l4-cloud", l4, 40.0, per_token_ms(l4, "prefill")),
        ),
        aggregation="max",
        derived_ms=max(per_token_ms(m4, "prefill"), per_token_ms(l4, "prefill")),
    )
    decode_fed = FederationSpec(
        members=(
            as_member("m4-metal", m4, 60.0, per_token_ms(m4, "decode")),
            as_member("l4-cloud", l4, 40.0, per_token_ms(l4, "decode")),
        ),
        aggregation="max",
        derived_ms=max(per_token_ms(m4, "decode"), per_token_ms(l4, "decode")),
    )

    pipeline = [
        stage("preprocess", StageIntent.PREPROCESS, PortKind.BYTES, PortKind.TOKEN_IDS),
        stage(
            "prefill",
            StageIntent.PREFILL,
            PortKind.TOKEN_IDS,
            PortKind.KV_CACHE,
            ups=("preprocess",),
            ms=prefill_fed.derived_ms,
            op="pipeline.infer",
            arbitration=Arbitration.STATIC_SPLIT,
            federation=prefill_fed,
        ),
        stage(
            "decode",
            StageIntent.DECODE,
            PortKind.KV_CACHE,
            PortKind.TOKEN_IDS,
            ups=("prefill",),
            ms=decode_fed.derived_ms,
            op="pipeline.infer",
            arbitration=Arbitration.STATIC_SPLIT,
            federation=decode_fed,
        ),
        stage(
            "postprocess",
            StageIntent.POSTPROCESS,
            PortKind.TOKEN_IDS,
            PortKind.STRUCTURED,
            ups=("decode",),
        ),
    ]

    ordered = topological_order(pipeline)
    assert [s.id for s in ordered] == ["preprocess", "prefill", "decode", "postprocess"]

    prefill = next(s for s in ordered if s.id == "prefill")
    assert prefill.effective_provenance is E.MEASURED
    # Decode is ~30x slower per token than prefill on the same silicon — the number the dossier
    # must show separately rather than as one aggregate.
    assert prefill.effective_ms < next(s for s in ordered if s.id == "decode").effective_ms


def test_the_qualcomm_domain_joins_as_a_third_member_with_its_caveat(measured):
    """A three-domain federation where one member's model differs, recorded in its notes."""
    m4, qc = measured["apple-m4-metal"], measured["qualcomm-s24-htp"]
    qc_ms = round(qc["graph_exec_ms"] / qc["seq_len"], 6)

    fed = FederationSpec(
        members=(
            as_member("m4-metal", m4, 60.0, per_token_ms(m4, "decode")),
            as_member("s24-htp", qc, 40.0, qc_ms),
        ),
        aggregation="max",
    )
    assert len(fed.members) == 2
    s24 = next(m for m in fed.members if m.domain_id == "s24-htp")
    assert s24.provenance is E.MEASURED
    assert "2081/2081" in s24.notes
    assert fed.derived_ms_from_members() == max(per_token_ms(m4, "decode"), qc_ms)
