"""S4.1 tests: provenance-partitioned dossier, modelled opt-in, Amdahl coherence.

The real case pinned here is the ohlala source-document contradiction that
Gemini-4-neon review finding #2 flagged: an 11.2% scan share (cap 1.126x)
reported alongside a 1.28x end-to-end speedup. Both cannot be true, and before
this change the planner happily accepted both and put them in one dossier.
"""

from __future__ import annotations

import pytest

from paretoplanner.evidence import (
    CloudOpexCost,
    Cost,
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    Metrics,
    Quality,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.planner import (
    FrontierPoint,
    amdahl_ceiling,
    build_plan_dossier,
    compute_frontier,
    recommend,
)


def _record(rid, quality, cost_per_1m, ttft_p95, config=None, provenance="measured"):
    return EvidenceRecord(
        id=rid,
        spec_ref="specs/test",
        layer="L2",
        provenance=provenance,
        source=f"{provenance}:test",
        device=DeviceInfo(vendor="nvidia", name="L4"),
        software=SoftwareInfo(),
        workload=WorkloadFingerprint(profile="single", model="m"),
        config={**(config or {}), **({"bound": "memory"} if provenance != "measured" else {})},
        metrics=Metrics(ttft_p95_ms=ttft_p95),
        quality=Quality(eval_suite="suite", score=quality) if quality is not None else None,
        cost=Cost(
            model="cloud_opex",
            cloud_opex=CloudOpexCost(
                usd_per_hour=1.0, usd_per_1m_tokens=cost_per_1m, price_table_version="t"
            ),
        ),
        verdict=Verdict(gate="pass"),
    )


def test_frontier_points_carry_provenance_and_bound():
    modelled = _record("sim", 0.8, 0.3, 150.0, provenance="modelled", config={"bound": "memory"})
    frontier, _ = compute_frontier([modelled])
    point = frontier[0]
    assert point.provenance == "modelled"
    assert point.bound == "memory"


def test_frontier_point_provenance_defaults_to_unverified():
    """Fail closed: a point built without provenance is never a measurement."""
    point = FrontierPoint("x", {}, 0.8, 0.5, 100.0)
    assert point.provenance == EvidenceStatus.UNVERIFIED.value


def test_unverified_records_are_not_admissible_to_the_modelled_frontier():
    """unverified/arch_ready are not weaker measurements, they are not
    measurements; allow_modelled=True must not be able to recommend them."""
    unverified = _record("u", 0.9, 0.4, 100.0, provenance="unverified")
    modelled = _record("m", 0.8, 0.4, 100.0, provenance="modelled")
    dossier = build_plan_dossier([unverified, modelled], workload_name="w")
    ids = {p.record_id for p in dossier.modelled_frontier}
    assert "m" in ids
    assert "u" not in ids
    assert any("unverified/arch_ready" in warning for warning in dossier.warnings)


def test_modelled_pick_diffs_against_the_modelled_frontier():
    """A modelled pick used to diff against None because the baseline search
    only looked at measured_frontier."""
    a = _record("a", 0.9, 0.2, 100.0, provenance="modelled", config={"max_num_seqs": 8})
    b = _record("b", 0.9, 0.5, 50.0, provenance="modelled", config={"max_num_seqs": 64})
    dossier = build_plan_dossier([a, b], workload_name="w", allow_modelled=True)
    assert dossier.recommendation is not None
    assert dossier.recommendation.record_id == "a"
    assert dossier.config_diff["changed"] == {"max_num_seqs": {"from": 64, "to": 8}}


def test_measured_and_modelled_frontiers_are_computed_separately():
    measured = _record("meas", 0.8, 0.5, 100.0, provenance="measured")
    modelled = _record("sim", 0.95, 0.1, 40.0, provenance="modelled")
    records = [measured, modelled]

    dossier = build_plan_dossier(records, workload_name="w")
    assert [p.record_id for p in dossier.measured_frontier] == ["meas"]
    assert [p.record_id for p in dossier.modelled_frontier] == ["sim"]
    assert dossier.provenance_counts["measured"] == 1
    assert dossier.provenance_counts["modelled"] == 1
    # Every status is emitted, zero included, so "absent" and "zero" are distinct.
    assert dossier.provenance_counts["vendor_claim"] == 0
    assert dossier.provenance_counts["unverified"] == 0
    # The modelled point dominates the measured one on every axis. That must not
    # matter: they live in separate partitions and are never pooled.
    assert dossier.recommendation.record_id == "meas"
    assert dossier.warnings == []


def test_recommend_refuses_modelled_pool_unless_opt_in():
    modelled_points, _ = compute_frontier(
        [_record("sim1", 0.8, 0.3, 150.0, provenance="modelled")]
    )
    assert recommend(modelled_points) is None
    assert recommend(modelled_points, allow_modelled=True) is not None

    modelled_record = _record("sim1", 0.8, 0.3, 150.0, provenance="modelled")
    dossier = build_plan_dossier([modelled_record], workload_name="w")
    assert dossier.recommendation is None
    assert "allow_modelled" in dossier.recommendation_reason
    assert any("no measured evidence" in w for w in dossier.warnings)

    opt_in = build_plan_dossier([modelled_record], workload_name="w", allow_modelled=True)
    assert opt_in.recommendation is not None
    assert any("modelled frontier" in w for w in opt_in.warnings)


def test_recommend_prefers_measured_on_a_tie():
    # Identical axes; only provenance differs. The measured point wins the tie.
    points, _ = compute_frontier(
        [
            _record("meas", 0.8, 0.5, 100.0, provenance="measured"),
            _record("sim", 0.8, 0.5, 100.0, provenance="modelled"),
        ]
    )
    chosen = recommend(points, allow_modelled=True)
    assert chosen.record_id == "meas"


def test_unscored_records_are_named_not_scored():
    unscored = _record("noscore", None, 0.4, 120.0)
    scored = _record("scored", 0.9, 0.4, 120.0)
    dossier = build_plan_dossier([unscored, scored], workload_name="w")
    assert dossier.unscored == ["noscore"]
    assert all(p.record_id != "noscore" for p in dossier.measured_frontier)
    assert "quality" in dossier.excluded["noscore"]


def test_amdahl_rejects_the_real_ohlala_source_contradiction():
    """11.2% scan share caps e2e at 1.126x; the doc also claims 1.28x. Both cannot ship."""
    times = {"scan": 85.0, "moe_and_attention": 675.0}
    with pytest.raises(ValueError, match="exceeds the infinite-speedup cap"):
        amdahl_ceiling(times, "scan", 3.013 / 2.94, measured_e2e_speedup=1.28)

    # A coherent measured e2e passes and is recorded with its verdict.
    ok = amdahl_ceiling(times, "scan", 3.013 / 2.94, measured_e2e_speedup=1.12)
    assert ok["within_ceiling"] is True
    assert ok["measured_e2e_speedup"] == pytest.approx(1.12)


def test_amdahl_rejects_a_stated_cap_that_contradicts_the_share():
    """The other half of the doc contradiction: an 11.2% share implies 1.126x,
    and the document states a 1.06x cap. Rule 1 is a tautology by construction,
    so the stated cap is what makes the check falsifiable."""
    times = {"scan": 85.0, "moe_and_attention": 675.0}
    with pytest.raises(ValueError, match="stated cap"):
        amdahl_ceiling(times, "scan", 2.92, stated_cap=1.06)

    # The cap the share actually implies is accepted and echoed back.
    ok = amdahl_ceiling(times, "scan", 2.92, stated_cap=760.0 / 675.0)
    assert ok["infinite_speedup_cap"] == pytest.approx(1.126, abs=0.001)
    assert ok["stated_cap"] == pytest.approx(1.126, abs=0.001)


def test_amdahl_rejects_impossible_inputs():
    with pytest.raises(ValueError, match="negative"):
        amdahl_ceiling({"a": -1.0, "b": 10.0}, "a", 2.0)
    with pytest.raises(ValueError, match="non-negative"):
        amdahl_ceiling({"a": 1.0, "b": 1.0}, "a", 2.0, tolerance=-1.0)
    with pytest.raises(ValueError, match="at least 1.0"):
        amdahl_ceiling({"a": 1.0, "b": 1.0}, "a", 2.0, stated_cap=0.5)


def test_dossier_amdahl_table_and_diff_flow_through():
    # Neither point dominates: meas is cheaper, meas2 is better and faster AND
    # wins on quality-per-dollar, which is what recommend() optimizes. Both stay
    # on the frontier, so the diff has a real baseline to diff against.
    records = [
        _record("meas", 0.8, 0.25, 100.0, config={"max_num_seqs": 8}),
        _record("meas2", 1.0, 0.3, 90.0, config={"max_num_seqs": 64}),
    ]
    amdahl = amdahl_ceiling({"scan": 85.0, "rest": 675.0}, "scan", 3.013 / 2.94)

    dossier = build_plan_dossier(records, workload_name="w", amdahl=amdahl)
    assert dossier.amdahl_ceiling["share_of_total"] == pytest.approx(0.112, abs=0.001)
    assert dossier.recommendation.record_id == "meas2"
    assert dossier.config_diff["changed"]["max_num_seqs"] == {"from": 8, "to": 64}


def test_dossier_diff_is_vacuous_when_the_pick_is_the_only_frontier_point():
    # meas2 dominates meas, so the frontier holds one point and there is no other
    # measured point to call a baseline. The diff must say so, not invent one.
    records = [
        _record("meas", 0.8, 0.5, 100.0, config={"max_num_seqs": 8}),
        _record("meas2", 0.9, 0.4, 90.0, config={"max_num_seqs": 64}),
    ]
    dossier = build_plan_dossier(records, workload_name="w")
    assert dossier.recommendation.record_id == "meas2"
    assert len(dossier.measured_frontier) == 1
    assert dossier.config_diff["changed"] == {"max_num_seqs": {"from": None, "to": 64}}
