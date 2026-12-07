"""Planner golden tests: 3D dominance, Amdahl ceiling, recommendation, config diff."""

from __future__ import annotations

import pytest

from paretoplanner.evidence import (
    CloudOpexCost,
    Cost,
    DeviceInfo,
    EvidenceRecord,
    Metrics,
    Quality,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.planner import (
    PlannerConstraints,
    amdahl_ceiling,
    compute_frontier,
    config_diff,
    excluded_records,
    recommend,
)


def _record(rid, quality, cost_per_1m, ttft_p95, config=None, provenance="measured"):
    return EvidenceRecord(
        id=rid,
        spec_ref="specs/test",
        layer="L2",
        provenance=provenance,
        source="measured:test-harness" if provenance == "measured" else f"{provenance}:test",
        device=DeviceInfo(vendor="nvidia", name="L4"),
        software=SoftwareInfo(),
        workload=WorkloadFingerprint(profile="single", model="m"),
        config=config or {},
        metrics=Metrics(ttft_p95_ms=ttft_p95),
        quality=Quality(eval_suite="suite", score=quality),
        cost=Cost(
            model="cloud_opex",
            cloud_opex=CloudOpexCost(
                usd_per_hour=1.0, usd_per_1m_tokens=cost_per_1m, price_table_version="t"
            ),
        ),
        verdict=Verdict(gate="pass"),
    )


def test_dominated_point_excluded():
    good = _record("good", 0.8, 0.5, 100.0)
    worse_everywhere = _record("bad", 0.5, 0.9, 300.0)
    frontier, dominated = compute_frontier([good, worse_everywhere])
    assert [p.record_id for p in frontier] == ["good"]
    assert [p.record_id for p in dominated] == ["bad"]


def test_tradeoff_points_coexist():
    cheap = _record("cheap", 0.6, 0.2, 200.0)
    fast = _record("fast", 0.6, 0.5, 50.0)
    best = _record("best", 0.9, 0.5, 50.0)
    frontier, _ = compute_frontier([cheap, fast, best])
    ids = {p.record_id for p in frontier}
    # fast dominates cheap (equal quality, cheaper latency, higher cost? no — cost 0.5 > 0.2)
    # cheap is not dominated by fast: cheap wins cost. best dominates fast (equal cost, better quality, equal latency)
    assert "cheap" in ids
    assert (
        "fast" not in ids
    )  # dominated by best: same latency, higher quality, same cost? cost equal 0.5, quality higher
    assert "best" in ids


def test_missing_quality_axis_is_excluded_not_plotted():
    record = _record("r", 0.7, 0.3, 90.0)
    record.quality = None
    frontier, _ = compute_frontier([record])
    assert frontier == []
    assert "quality" in excluded_records([record])[record.id]


def test_constraints_filter_infeasible_points():
    slow_but_cheap = _record("cheap", 0.9, 0.1, 900.0)
    feasible = _record("mid", 0.8, 0.4, 200.0)
    frontier, _ = compute_frontier([slow_but_cheap, feasible])
    chosen = recommend(frontier, PlannerConstraints(ttft_p95_ms_max=500, quality_min=0.7))
    assert chosen.record_id == "mid"


def test_amdahl_ceiling_matches_ohlala_numbers():
    # The measured ohlala case: scan 85 ms of a 760 ms forward, 2.4% scan speedup
    result = amdahl_ceiling({"scan": 85.0, "rest": 675.0}, "scan", 3.013 / 2.94)
    assert result["share_of_total"] == pytest.approx(0.112, abs=0.001)
    assert result["infinite_speedup_cap"] == pytest.approx(760.0 / 675.0, rel=1e-3)
    assert result["infinite_speedup_cap"] == pytest.approx(1.126, abs=0.01)


def test_amdahl_rejects_bad_inputs():
    with pytest.raises(ValueError):
        amdahl_ceiling({"a": 0.0}, "a", 2.0)
    with pytest.raises(ValueError):
        amdahl_ceiling({"a": 1.0}, "a", 1.0)
    with pytest.raises(KeyError):
        amdahl_ceiling({"a": 1.0}, "b", 2.0)


def test_config_diff_reports_only_changed_keys():
    baseline = _record("base", 0.7, 0.5, 100.0, config={"max_num_seqs": 8, "block_size": 16})
    chosen = _record("chosen", 0.9, 0.5, 80.0, config={"max_num_seqs": 64, "block_size": 16})
    diff = config_diff({"base": baseline, "chosen": chosen}, chosen, baseline)
    assert diff["changed"] == {
        "max_num_seqs": {"from": 8, "to": 64},
    }
    assert "block_size" in diff["unchanged_keys"]
