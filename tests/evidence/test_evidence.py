"""Evidence schema golden tests: quality axis, both cost models, append-only store."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import (
    CloudOpexCost,
    Cost,
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    EvidenceStore,
    Metrics,
    Quality,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
    deterministic_id,
    estimate_capex_cost,
    estimate_opex_cost,
    migrate_v01,
    min_trust,
    record_from_dict,
)


def _record(**overrides):
    base = dict(
        spec_ref="specs/test",
        layer="L2",
        provenance="measured",
        source="measured:test-harness",
        device=DeviceInfo(vendor="nvidia", name="L4", vram_gb=24.0),
        software=SoftwareInfo(versions={"vllm": "0.32"}),
        workload=WorkloadFingerprint(profile="single", model="Qwen/Qwen2.5-0.5B"),
        config={"max_num_seqs": 32},
        metrics=Metrics(ttft_p95_ms=120.0, tok_s_per_gpu=900.0),
        quality=Quality(eval_suite="mmlu-mini", score=0.71),
        cost=Cost(
            model="cloud_opex",
            cloud_opex=CloudOpexCost(
                usd_per_hour=1.1, usd_per_1m_tokens=0.34, price_table_version="2026-11"
            ),
        ),
        verdict=Verdict(gate="pass"),
    )
    base.update(overrides)
    return EvidenceRecord(**base)


def test_record_roundtrips_through_json():
    record = _record()
    revived = EvidenceRecord.model_validate_json(record.model_dump_json())
    assert revived.id == record.id
    assert revived.quality.score == 0.71


def test_quality_is_required_and_bounded():
    with pytest.raises(ValidationError):
        Quality(eval_suite="x", score=1.5)
    with pytest.raises(ValidationError):
        Quality(eval_suite="x", score=-0.1)


def test_opex_cost_requires_block():
    with pytest.raises(ValidationError):
        Cost(model="cloud_opex")


def test_capex_cost_requires_block():
    with pytest.raises(ValidationError):
        Cost(model="sovereign_capex")


def test_opex_arithmetic():
    # 1.1 $/h at 900 tok/s -> dollars per token-hour, scaled to 1M tokens
    cost = estimate_opex_cost(1.1, 900.0, price_table_version="2026-11")
    expected = 1.1 / (900.0 * 3600.0) * 1_000_000
    assert cost.usd_per_1m_tokens == pytest.approx(expected, rel=1e-5)
    assert cost.usd_per_1m_tokens == pytest.approx(0.34, abs=0.01)


def test_capex_arithmetic_monotonicity():
    # Doubling capex raises $/1M tokens but NOT 2x — power cost is fixed and
    # does not scale with hardware spend.
    base = estimate_capex_cost(
        capex_usd=30_000,
        amortization_months=36,
        power_kw=0.6,
        utilization_pct=70,
        tokens_per_second=1000.0,
    )
    double_capex = estimate_capex_cost(
        capex_usd=60_000,
        amortization_months=36,
        power_kw=0.6,
        utilization_pct=70,
        tokens_per_second=1000.0,
    )
    assert double_capex.usd_per_1m_tokens > base.usd_per_1m_tokens
    assert double_capex.usd_per_1m_tokens < 2 * base.usd_per_1m_tokens
    # With power zeroed, the hardware term alone scales exactly 2x:
    hw_only = estimate_capex_cost(
        capex_usd=30_000,
        amortization_months=36,
        power_kw=0.0,
        electricity_usd_per_kwh=0.0,
        utilization_pct=70,
        tokens_per_second=1000.0,
    )
    hw_only_double = estimate_capex_cost(
        capex_usd=60_000,
        amortization_months=36,
        power_kw=0.0,
        electricity_usd_per_kwh=0.0,
        utilization_pct=70,
        tokens_per_second=1000.0,
    )
    assert hw_only_double.usd_per_1m_tokens == pytest.approx(2 * hw_only.usd_per_1m_tokens)


def test_capex_values_are_physically_sane():
    # A $30k node amortized over 36 months drawing 0.6 kW at 70% utilization
    # serving 1000 tok/s: ~$833/mo hardware + ~$63/mo power spread over
    # ~1.84B tokens/mo (1000 tok/s x 3600 x 730.56 h/mo x 0.7) -> ~$0.49/1M.
    cost = estimate_capex_cost(
        capex_usd=30_000,
        amortization_months=36,
        power_kw=0.6,
        utilization_pct=70,
        tokens_per_second=1000.0,
    )
    assert 0.30 < cost.usd_per_1m_tokens < 0.70


def test_store_is_append_only_and_loadable(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.jsonl")
    store.append(_record(config={"a": 1}))
    store.append(_record(config={"a": 2}))
    loaded = store.load_all()
    assert len(loaded) == 2
    assert [r.config["a"] for r in loaded] == [1, 2]
    # File content is one JSON object per line
    lines = (tmp_path / "evidence.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    assert all(isinstance(json.loads(line), dict) for line in lines)


def test_store_filter(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.jsonl")
    store.append(_record())
    store.append(_record(layer="L0", spec_ref="specs/other"))
    assert len(store.filter(layer="L0")) == 1
    assert len(store.filter(spec_ref="specs/test")) == 1
    assert store.filter(device_name="H100") == []


# --- BLOCKER #3: one provenance vocabulary, trust lattice, immutable datasheets ---


def test_min_trust_returns_the_weakest_input():
    assert min_trust(EvidenceStatus.MEASURED, EvidenceStatus.MODELLED) == EvidenceStatus.MODELLED
    assert (
        min_trust(EvidenceStatus.VENDOR_CLAIM, EvidenceStatus.ARCH_READY)
        == EvidenceStatus.ARCH_READY
    )
    assert min_trust(EvidenceStatus.MEASURED) == EvidenceStatus.MEASURED
    assert min_trust() == EvidenceStatus.UNVERIFIED


def test_measured_record_cannot_claim_arch_ready_silicon():
    """A measurement cannot come from announced architecture with no silicon."""
    with pytest.raises(ValidationError, match="arch_ready"):
        _record(device=DeviceInfo(vendor="qualcomm", name="hexagon-npu", status="arch_ready"))


def test_measured_record_requires_a_source():
    with pytest.raises(ValidationError, match="source"):
        _record(source="")


def test_modelled_record_on_arch_ready_silicon_is_allowed():
    """Modelling announced hardware is the point — only *measuring* it is a lie."""
    record = _record(
        provenance="modelled",
        source="simulate/roofline:v1",
        device=DeviceInfo(vendor="qualcomm", name="hexagon-npu", status="arch_ready"),
    )
    assert record.effective_input_trust == EvidenceStatus.ARCH_READY
    assert not record.is_frontier_eligible


def test_frontier_eligibility_is_measured_only():
    assert _record().is_frontier_eligible
    for status in ("modelled", "vendor_claim", "arch_ready", "unverified"):
        assert not _record(provenance=status, source="x").is_frontier_eligible


def test_datasheet_status_does_not_upgrade_a_record():
    """An A100 run does not make A100's datasheet measured, nor vice versa."""
    record = _record(device=DeviceInfo(vendor="nvidia", name="A100", status="vendor_claim"))
    assert record.provenance == EvidenceStatus.MEASURED
    assert record.effective_input_trust == EvidenceStatus.VENDOR_CLAIM


# --- BLOCKER #4: legacy migration fails closed ---


def _legacy_row(**overrides):
    row = {
        "id": "legacy01",
        "spec_ref": "specs/legacy",
        "layer": "L2",
        "device": {"vendor": "nvidia", "name": "L4"},
        "software": {"versions": {"vllm": "0.32"}},
        "workload": {"profile": "single", "model": "m"},
        "config": {},
        "metrics": {"ttft_p95_ms": 100.0},
        "verdict": {"gate": "pass"},
    }
    row.update(overrides)
    return row


def test_legacy_row_without_provenance_is_unverified_not_measured():
    """The fail-open default is the whole defect: unknown must never become measured."""
    record = record_from_dict(_legacy_row())
    assert record.provenance == EvidenceStatus.UNVERIFIED
    assert "inferred_provenance" in record.migration_flags
    assert not record.is_frontier_eligible


def test_legacy_mock_row_is_modelled():
    record = record_from_dict(_legacy_row(software={"versions": {"mock": "1"}}))
    assert record.provenance == EvidenceStatus.MODELLED
    assert not record.is_frontier_eligible


def test_migration_promotes_only_when_explicitly_trusted(tmp_path):
    src = tmp_path / "v01.jsonl"
    src.write_text(json.dumps(_legacy_row()) + "\n", encoding="utf-8")

    counts_untrusted = migrate_v01(src, tmp_path / "out-default.jsonl")
    assert counts_untrusted == {"unverified": 1}

    counts_trusted = migrate_v01(src, tmp_path / "out-trusted.jsonl", trust=EvidenceStatus.MEASURED)
    assert counts_trusted == {"measured": 1}
    revived = EvidenceStore(tmp_path / "out-trusted.jsonl").load_all()[0]
    assert revived.source.startswith("migrate-v01:trust=")


# --- BLOCKER #5: deterministic ids so a modelled rerun is byte-identical ---


def test_deterministic_id_is_order_insensitive_for_keys():
    left = deterministic_id({"a": 1, "b": [2, {"c": 3}]})
    right = deterministic_id({"b": [2, {"c": 3}], "a": 1})
    assert left == right
    assert len(left) == 12


def test_deterministic_id_differs_on_input_change():
    assert deterministic_id({"a": 1}) != deterministic_id({"a": 2})
