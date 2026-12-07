"""Ports, gates, mock pipeline, and the ohlala importer."""

from __future__ import annotations

import time

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import (
    CloudOpexCost,
    Cost,
    DeviceInfo,
    EvidenceRecord,
    EvidenceStore,
    Metrics,
    Quality,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.gates import (
    GateChain,
    GateRegistry,
    GrammarValidityGate,
    NumericParityGate,
    QualityScoreGate,
)
from paretoplanner.planner import compute_frontier
from paretoplanner.planner.ohlala_import import (
    import_bandwidth_csv,
    import_benchmark_md,
    import_ohlala_results,
)
from paretoplanner.ports import AdapterRegistry, MockServingAdapter, default_registry
from paretoplanner.workload import WorkloadSpec


def test_registry_registers_and_resolves():
    registry = AdapterRegistry()
    adapter = MockServingAdapter()
    registry.register("serving", "mock", adapter)
    assert registry.resolve("serving", "mock") is adapter
    with pytest.raises(KeyError):
        registry.resolve("serving", "vllm")
    with pytest.raises(ValueError):
        registry.register("serving", "mock", adapter)


def test_default_registry_has_mock():
    assert "serving" in default_registry().kinds()


def test_mock_pipeline_end_to_end_under_two_seconds(tmp_path):
    """The CI contract: full pipeline offline in <2 s."""
    start = time.perf_counter()

    spec = WorkloadSpec.single_model("mock-run", "mock-model")
    adapter = default_registry().resolve("serving", "mock")
    handle = adapter.launch(spec.stages[0].config)
    result = adapter.run(spec)

    record = EvidenceRecord(
        spec_ref="specs/test-mock",
        layer="L2",
        provenance="modelled",
        source="mock-pipeline:offline",
        device=DeviceInfo(vendor="cpu", name="mock-device"),
        software=SoftwareInfo(versions={"mock": "1"}),
        workload=WorkloadFingerprint(profile="single", model="mock-model"),
        config=handle["config"],
        metrics=Metrics(
            ttft_p50_ms=result["metrics"]["ttft_p50_ms"],
            ttft_p95_ms=result["metrics"]["ttft_p95_ms"],
            itl_p50_ms=result["metrics"]["itl_p50_ms"],
            tok_s_per_gpu=result["metrics"]["tok_s_per_gpu"],
        ),
        quality=Quality(eval_suite="mock-suite", score=0.5),
        cost=Cost(
            model="cloud_opex",
            cloud_opex=CloudOpexCost(
                usd_per_hour=0.0, usd_per_1m_tokens=0.1, price_table_version="mock"
            ),
        ),
        verdict=Verdict(gate="pass"),
    )

    from paretoplanner.evidence import EvidenceStore

    store = EvidenceStore(tmp_path / "ev.jsonl")
    store.append(record)
    frontier, dominated = compute_frontier(store.load_all())
    assert len(frontier) == 1
    assert dominated == []

    elapsed = time.perf_counter() - start
    assert elapsed < 2.0, f"mock pipeline took {elapsed:.2f}s"


def test_parity_gate_with_torch_tensors():
    torch = pytest.importorskip("torch")
    gate = NumericParityGate(atol=1e-2, rtol=1e-2)
    a = torch.ones(4, 4)
    ok = gate.verify(a, a + 0.001)
    assert ok.passed
    bad = gate.verify(a, a + 1.0)
    assert not bad.passed


def test_parity_gate_shape_mismatch():
    torch = pytest.importorskip("torch")
    gate = NumericParityGate()
    result = gate.verify(torch.ones(2, 2), torch.ones(3, 3))
    assert not result.passed
    assert "shape mismatch" in result.detail


def test_gate_chain_fail_fast_records_history():
    chain = GateChain([QualityScoreGate(min_score=0.5), GrammarValidityGate(min_valid_rate=1.0)])
    result = chain.verify(0.4, 0.4)
    assert not result.passed
    assert len(chain.history) == 1  # failed fast, second gate never ran


def test_gate_chain_all_pass():
    chain = GateChain([QualityScoreGate(min_score=0.5), GrammarValidityGate(min_valid_rate=0.8)])
    result = chain.verify(0.8, 0.9)
    assert result.passed


def test_gate_registry_open_closed():
    registry = GateRegistry()
    registry.register(QualityScoreGate(min_score=0.5))
    assert isinstance(registry.get("quality_score"), QualityScoreGate)
    with pytest.raises(KeyError):
        registry.get("nonexistent")


def test_workload_yaml_required_fields():
    with pytest.raises(ValidationError):
        WorkloadSpec(name="empty")


# --- ohlala importer ---------------------------------------------------------

BANDWIDTH_CSV = """N,provider,gbps,p20_gbps,p80_gbps
1024,triton,1100.5,1090.0,1110.0
1024,torch_eager,300.2,295.0,305.0
4096,triton,1240.0,1230.0,1250.0
"""

BENCHMARK_MD = """# Mamba-3 MIMO: measured results

| Measurement | Value | Device |
|---|---|---|
| Kernel isolated, S=512 (synthetic) | **2.92x** (8.57 ms -> 2.94 ms) | A100-SXM4-40GB |
| Kernel isolated, S=2048 | **2.88x** (32.44 ms -> 11.28 ms) | A100-SXM4-40GB |
"""


def test_import_bandwidth_csv(tmp_path):
    csv_path = tmp_path / "rmsnorm_bandwidth_bfloat16.csv"
    csv_path.write_text(BANDWIDTH_CSV, encoding="utf-8")
    store_path = tmp_path / "ev.jsonl"
    count = import_bandwidth_csv(csv_path, EvidenceStore(store_path))
    assert count == 3
    records = EvidenceStore(store_path).load_all()
    triton_rows = [r for r in records if r.config["provider"] == "triton"]
    assert len(triton_rows) == 2
    assert all(r.layer == "L0" for r in records)
    assert all(r.device.name == "A100-SXM4-40GB" for r in records)


def test_import_benchmark_md(tmp_path):
    md_path = tmp_path / "mamba3-mimo-benchmark.md"
    md_path.write_text(BENCHMARK_MD, encoding="utf-8")
    store_path = tmp_path / "ev.jsonl"
    count = import_benchmark_md(md_path, EvidenceStore(store_path))
    assert count == 2
    records = EvidenceStore(store_path).load_all()
    assert records[0].workload.seq_lens == [512]
    assert "2.92x" in records[0].verdict.notes


def test_import_ohlala_results_directory(tmp_path):
    (tmp_path / "rmsnorm_bandwidth_bfloat16.csv").write_text(BANDWIDTH_CSV, encoding="utf-8")
    (tmp_path / "mamba3-mimo-benchmark.md").write_text(BENCHMARK_MD, encoding="utf-8")
    (tmp_path / "unrelated.txt").write_text("noise", encoding="utf-8")
    count = import_ohlala_results(tmp_path, tmp_path / "ev.jsonl")
    assert count == 5
