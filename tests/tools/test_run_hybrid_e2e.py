"""Offline unit tests for tools/run_hybrid_e2e.py (mocked probes, deterministic)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from paretoplanner.environments import WanLink
from paretoplanner.evidence import (
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    EvidenceStore,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.evidence.metrics import Metrics
from paretoplanner.evidence.stack import DeviceKind, EdgeRuntime, RuntimeStack
from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.integration

ROOT = REPO_ROOT
_spec = importlib.util.spec_from_file_location(
    "run_hybrid_e2e", ROOT / "tools" / "run_hybrid_e2e.py"
)
run_e2e = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules[_spec.name] = run_e2e
_spec.loader.exec_module(run_e2e)


def _fake_cloud_record() -> EvidenceRecord:
    return EvidenceRecord(
        spec_ref="13-runtime-middle-layer",
        layer="L2",
        scope="serving_e2e",
        provenance=EvidenceStatus.MEASURED,
        source="vllm-endpoint-probe:https://vllm.example.com",
        device=DeviceInfo(
            vendor="nvidia",
            name="nvidia/ada-l4",
            sm=89,
            vram_gb=24.0,
            status=EvidenceStatus.VENDOR_CLAIM,
        ),
        software=SoftwareInfo(versions={"engine": "vllm"}),
        workload=WorkloadFingerprint(profile="single", model="Qwen/Qwen2.5-7B-Instruct-AWQ"),
        config={"num_gpu_blocks": 14848, "kv_cache_max_concurrency": 58.0},
        metrics=Metrics(ttft_p50_ms=395.4, tok_s_per_gpu=52.1, n_samples=1),
        verdict=Verdict(gate="pass", notes="live vLLM probe"),
    )


def _fake_edge_record() -> EvidenceRecord:
    return EvidenceRecord(
        spec_ref="03-edge-sdk-layer",
        layer="L4",
        scope="serving_e2e",
        provenance=EvidenceStatus.MEASURED,
        source="qai-hub-workbench:jg9r4vvmg",
        device=DeviceInfo(
            vendor="qualcomm",
            name="Samsung Galaxy S24",
            status=EvidenceStatus.VENDOR_CLAIM,
        ),
        runtime_stack=RuntimeStack(
            runtime=EdgeRuntime.QAI_HUB,
            device_kind=DeviceKind.GENERAL,
            is_exact_target=True,
            compute_unit="npu",
            qai_hub_job_id="jg9r4vvmg",
        ),
        software=SoftwareInfo(versions={"qai-hub": "0.59.0"}),
        workload=WorkloadFingerprint(profile="single", model="LiquidAI/LFM2.5-1.2B"),
        metrics=Metrics(graph_exec_ms=0.953, graph_parts=16, peak_ram_mb=168.95),
        verdict=Verdict(gate="pass", notes="S24 DECODE_STEP"),
    )


def test_evaluate_hybrid_yaml_offline_emits_only_modelled_baseline(tmp_path: Path):
    store = EvidenceStore(tmp_path / "offline.jsonl")
    report = run_e2e.evaluate_hybrid_yaml(
        ROOT / "examples" / "hybrid-edge-cloud.yaml",
        live=False,
        store=store,
    )

    assert report.qovery_spec.project_name == "hybrid-edge-cloud-s24-l4"
    assert report.kv_plan.feasibility == "fits_in_vram"
    assert report.measured_wan_link is None
    assert report.measured_cloud_record is None
    assert report.measured_edge_records == ()

    records = store.load_all()
    assert len(records) == 1
    assert records[0].provenance is EvidenceStatus.MODELLED
    # No measured records may enter the headline frontier from an offline run.
    assert [r for r in records if r.is_frontier_eligible] == []


def test_evaluate_hybrid_yaml_live_with_injected_probes_partitions_provenance(tmp_path: Path):
    store = EvidenceStore(tmp_path / "live.jsonl")
    report = run_e2e.evaluate_hybrid_yaml(
        ROOT / "examples" / "hybrid-edge-cloud.yaml",
        live=True,
        store=store,
        wan_url="https://gateway.example.com",
        vllm_url="https://vllm.example.com",
        wan_probe_fn=lambda _u: WanLink(
            wan_rtt_ms=354.0, wan_transfer_gbps=0.0038, wan_usd_per_gb=0.09, provenance="measured"
        ),
        vllm_probe_fn=lambda _u, _m: _fake_cloud_record(),
        edge_probe_fn=lambda: [_fake_edge_record()],
    )

    assert report.measured_wan_link is not None
    assert report.handoff_measured_wan is not None
    assert report.handoff_measured_wan.provenance == "measured"
    assert report.measured_cloud_record is not None
    assert len(report.measured_edge_records) == 1

    rows = {r["axis"]: r for r in report.comparison_rows()}
    assert rows["cloud_decode_tok_s"]["measured"] == pytest.approx(52.1)
    assert rows["cloud_kv_blocks"]["measured"] == 14848
    assert rows["wan_transfer_gbps"]["measured"] == pytest.approx(0.0038)
    assert rows["edge_measured_records"]["measured"] == 1

    records = store.load_all()
    assert len(records) == 3  # 1 MODELLED + 1 MEASURED cloud + 1 MEASURED edge
    assert sum(1 for r in records if r.provenance is EvidenceStatus.MODELLED) == 1
    assert sum(1 for r in records if r.provenance is EvidenceStatus.MEASURED) == 2
