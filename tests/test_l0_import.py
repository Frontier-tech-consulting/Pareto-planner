"""Offline round-trip tests for Spec 01 S0: L0 JSONL importer & G-evidence gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import (
    EvidenceStatus,
    EvidenceStore,
    FlashAttnL0Metrics,
    L0Controls,
    RMSNormL0Metrics,
    import_l0_jsonl,
    validate_l0_evidence_gate,
)


def _rmsnorm_row(**overrides) -> dict:
    base = {
        "spec_ref": "specs/01-triton-kernel-optimizer",
        "layer": "L0",
        "scope": "kernel_l0",
        "provenance": "measured",
        "source": "modal:A100-SXM4-40GB:ae80e61:emit_evidence",
        "device": {
            "vendor": "nvidia",
            "name": "A100-SXM4-40GB",
            "sm": 108,
            "vram_gb": 40.0,
            "interconnect": "NVLink",
            "status": "vendor_claim",
        },
        "software": {
            "versions": {"torch": "2.6.0", "triton": "3.2.0"},
            "git_sha": "ae80e61",
            "image": "modal-ohlala@sha256:abc123",
        },
        "workload": {
            "profile": "single",
            "model": "Olala-v1.0-mini-7A1B-base",
            "seq_lens": [2048],
            "batch": 4096,
        },
        "key": {
            "kernel": "rmsnorm",
            "config_winner": "num_warps=8,BLOCK_SIZE=2048@sm80",
            "shape": "M=4096,D=2048",
        },
        "config": {
            "sm_arch": "sm80",
            "num_warps": 8,
            "num_stages": 2,
            "BLOCK_SIZE": 2048,
            "weight_offset": 1.0,
        },
        "metrics": {
            "kind": "rmsnorm",
            "dram_gbps": 1280.5,
            "dram_roofline_pct": 82.3,
            "bytes_moved": 33_554_432,
        },
        "quality": {
            "eval_suite": "parity@fp16:1e-3,bf16:5e-3",
            "score": 0.9999,
            "baseline_delta": 1.2e-4,
        },
        "controls": {
            "torch_twice_self_consistency": True,
            "interpret_micro_smoke": True,
            "ir_spill_count": 0,
            "ncu_metrics_verified": True,
        },
        "verdict": {
            "gate": "pass",
            "notes": "82.3% DRAM roofline, 0 spills",
        },
        "third_opinion": {
            "baseline": "LigerRMSNormFunction",
            "max_abs_err": 1.1e-4,
        },
    }
    base.update(overrides)
    return base


def _flash_attn_row(**overrides) -> dict:
    base = {
        "spec_ref": "specs/01-triton-kernel-optimizer",
        "layer": "L0",
        "scope": "kernel_l0",
        "provenance": "measured",
        "source": "modal:A100-SXM4-40GB:ae80e61:emit_evidence",
        "device": {
            "vendor": "nvidia",
            "name": "A100-SXM4-40GB",
            "sm": 108,
            "vram_gb": 40.0,
            "interconnect": "NVLink",
            "status": "vendor_claim",
        },
        "software": {
            "versions": {"torch": "2.6.0", "triton": "3.2.0"},
            "git_sha": "ae80e61",
            "image": "modal-ohlala@sha256:abc123",
        },
        "workload": {
            "profile": "single",
            "model": "Olala-v1.0-mini-7A1B-base",
            "seq_lens": [2048],
            "batch": 4,
        },
        "key": {
            "kernel": "flash_attn",
            "config_winner": "BLOCK_M=64,BLOCK_N=64,num_warps=4@sm80",
            "shape": "B=4,Hq=32,Hkv=8,L=2048,D=128,causal=True",
        },
        "config": {
            "sm_arch": "sm80",
            "num_warps": 4,
            "num_stages": 2,
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "causal": True,
            "gqa_group_size": 4,
        },
        "metrics": {
            "kind": "flash_attn",
            "tflops": 148.2,
            "latency_p50_ms": 0.92,
            "latency_p95_ms": 0.97,
            "causal_flops_formula": "2.0 * B * H_q * L_q * L_k * D / latency_s / 1e12",
        },
        "quality": {
            "eval_suite": "parity@fp16:1e-3,bf16:5e-3",
            "score": 0.9998,
            "baseline_delta": 3.5e-4,
        },
        "controls": {
            "torch_twice_self_consistency": True,
            "interpret_micro_smoke": True,
            "ir_spill_count": 0,
            "ncu_metrics_verified": True,
        },
        "verdict": {
            "gate": "pass",
            "notes": "148.2 TFLOP/s causal GQA forward",
        },
    }
    base.update(overrides)
    return base


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def test_l0_round_trip_ingests_rmsnorm_and_flash_attn_with_g_evidence_green(tmp_path: Path):
    jsonl = _write_jsonl(tmp_path / "l0_evidence.jsonl", [_rmsnorm_row(), _flash_attn_row()])
    store = EvidenceStore(tmp_path / "evidence.jsonl")

    ingested = import_l0_jsonl(jsonl, store)
    assert len(ingested) == 2

    reloaded = store.filter(layer="L0", scope="kernel_l0", provenance=EvidenceStatus.MEASURED)
    assert len(reloaded) == 2

    rms, fa = reloaded
    assert isinstance(rms.metrics.l0, RMSNormL0Metrics)
    assert rms.metrics.l0.dram_gbps == pytest.approx(1280.5)
    assert rms.metrics.dram_pct == pytest.approx(82.3)
    assert rms.cost is None
    assert rms.l0_controls == L0Controls(
        torch_twice_self_consistency=True,
        interpret_micro_smoke=True,
        ir_spill_count=0,
        ncu_metrics_verified=True,
    )
    assert "ir_spill_count=0" in rms.controls

    assert isinstance(fa.metrics.l0, FlashAttnL0Metrics)
    assert fa.metrics.l0.tflops == pytest.approx(148.2)
    assert fa.metrics.graph_exec_ms == pytest.approx(0.92)
    assert fa.metrics.itl_p50_ms is None  # kernel latency must never be conflated with ITL
    assert fa.cost is None

    gate = validate_l0_evidence_gate(reloaded)
    assert gate.passed, gate.detail
    assert gate.name == "G-evidence"


def test_l0_importer_rejects_failing_parity_rows_by_default(tmp_path: Path):
    failed = _rmsnorm_row(verdict={"gate": "fail", "notes": "bf16 parity exceeded 5e-3"})
    jsonl = _write_jsonl(tmp_path / "l0_evidence.jsonl", [failed])
    store = EvidenceStore(tmp_path / "evidence.jsonl")

    with pytest.raises(ValueError, match="refusing non-passing L0 row"):
        import_l0_jsonl(jsonl, store)
    assert store.load_all() == []

    # Opt-in skip_failed drops only the failing row while ingesting passing rows.
    mixed = _write_jsonl(tmp_path / "mixed.jsonl", [failed, _flash_attn_row()])
    ingested = import_l0_jsonl(mixed, store, skip_failed=True)
    assert len(ingested) == 1
    assert ingested[0].config["kernel"] == "flash_attn"


def test_l0_importer_rejects_duplicate_keys(tmp_path: Path):
    jsonl = _write_jsonl(tmp_path / "dup.jsonl", [_rmsnorm_row(), _rmsnorm_row()])
    store = EvidenceStore(tmp_path / "evidence.jsonl")

    with pytest.raises(ValueError, match="duplicate L0 evidence key"):
        import_l0_jsonl(jsonl, store)


def test_l0_importer_enforces_discriminated_metrics_and_silicon_status(tmp_path: Path):
    bad_metrics = _rmsnorm_row(metrics={"kind": "rmsnorm", "dram_gbps": 1000.0})
    jsonl = _write_jsonl(tmp_path / "bad_metrics.jsonl", [bad_metrics])
    store = EvidenceStore(tmp_path / "evidence.jsonl")
    with pytest.raises(ValidationError):
        import_l0_jsonl(jsonl, store)

    arch_only = _rmsnorm_row(
        device={"vendor": "nvidia", "name": "Rubin", "vram_gb": 288.0, "status": "arch_ready"}
    )
    jsonl2 = _write_jsonl(tmp_path / "arch.jsonl", [arch_only])
    with pytest.raises(ValidationError):
        import_l0_jsonl(jsonl2, store)


def test_g_evidence_gate_fails_on_empty_records():
    gate = validate_l0_evidence_gate([])
    assert not gate.passed
