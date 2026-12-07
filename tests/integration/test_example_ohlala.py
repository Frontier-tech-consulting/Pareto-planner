"""Tests for the ohlala kernel example: the L0 evidence path, end to end.

These tests stand in for the integration the example exists to document. They
drive the real CLI (`examples/ohlala-kernel-example/emit_l0.py`) as a subprocess,
so the exit codes, the refusal path, and the gate result are all verified the way
a consumer would experience them.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from paretoplanner.evidence import EvidenceStore, import_l0_jsonl, validate_l0_evidence_gate
from tests._helpers.paths import REPO_ROOT

PROJECT_ROOT = REPO_ROOT
EXAMPLE = PROJECT_ROOT / "examples" / "ohlala-kernel-example"
EMITTER = EXAMPLE / "emit_l0.py"
RESULTS = EXAMPLE / "results"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(EMITTER), *args], capture_output=True, text=True, timeout=120
    )


def _row(kernel: str = "rmsnorm") -> dict:
    """A contract-shaped measured row. Values are illustrative; the schema is not."""
    base = {
        "spec_ref": "specs/01-triton-kernel-optimizer",
        "layer": "L0",
        "scope": "kernel_l0",
        "provenance": "measured",
        "source": "modal:A100-SXM4-40GB:example:emit_evidence",
        "device": {
            "vendor": "nvidia",
            "name": "A100-SXM4-40GB",
            "sm": 80,
            "vram_gb": 40.0,
            "interconnect": "NVLink",
            "status": "vendor_claim",
        },
        "software": {
            "versions": {"torch": "2.6.0", "triton": "3.2.0"},
            "git_sha": "example",
            "image": "example@sha256:0",
        },
        "workload": {
            "profile": "single",
            "model": "Olala-v1.0-mini-7A1B-base",
            "seq_lens": [512],
            "batch": 1,
        },
        "config": {"sm_arch": "sm80", "num_warps": 8, "BLOCK_SIZE": 2048},
        "quality": {"eval_suite": "kernel-parity", "score": 1.0},
        "controls": {
            "torch_twice_self_consistency": True,
            "interpret_micro_smoke": True,
            "ir_spill_count": 0,
            "ncu_metrics_verified": True,
        },
        "verdict": {"gate": "pass", "notes": "parity and roofline within gate"},
    }
    if kernel == "rmsnorm":
        base["key"] = {
            "kernel": "rmsnorm",
            "config_winner": "num_warps=8,BLOCK_SIZE=2048@sm80",
            "shape": "M=4096,D=2048",
        }
        base["metrics"] = {
            "kind": "rmsnorm",
            "dram_gbps": 1412.0,
            "dram_roofline_pct": 78.4,
            "bytes_moved": 100663296,
            "latency_p50_ms": 0.071,
        }
    else:
        base["key"] = {
            "kernel": "flash_attn",
            "config_winner": "BLOCK_M=128,BLOCK_N=64,warps=8@sm80",
            "shape": "B=1,Hq=32,Hkv=8,L=2048,D=128",
        }
        base["metrics"] = {
            "kind": "flash_attn",
            "tflops": 148.2,
            "latency_p50_ms": 0.92,
            "latency_p95_ms": 1.04,
            "causal_flops_formula": "2*B*Hq*Lq*Lk*D",
        }
    return base


def _write(tmp_path: Path, rows: list[dict], name: str = "l0_evidence.jsonl") -> Path:
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_example_ships_the_measured_artifacts_it_cites():
    """The example must cite real measured docs, not a placeholder."""
    benchmark = RESULTS / "mamba3-mimo-benchmark.md"
    egm = RESULTS / "egm-loop-spec01.md"
    assert benchmark.is_file() and egm.is_file()

    text = benchmark.read_text(encoding="utf-8")
    # The numbers the README quotes must exist in the cited artifact.
    assert "2.92x" in text
    assert "A100-SXM4-40GB" in text
    assert "~1.28x" in text


def test_repo_never_reaches_outside_its_own_tree():
    """No parent-directory path may appear in src/ or tests/ (the S1 invariant)."""
    offenders: list[str] = []
    marker = ".." + "/"
    for base in ("src", "tests"):
        for path in (PROJECT_ROOT / base).rglob("*.py"):
            if path.name == Path(__file__).name:
                continue  # this assertion names the pattern it forbids
            for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if marker in line and "noqa" not in line:
                    offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{line_no}: {line.strip()}")
    assert offenders == [], "paths escaping the repo:\n" + "\n".join(offenders)


def test_emitter_refuses_to_invent_rows_when_input_is_missing(tmp_path: Path):
    """Exit 2, with the upstream command named — never a fabricated row."""
    result = _run("--jsonl", str(tmp_path / "does_not_exist.jsonl"))
    assert result.returncode == 2
    assert "make evidence" in result.stderr
    assert "L0EvidenceRow" in result.stderr
    assert not (tmp_path / "evidence.jsonl").exists()


def test_emitter_imports_and_g_reports_the_gate(tmp_path: Path):
    jsonl = _write(tmp_path, [_row("rmsnorm"), _row("flash_attn")])
    out = tmp_path / "evidence.jsonl"

    result = _run("--jsonl", str(jsonl), "--out", str(out))
    assert result.returncode == 0, result.stderr

    summary = json.loads(result.stdout)
    assert summary["imported"] == 2
    assert summary["kernels"] == ["flash_attn", "rmsnorm"]
    assert summary["gate"] == "G-evidence"
    assert summary["gate_passed"] is True
    assert summary["store"] == str(out)

    stored = EvidenceStore(out).load_all()
    assert len(stored) == 2
    assert all(record.scope == "kernel_l0" for record in stored)


def test_emitter_validate_only_writes_no_store(tmp_path: Path):
    jsonl = _write(tmp_path, [_row()])
    result = _run("--jsonl", str(jsonl))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["store"] is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["l0_evidence.jsonl"]


def test_emitter_accepts_a_results_directory(tmp_path: Path):
    _write(tmp_path, [_row()])
    result = _run("--results", str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["imported"] == 1


def test_failing_parity_row_blocks_ingest_but_skip_failed_drops_it(tmp_path: Path):
    failing = _row("flash_attn")
    failing["verdict"] = {"gate": "fail", "notes": "bf16 parity exceeded 5e-3"}
    jsonl = _write(tmp_path, [failing])

    strict = _run("--jsonl", str(jsonl))
    assert strict.returncode != 0
    assert "refusing non-passing L0 row" in strict.stderr

    lenient = _run("--jsonl", str(jsonl), "--skip-failed")
    assert lenient.returncode == 1  # nothing left, so the gate cannot pass
    assert json.loads(lenient.stdout)["imported"] == 0


def test_g_evidence_gate_rejects_a_row_with_register_spills(tmp_path: Path):
    """A gate that only counts rows would pass this. It must not."""
    spilled = _row("rmsnorm")
    spilled["controls"]["ir_spill_count"] = 7
    jsonl = _write(tmp_path, [spilled])

    store = EvidenceStore(tmp_path / "evidence.jsonl")
    records = import_l0_jsonl(jsonl, store)
    gate = validate_l0_evidence_gate(records)
    assert gate.passed is False
    assert "spill" in gate.detail.lower()


def test_emitter_with_no_arguments_exits_two():
    """The default input is this example's own results/ dir, which ships no
    l0_evidence.jsonl — so a bare run refuses rather than fabricating one."""
    result = _run()
    assert result.returncode == 2
    assert "make evidence" in result.stderr


def test_gate_failure_does_not_write_the_out_store(tmp_path: Path):
    """The gate runs before --out is touched: a failing row must never be
    persisted just because a write was requested."""
    spilled = _row("rmsnorm")
    spilled["controls"]["ir_spill_count"] = 7
    jsonl = _write(tmp_path, [spilled])
    out = tmp_path / "evidence.jsonl"

    result = _run("--jsonl", str(jsonl), "--out", str(out))
    assert result.returncode == 1
    assert "G-evidence failed" in result.stderr
    assert not out.exists()


def test_ingest_error_exits_three_without_a_traceback(tmp_path: Path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    result = _run("--jsonl", str(bad))
    assert result.returncode == 3
    assert "ingest failed" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("kernel", ["rmsnorm", "flash_attn"])
def test_each_kernel_kind_is_discriminated(kernel: str, tmp_path: Path):
    """A GB/s row and a TFLOP/s row must not be interchangeable."""
    jsonl = _write(tmp_path, [_row(kernel)])
    records = import_l0_jsonl(jsonl, EvidenceStore(tmp_path / "evidence.jsonl"))
    assert records[0].config["kernel"] == kernel
    kind = records[0].config.get("metrics_kind") or records[0].metrics.l0.kind
    assert kind == kernel
