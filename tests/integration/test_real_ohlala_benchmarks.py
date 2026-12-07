"""Real-benchmark tests: the actual ohlala artifacts, reference code, and CLI.

These tests do not mock anything. They:

1. Parse the REAL measured-results doc committed in ``ohlala-v1-model/docs/results/``
   and drive real records through the frontier.
2. Re-derive the Amdahl ceiling from the doc's raw component times and check it
   against the planner's arithmetic.
3. Execute the REAL ohlala reference implementations (``rmsnorm_ref``,
   ``attention_ref``, ``mamba3_mimo_reference`` — pure torch, CPU) through the
   gate classes, including perturbation controls in the spirit of the source
   project's control arms.
4. Run the real CLI end-to-end over the imported evidence.

GPU execution is opt-in via ``tests/test_gpu_benchmarks.py`` (PARETO_GPU_TESTS=1):
these CPU tests stay hermetic, but they run the *actual* computation paths.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from paretoplanner.evidence import EvidenceStore
from paretoplanner.gates import NumericParityGate
from paretoplanner.planner import amdahl_ceiling, compute_frontier, excluded_records
from paretoplanner.planner.ohlala_import import import_ohlala_results
from tests._helpers.paths import REPO_ROOT

# Self-contained: the measured ohlala artifacts live in the kernel example
# (``examples/ohlala-kernel-example/results``) so this repo never reaches outside
# its own tree, and the example is the single place those numbers are cited from.
PROJECT_ROOT = REPO_ROOT
OHLALA_RESULTS = PROJECT_ROOT / "examples" / "ohlala-kernel-example" / "results"
# Optional, opt-in: the full ohlala-v1-model source tree, only used by the
# reference-code tests. Read from the environment so a standalone checkout can
# point anywhere; unset or absent, those tests skip rather than encoding a
# sibling-checkout assumption.
_OHLALA_SRC_DIR = os.environ.get("OHLALA_SRC_DIR")
OHLALA_SRC = Path(_OHLALA_SRC_DIR) if _OHLALA_SRC_DIR else None

pytestmark = pytest.mark.skipif(
    not OHLALA_RESULTS.exists(), reason="ohlala-v1-model results not present"
)


# --- 1. Real doc -> real records -> real frontier ----------------------------


def test_real_results_doc_imports_to_records(tmp_path):
    store_path = tmp_path / "evidence.jsonl"
    count = import_ohlala_results(OHLALA_RESULTS, store_path)
    assert count >= 2, "the committed results doc contains >=2 kernel-isolated rows"
    records = EvidenceStore(store_path).load_all()
    assert all(r.layer == "L0" for r in records)
    assert all(r.device.name == "A100-SXM4-40GB" for r in records)
    # Sequences recorded in the doc headline table
    seqs = {r.workload.seq_lens[0] for r in records}
    assert {512, 2048} <= seqs


def test_real_records_speedups_match_doc_claims(tmp_path):
    store_path = tmp_path / "evidence.jsonl"
    import_ohlala_results(OHLALA_RESULTS, store_path)
    records = EvidenceStore(store_path).load_all()
    by_seq = {r.workload.seq_lens[0]: r for r in records}

    s512 = by_seq[512]
    s2048 = by_seq[2048]
    # Doc: 2.92x (8.57 -> 2.94 ms) at S=512; 2.88x (32.44 -> 11.28 ms) at S=2048
    assert s512.metrics.itl_p50_ms == pytest.approx(2.94, abs=0.01)
    assert s2048.metrics.itl_p50_ms == pytest.approx(11.28, abs=0.01)
    assert "2.92x" in s512.verdict.notes
    assert "2.88x" in s2048.verdict.notes


def test_frontier_on_real_l0_records_flags_missing_cost_axis(tmp_path):
    """L0 records honestly carry no cost block, so they must NOT enter a frontier
    silently — the exclusion reason must say which axis is missing."""
    store_path = tmp_path / "evidence.jsonl"
    import_ohlala_results(OHLALA_RESULTS, store_path)
    records = EvidenceStore(store_path).load_all()

    frontier, _ = compute_frontier(records)
    assert frontier == [], "records without cost must never enter a frontier"
    reasons = excluded_records(records)
    assert all("cost" in reason for reason in reasons.values())


# --- 2. Amdahl ceiling re-derived from the doc's raw numbers -----------------


def test_amdahl_ceiling_recomputed_from_doc_component_times():
    """Doc facts: scan = 85 ms of a 760 ms forward pass (11.2%); measured
    isolated speedup 2.92x. The planner must reproduce the share and the cap."""
    result = amdahl_ceiling({"scan": 85.0, "moe_and_attention": 675.0}, "scan", 2.92)

    assert result["share_of_total"] == pytest.approx(0.1118, abs=0.001)
    # Even an INFINITELY fast scan leaves the 675 ms that remains:
    assert result["infinite_speedup_cap"] == pytest.approx(760.0 / 675.0, abs=0.001)
    # At the measured 2.92x, the e2e gain is marginal:
    expected_total_after = 675.0 + 85.0 / 2.92
    assert result["total_ms_after"] == pytest.approx(expected_total_after, abs=0.01)
    assert result["e2e_speedup"] == pytest.approx(760.0 / expected_total_after, abs=0.001)
    # The honest conclusion the doc draws: well under 1.1x end-to-end
    assert result["e2e_speedup"] < 1.1


def test_amdahl_infinite_cap_is_monotone_in_component_share():
    small_share = amdahl_ceiling({"a": 5.0, "b": 95.0}, "a", 100.0)
    large_share = amdahl_ceiling({"a": 50.0, "b": 50.0}, "a", 100.0)
    assert large_share["infinite_speedup_cap"] > small_share["infinite_speedup_cap"]


# --- 3. Real ohlala reference implementations through the gates ---------------


def _load_reference_module():
    torch = pytest.importorskip("torch", reason="cpu torch not installed")
    if OHLALA_SRC is None or not OHLALA_SRC.is_dir():
        pytest.skip(
            "set OHLALA_SRC_DIR to the ohlala-v1-model src tree to run reference-code tests"
        )
    assert str(OHLALA_SRC) not in sys.path
    sys.path.insert(0, str(OHLALA_SRC))
    try:
        from ohlala_kernels import reference as ref
    finally:
        sys.path.remove(str(OHLALA_SRC))
    return torch, ref


def test_real_rmsnorm_reference_parity_gate(tmp_path):
    torch, ref = _load_reference_module()
    gate = NumericParityGate(atol=1e-2, rtol=1e-2)

    x = torch.randn(16, 256, dtype=torch.bfloat16)
    w = torch.randn(256, dtype=torch.bfloat16)
    baseline = ref.rmsnorm_ref(x, w)

    # The gate passes the reference against itself (self-consistency control):
    assert gate.verify(baseline, ref.rmsnorm_ref(x, w)).passed

    # fp32 rerun must also agree within 1e-2 (the reference's cast-once rule):
    x_f32, w_f32 = x.float(), w.float()
    var = x_f32.pow(2).mean(-1, keepdim=True)
    manual = (w_f32 * (x_f32 * torch.rsqrt(var + 1e-6))).to(x.dtype)
    assert gate.verify(baseline, manual).passed


def test_real_rmsnorm_reference_catches_a_perturbed_candidate():
    """The control arm: a perturbation inside the loose tolerance but outside a
    tight one must be caught — mirroring the source project's noise-injection
    discipline. fp32 throughout, because bf16 quantization swallows a 0.1%
    delta below its own ULP."""
    torch, ref = _load_reference_module()
    x = torch.randn(8, 128, dtype=torch.float32)
    w = torch.randn(128, dtype=torch.float32)
    baseline = ref.rmsnorm_ref(x, w)  # fp32 in -> fp32 out

    perturbed = baseline * 1.001  # +0.1%: below bf16 ULP, above fp32 resolution

    loose = NumericParityGate(atol=1e-2, rtol=1e-2)
    assert loose.verify(baseline, perturbed).passed

    tight = NumericParityGate(atol=1e-4, rtol=1e-4)
    assert not tight.verify(baseline, perturbed).passed


def test_real_attention_reference_gqa_shapes():
    """The real attention_ref runs on CPU and respects GQA broadcasting — this
    is the exact parity target Spec 01's flash-attn forward will be judged
    against on GPU."""
    torch, ref = _load_reference_module()
    b, hq, hkv, length, dim = 2, 8, 2, 64, 32
    q = torch.randn(b, hq, length, dim, dtype=torch.bfloat16)
    k = torch.randn(b, hkv, length, dim, dtype=torch.bfloat16)
    v = torch.randn(b, hkv, length, dim, dtype=torch.bfloat16)

    out = ref.attention_ref(q, k, v, causal=True)
    assert out.shape == (b, hq, length, dim)

    # Causality check with real arithmetic: position t must not attend to t+1.
    # Zero the value of the last position; earlier positions must be unchanged.
    v2 = v.clone()
    v2[:, :, -1, :] = 0
    out2 = ref.attention_ref(q, k, v2, causal=True)
    assert torch.allclose(out[:, :, :-1, :].float(), out2[:, :, :-1, :].float(), atol=1e-2)


def test_real_mamba3_reference_chunk_invariance():
    """The real Mamba-3 MIMO reference: chunk size must not change the result
    beyond tolerance — the property the Triton kernel's parity relies on."""
    torch, ref = _load_reference_module()
    pytest.importorskip("einops")

    S, R, H, N, P = 64, 4, 8, 128, 32
    torch.manual_seed(0)

    def make(shape):
        return torch.randn(*shape, dtype=torch.float32)

    Q = make((S, R, 1, N))
    K = make((S, R, 1, N))
    V = make((S, H, P))
    ADT = -torch.rand(1, H, S).abs() * 0.05
    DT = torch.rand(1, H, S) * 0.01
    Trap = torch.randn(1, H, S)
    Q_bias = make((H, R, N))
    K_bias = make((H, R, N))
    MIMO_V = make((H, R, P))
    MIMO_Z = make((H, R, P))
    MIMO_Out = make((H, R, P))
    Angles = make((1, S, N // 4))
    D = make((H,))
    Z = make((1, S, H, P))

    y_block16 = ref.mamba3_mimo_reference(
        Q, K, V, ADT, DT, Trap, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, Angles, D, Z, block=16
    )
    y_block64 = ref.mamba3_mimo_reference(
        Q, K, V, ADT, DT, Trap, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, Angles, D, Z, block=64
    )
    gate = NumericParityGate(atol=1e-2, rtol=1e-2)
    result = gate.verify(y_block64, y_block16)
    assert result.passed, result.detail


# --- 4. Real CLI end-to-end over the imported evidence -----------------------


def test_cli_end_to_end_with_real_evidence(tmp_path):
    store_path = tmp_path / "evidence.jsonl"
    import_ohlala_results(OHLALA_RESULTS, store_path)

    # The CLI plan command over real L0 records: every one lacks cost, so the
    # dossier must be empty-frontier with the exclusion reason surfaced — the
    # honest behavior, verified through the real binary.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "paretoplanner.planner.cli",
            "plan",
            "--workload",
            str(PROJECT_ROOT / "examples" / "quickscale-rag.yaml"),
            "--evidence",
            str(store_path),
            "--out",
            str(tmp_path / "dossier.json"),
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    assert result.returncode == 0, result.stderr
    dossier = json.loads((tmp_path / "dossier.json").read_text())
    assert dossier["measured_frontier"] == []
    assert dossier["modelled_frontier"] == []
    assert dossier["recommendation"] is None
    assert all("cost" in reason for reason in dossier["records_excluded"].values())


def test_amdahl_via_cli_real_numbers(tmp_path):
    store_path = tmp_path / "evidence.jsonl"
    import_ohlala_results(OHLALA_RESULTS, store_path)
    breakdown = tmp_path / "components.json"
    breakdown.write_text(json.dumps({"scan": 85.0, "moe_and_attention": 675.0}))

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "paretoplanner.planner.cli",
            "plan",
            "--workload",
            str(PROJECT_ROOT / "examples" / "quickscale-rag.yaml"),
            "--evidence",
            str(store_path),
            "--amdahl-json",
            str(breakdown),
            "--amdahl-component",
            "scan",
            "--amdahl-speedup",
            "2.92",
            "--out",
            str(tmp_path / "dossier.json"),
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    assert result.returncode == 0, result.stderr
    dossier = json.loads((tmp_path / "dossier.json").read_text())
    ceiling = dossier["amdahl_ceiling"]
    assert ceiling["share_of_total"] == pytest.approx(0.1118, abs=0.001)
    assert ceiling["e2e_speedup"] < 1.1
    assert math.isfinite(ceiling["infinite_speedup_cap"])
