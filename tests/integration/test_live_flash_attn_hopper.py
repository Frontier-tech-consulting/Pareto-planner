"""Live Hopper (sm_90) validation of the FlashAttention lowering path (review finding M2).

Why this test exists
--------------------
The repository's own GKE GPU is an L4 (``sm_89``), and Cloud Run offers L4 only, so neither can run
FlashAttention-3. This test is the one place that proves the FA-3 path on real Hopper silicon: it
shells out to :mod:`tools.probe_flash_attn_stage`, which installs the real ``flash_attn`` wheel on a
Modal H100, resolves every non-ETL stage callable, executes dense/varlen prefill **and paged decode
through a block table**, and finally asks the lowering seam what it would price for that target.

It is skipped by default: ``PARETO_MODAL_TESTS=1`` opens the gate, and the gate declares its cost
(~$0.60 per run) so a CI job cannot spend silently.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from tests._helpers.live import require_live_gate
from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.live

PROBE = REPO_ROOT / "tools" / "probe_flash_attn_stage.py"
BUDGET_USD = 2.00


def _run_probe() -> dict:
    """Run the Modal probe and return its ``PROBE_JSON`` payload."""
    proc = subprocess.run(
        [sys.executable, "-m", "modal", "run", str(PROBE)],
        capture_output=True,
        text=True,
        timeout=1500,
        cwd=REPO_ROOT,
        env={**os.environ, "PARETO_MODAL_GPU": "H100"},
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"modal run failed ({proc.returncode}):\n{(proc.stderr or proc.stdout)[-2000:]}"
        )
    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith("PROBE_JSON:"):
            return json.loads(line[len("PROBE_JSON:") :])
    raise AssertionError(f"no PROBE_JSON in probe output:\n{proc.stdout[-2000:]}")


@pytest.fixture(scope="module")
def hopper_probe() -> dict:
    """One H100 run per module, gated and budget-guarded (never per test)."""
    require_live_gate("modal-h100", budget_usd=BUDGET_USD)
    return _run_probe()


def test_probe_runs_on_hopper(hopper_probe: dict) -> None:
    assert hopper_probe["cuda"] is True
    assert tuple(hopper_probe["capability"]) == (9, 0), "this test is only meaningful on sm_90"
    assert hopper_probe["target_key"] == "nvidia/hopper-h100-sxm"
    assert hopper_probe["declared_generation"] == "fa3"


def test_flash_attention_stage_callables_are_bound_and_verified(hopper_probe: dict) -> None:
    callables = hopper_probe["stage_callables"]
    assert callables["prefill"].startswith("flash_attn.flash_attn_interface.")
    assert callables["decode"] == "flash_attn.flash_attn_interface.flash_attn_with_kvcache"
    # bert_padding is a real pre/postprocess API and must be bound, not merely declared.
    assert callables["preprocess"] == "flash_attn.bert_padding.unpad_input"
    assert callables["postprocess"] == "flash_attn.bert_padding.pad_input"


def test_prefill_and_paged_decode_execute_on_hopper(hopper_probe: dict) -> None:
    executed = hopper_probe["executed"]
    assert executed.get("prefill_dense_finite") is True
    assert executed.get("prefill_varlen_finite") is True
    assert executed.get("decode_contiguous_finite") is True
    # Paged decode through a block table: the shape a PagedAttention scheduler really uses.
    assert "decode_paged_error" not in executed, executed.get("decode_paged_error")
    assert executed.get("decode_paged_finite") is True
    assert executed["decode_paged_shape"] == [1, 1, 8, 64]
    assert executed["decode_paged_block_table_len"] == 32  # 512 tokens / block_size 16


def test_sm90_kernel_modules_are_present(hopper_probe: dict) -> None:
    """FA-3 on Hopper is a real build artefact, not only a declared generation string."""
    modules = hopper_probe["sm90_kernel_modules"]
    assert modules["cute.flash_fwd_sm90"] is True, (
        "the installed wheel is missing the sm90 forward kernel, so this run was FA-2 only"
    )


def test_lowering_seam_prices_the_hopper_target(hopper_probe: dict) -> None:
    plan = hopper_probe.get("dsl_lowering")
    assert plan is not None, hopper_probe.get("dsl_lowering_error")
    assert plan["generation"] == "fa3"
    assert plan["verified"] is True, "the technique must resolve to a real callable on this host"
    assert 0.0 < plan["eff_flops"] <= 1.0
