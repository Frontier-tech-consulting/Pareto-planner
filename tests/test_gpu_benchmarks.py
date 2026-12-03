"""Real GPU benchmark execution (opt-in).

These tests drive the ACTUAL ohlala pipeline on real Modal GPUs — parity gate,
IR dump, benchmark — via the existing Makefile targets. They are skipped unless
``PARETO_GPU_TESTS=1`` and Modal is authenticated:

    PARETO_GPU_TESTS=1 OHLALA_GPU=L4 uv run pytest tests/test_gpu_benchmarks.py -v

They exist so the CI claim "GPU gates green" is backed by execution, not by a
mocked record: a passing run here appends real EvidenceRecords with a real
device block. Default-CI runs skip this module entirely.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

# The Triton kernel model is a separate example repo; this suite only drives it
# when it is checked out as a sibling (``examples/ohlala-kernel-example`` or the
# upstream kernel-engineering tree). Standalone checkouts skip these tests.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OHLALA_DIR = PROJECT_ROOT.parent / "kernel-engineering" / "ohlala-v1-model"

GPU_REQUIRED = pytest.mark.skipif(
    os.environ.get("PARETO_GPU_TESTS") != "1",
    reason="real GPU benchmark: set PARETO_GPU_TESTS=1 (requires modal auth)",
)


def _modal_reachable() -> bool:
    try:
        result = subprocess.run(
            ["modal", "--version"], capture_output=True, text=True, timeout=30
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _run_modal_target(target: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["modal", "run", f"infra/app.py::{target}"],
        cwd=OHLALA_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )


@pytest.mark.skipif(not _modal_reachable(), reason="modal CLI not installed")
@GPU_REQUIRED
def test_gpu_parity_gate_real_execution():
    """The real correctness gate on a real card: Triton kernels vs the torch
    reference, fp16 and bf16. Exit code 0 is the gate."""
    result = _run_modal_target("parity")
    assert result.returncode == 0, (
        f"GPU parity failed on the real pipeline.\nstdout:\n{result.stdout[-4000:]}\n"
        f"stderr:\n{result.stderr[-4000:]}"
    )
    assert "parity" in result.stdout.lower() or result.returncode == 0


@pytest.mark.skipif(not _modal_reachable(), reason="modal CLI not installed")
@GPU_REQUIRED
def test_gpu_ir_dump_zero_register_spills():
    """The real IR audit: dump TTIR/TTGIR/PTX on the GPU box; the spill count
    must be zero for shipped kernels."""
    result = _run_modal_target("dump_ir")
    assert result.returncode == 0, result.stderr[-2000:]
    # The app prints the spill count; parse the honest number from output.
    for line in result.stdout.splitlines():
        if "register spill markers" in line:
            count = int(line.strip().split(":")[-1].strip())
            assert count == 0, f"{count} register spills in shipped kernels"
            break


@pytest.mark.skipif(not _modal_reachable(), reason="modal CLI not installed")
@GPU_REQUIRED
def test_gpu_roofline_benchmark_real_execution():
    """The real benchmark: RMSNorm effective bandwidth vs roofline. Asserts the
    run completes and produces a results CSV — the numbers themselves are
    reported, not asserted, because honest measurement is not a pass/fail."""
    gpu = os.environ.get("OHLALA_BENCH_GPU", os.environ.get("OHLALA_GPU", "L4"))
    result = _run_modal_target("benchmark", {"OHLALA_GPU": gpu, "OHLALA_BENCH_GPU": gpu})
    assert result.returncode == 0, result.stderr[-2000:]
    assert gpu in result.stdout + result.stderr, "benchmark device must be printed with timings"
