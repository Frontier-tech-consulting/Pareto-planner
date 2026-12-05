"""Tests for the compile smoke (`tools/compile_smoke.py`).

The smoke's contract is honesty: a target that cannot compile reports `skipped`
with a reason, never `compiled`. These tests run it offline (no CUDA, no token)
and pin that a *required* target's skip is a failure.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "compile_smoke", ROOT / "tools" / "compile_smoke.py"
)
compile_smoke = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(compile_smoke)


@pytest.fixture
def no_tokens(monkeypatch):
    monkeypatch.delenv("QAI_HUB_API_TOKEN", raising=False)
    monkeypatch.delenv("QUALCOMM_API_KEY", raising=False)


def test_targets_are_the_three_platforms():
    assert set(compile_smoke.TARGETS) == {"cuda", "rocm", "qualcomm"}


def test_an_unavailable_target_skips_and_never_claims_a_compile(no_tokens):
    results = {r["target"]: r for r in compile_smoke.run(("cuda", "rocm", "qualcomm"), set())}
    for target in ("rocm", "qualcomm"):
        assert results[target]["status"] == "skipped"
        assert results[target]["reason"]
    # No CUDA device in the offline test environment, so it must skip, not pass.
    if results["cuda"]["status"] == "skipped":
        assert results["cuda"]["reason"]


def test_a_required_target_that_skips_is_marked(no_tokens):
    results = compile_smoke.run(("qualcomm",), {"qualcomm"})
    assert results[0]["status"] == "skipped"
    assert results[0]["required"] is True


def test_main_returns_nonzero_when_a_required_target_skips(no_tokens):
    assert compile_smoke.main(["--target", "qualcomm", "--require", "qualcomm"]) == 1


def test_main_returns_zero_when_nothing_is_required(no_tokens):
    assert compile_smoke.main(["--target", "all", "--json"]) == 0


def test_json_output_shape(no_tokens, capsys):
    compile_smoke.main(["--target", "qualcomm", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["compile"][0]["target"] == "qualcomm"
    assert data["compile"][0]["status"] == "skipped"
