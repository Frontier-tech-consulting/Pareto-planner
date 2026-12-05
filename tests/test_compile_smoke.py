"""Tests for the compile smoke (`tools/compile_smoke.py`).

The smoke's contract is honesty: a target that cannot compile reports `skipped`
with a reason, never `compiled`; a target whose toolchain is present but fails
reports `error` and fails the run. These tests inject a fake `torch` so the
offline suite never depends on the host's accelerators.
"""

from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "compile_smoke", ROOT / "tools" / "compile_smoke.py"
)
compile_smoke = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(compile_smoke)


def _fake_torch(*, hip: bool = False, cuda_available: bool = True, compile_raises: bool = False):
    class _Module:
        def __init__(self, *args, **kwargs):  # noqa: ANN002, ANN003
            pass

        def __call__(self, *args, **kwargs):  # noqa: ANN002, ANN003
            return None

    class _NN:
        Module = _Module

    fake = types.SimpleNamespace()
    fake.nn = _NN
    fake.version = types.SimpleNamespace(hip="6.0" if hip else None)
    fake.__version__ = "2.6.0-fake"
    fake.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)
    fake.zeros = lambda *a, **k: object()

    def _compile(module):  # noqa: ANN001, ANN202
        if compile_raises:
            raise RuntimeError("codegen failed")
        return module

    fake.compile = _compile
    return fake


@pytest.fixture
def no_tokens(monkeypatch):
    monkeypatch.delenv("QAI_HUB_API_TOKEN", raising=False)
    monkeypatch.delenv("QUALCOMM_API_KEY", raising=False)


@pytest.fixture
def no_torch(monkeypatch):
    def _raise():
        raise ImportError("torch is not installed")

    monkeypatch.setattr(compile_smoke, "_import_torch", _raise)


def test_targets_are_the_three_platforms():
    assert set(compile_smoke.TARGETS) == {"cuda", "rocm", "qualcomm"}


def test_missing_torch_skips_and_never_claims_a_compile(no_torch, no_tokens):
    results = {r["target"]: r for r in compile_smoke.run(("cuda", "rocm", "qualcomm"), set())}
    assert results["cuda"]["status"] == "skipped"
    assert results["rocm"]["status"] == "skipped"
    assert results["qualcomm"]["status"] == "skipped"
    assert results["cuda"]["reason"] and results["qualcomm"]["reason"]


def test_cuda_compiles_on_a_cuda_host(monkeypatch, no_tokens):
    monkeypatch.setattr(compile_smoke, "_import_torch", lambda: _fake_torch())
    result = compile_smoke.compile_cuda()
    assert result["status"] == "compiled"
    assert result["runtime"] == "cuda"


def test_cuda_skips_on_a_rocm_build(monkeypatch, no_tokens):
    monkeypatch.setattr(compile_smoke, "_import_torch", lambda: _fake_torch(hip=True))
    result = compile_smoke.compile_cuda()
    assert result["status"] == "skipped"
    assert "ROCm build" in result["reason"]


def test_rocm_skips_without_a_hip_device(monkeypatch, no_tokens):
    monkeypatch.setattr(
        compile_smoke, "_import_torch", lambda: _fake_torch(hip=True, cuda_available=False)
    )
    result = compile_smoke.compile_rocm()
    assert result["status"] == "skipped"
    assert "no HIP device" in result["reason"]


def test_rocm_compiles_on_a_hip_host(monkeypatch, no_tokens):
    monkeypatch.setattr(compile_smoke, "_import_torch", lambda: _fake_torch(hip=True))
    assert compile_smoke.compile_rocm()["status"] == "compiled"


def test_a_compile_failure_is_an_error_not_a_skip(monkeypatch, no_tokens):
    monkeypatch.setattr(
        compile_smoke, "_import_torch", lambda: _fake_torch(compile_raises=True)
    )
    result = compile_smoke.compile_cuda()
    assert result["status"] == "error"


def test_a_required_target_that_skips_fails(no_torch, no_tokens):
    results = compile_smoke.run(("cuda",), {"cuda"})
    assert results[0]["status"] == "skipped"
    assert results[0]["required"] is True
    assert compile_smoke.failed(results) == results


def test_an_error_fails_even_when_not_required(monkeypatch, no_tokens):
    monkeypatch.setattr(
        compile_smoke, "_import_torch", lambda: _fake_torch(compile_raises=True)
    )
    results = compile_smoke.run(("cuda",), set())
    assert results[0]["status"] == "error"
    assert compile_smoke.failed(results) == results


def test_main_returns_nonzero_when_a_required_target_skips(no_torch, no_tokens):
    assert compile_smoke.main(["--target", "qualcomm", "--require", "qualcomm"]) == 1


def test_main_returns_nonzero_on_a_compile_error(monkeypatch, no_tokens):
    monkeypatch.setattr(
        compile_smoke, "_import_torch", lambda: _fake_torch(compile_raises=True)
    )
    assert compile_smoke.main(["--target", "cuda"]) == 1


def test_main_returns_zero_when_everything_skips_and_nothing_is_required(no_torch, no_tokens):
    assert compile_smoke.main(["--target", "all", "--json"]) == 0


def test_json_output_shape(no_torch, no_tokens, capsys):
    compile_smoke.main(["--target", "qualcomm", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["compile"][0]["target"] == "qualcomm"
    assert data["compile"][0]["status"] == "skipped"
