"""The G-honesty gate must fail when it checks nothing.

A gate whose fixture list can go missing and still print ``pass`` is a gate in
name only; a routine rename would hide every regression behind a green check.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_gate() -> Any:
    path = PROJECT_ROOT / "tools" / "check_provenance_honesty.py"
    spec = importlib.util.spec_from_file_location("check_provenance_honesty", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gate_passes_on_the_committed_examples():
    assert _load_gate().main() == 0


def test_gate_fails_when_every_fixture_is_missing(monkeypatch):
    gate = _load_gate()
    monkeypatch.setattr(gate, "WORKLOAD_ENV_PAIRS", (("nope.yaml", "nope-env.yaml"),))
    assert gate.main() == 1
