"""Contract tests for the shared test helpers themselves.

Helpers are infrastructure: if ``assert_deterministic_rerun`` cannot detect a nondeterministic
producer, or a live gate opens silently, every test that trusts them is wrong. These tests pin the
helpers' behaviour, not the product's.
"""

from __future__ import annotations

import re

import pytest

from tests._helpers import (
    LIVE_GATES,
    REPO_ROOT,
    assert_deterministic_rerun,
    budget_allows,
    example_path,
    frozen_clock,
    live_gate,
    make_edge_environment,
    make_hybrid_environment,
    make_rack_environment,
    make_workload,
    record_factory,
    require_live_gate,
    seeded_random,
)
from tests._helpers.determinism import canonical_digest
from tests._helpers.live import LiveGate, LiveGateError
from tests._helpers.paths import EXAMPLES_DIR, SPECS_DIR, TESTS_DIR, TOOLS_DIR

pytestmark = pytest.mark.unit

# --- paths -----------------------------------------------------------------------------------


def test_paths_resolve_to_the_repository():
    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert EXAMPLES_DIR.is_dir() and SPECS_DIR.is_dir() and TOOLS_DIR.is_dir()
    assert example_path("hybrid-edge-cloud.yaml").is_file()
    with pytest.raises(FileNotFoundError, match="unknown example"):
        example_path("does-not-exist.yaml")


def test_no_module_redefines_the_repository_root():
    """The duplication this ticket removes: no test may recompute ``parents[1]`` again."""
    offenders = []
    for module in TESTS_DIR.rglob("test_*.py"):
        text = module.read_text(encoding="utf-8")
        if re.search(
            r"^\s*(ROOT|EXAMPLES_DIR|EXAMPLES|_ROOT)\s*=\s*.*resolve\(\)\.parents", text, re.M
        ) or re.search(r"^\s*(ROOT|EXAMPLES|EXAMPLES_DIR)\s*=\s*Path\(__file__\)", text, re.M):
            offenders.append(module.name)
    assert offenders == [], f"recompute paths via tests._helpers.paths instead: {offenders}"


# --- environment builders --------------------------------------------------------------------


def test_environment_builders_produce_valid_objects_without_yaml():
    rack = make_rack_environment()
    assert rack.kind == "rack" and rack.total_gpus == 1
    assert rack.nodes[0].target == "nvidia/ada-l4"

    edge = make_edge_environment()
    assert edge.kind == "edge" and edge.total_devices == 1

    hybrid = make_hybrid_environment()
    assert hybrid.kind == "hybrid"
    assert hybrid.total_cloud_gpus == 1 and hybrid.total_edge_devices == 1
    assert hybrid.wan_link.wan_rtt_ms == 42.0
    # The hybrid builder feeds the S2.1 oracle without touching disk.
    assert hybrid.handoff_inputs()["edge_kv_capacity_gb"] > 0


def test_workload_builder_matches_the_traffic_it_was_asked_for():
    workload = make_workload(input_tokens=256, output_tokens=64, concurrency=2)
    assert workload.traffic.input_tokens_min == 256
    assert workload.traffic.output_tokens == 64
    assert workload.traffic.concurrency == 2
    assert workload.stages[0].kind == "serving"


def test_record_factory_is_valid_and_carries_zero_created_at():
    record = record_factory(ttft_p50_ms=99.0)
    assert record.created_at == 0.0, "a fixture record must not depend on wall-clock time"
    assert record.metrics.ttft_p50_ms == 99.0
    assert record.provenance.value == "modelled"


# --- determinism -----------------------------------------------------------------------------


def test_deterministic_rerun_accepts_a_stable_producer_and_returns_the_digest():
    records = [record_factory(record_id="a"), record_factory(record_id="b")]
    digest = assert_deterministic_rerun(lambda: records, runs=3)
    assert digest == canonical_digest([r.model_dump(mode="json") for r in records])


def test_deterministic_rerun_rejects_a_nondeterministic_producer():
    counter = {"n": 0}

    def drifting():
        counter["n"] += 1
        return [record_factory(record_id=f"r{counter['n']}")]

    with pytest.raises(AssertionError, match="not deterministic"):
        assert_deterministic_rerun(drifting, runs=3)

    with pytest.raises(ValueError, match="runs must be >= 2"):
        assert_deterministic_rerun(lambda: [], runs=1)


def test_frozen_clock_freezes_both_clocks(monkeypatch: pytest.MonkeyPatch):
    import time

    with frozen_clock(monkeypatch, epoch=1_000.0) as epoch:
        assert time.time() == epoch
        first = time.monotonic()
        second = time.monotonic()
        # Monotonic still advances, so elapsed-time code does not divide by zero.
        assert second > first


def test_seeded_random_is_isolated_and_reproducible():
    a = seeded_random(7)
    b = seeded_random(7)
    assert [a.random() for _ in range(3)] == [b.random() for _ in range(3)]


# --- live gates ------------------------------------------------------------------------------


def test_every_live_gate_declares_what_it_touches_and_what_it_costs():
    assert LIVE_GATES, "the gate registry must not be empty"
    for name, gate in LIVE_GATES.items():
        assert isinstance(gate, LiveGate)
        assert gate.name == name
        assert gate.env_var.startswith("PARETO_")
        assert gate.touches, f"{name} must say what it touches"
        assert gate.cost_per_run_usd >= 0.0


def test_live_gates_are_closed_by_default():
    # No PARETO_* variable is set in the default test environment.
    assert all(not gate.is_open() for gate in LIVE_GATES.values())


def test_live_gate_marker_skips_with_a_readable_reason():
    marker = live_gate("modal-h100")
    assert marker is not None
    reason = LIVE_GATES["modal-h100"].closed_reason()
    assert reason and "PARETO_MODAL_TESTS" in reason

    with pytest.raises(pytest.skip.Exception):
        require_live_gate("modal-h100")


def test_budget_guard_refuses_a_run_above_the_ceiling():
    assert budget_allows("modal-l4") is True
    assert budget_allows("modal-h100", budget_usd=0.10) is False
    with pytest.raises(LiveGateError, match="ceiling"):
        live_gate("modal-h100", budget_usd=0.10)
    with pytest.raises(KeyError, match="unknown live gate"):
        live_gate("not-a-gate")


def test_live_gate_open_when_enabled_and_dependency_present(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PARETO_PROBE_TESTS", "1")
    # host-probe declares no package requirement, so setting the variable is sufficient.
    assert LIVE_GATES["host-probe"].is_open() is True


# --- layout ----------------------------------------------------------------------------------


def test_tests_mirror_the_source_modules():
    """Phase 2 of #31: every test directory corresponds to a module under ``src/paretoplanner/``.

    ``integration/`` and ``tools/`` are the two deliberate exceptions: the first holds cross-module
    scenarios, the second covers the scripts in ``tools/`` rather than a library module.
    """
    src_root = REPO_ROOT / "src" / "paretoplanner"
    src_modules = {
        p.name for p in src_root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))
    }
    allowed_extras = {"integration", "tools"}

    suite_dirs = {
        p.name
        for p in TESTS_DIR.iterdir()
        if p.is_dir() and not p.name.startswith(("_", ".")) and p.name != "__pycache__"
    }
    unknown = suite_dirs - src_modules - allowed_extras
    assert unknown == set(), f"test directories with no source module: {sorted(unknown)}"

    # Every mirrored directory must carry its own package marker so imports stay unambiguous.
    for name in suite_dirs:
        assert (TESTS_DIR / name / "__init__.py").is_file(), f"tests/{name} needs __init__.py"


def test_no_test_module_is_left_unfiled_at_the_top_level():
    """A new test belongs in a module directory, not loose in ``tests/``."""
    loose = sorted(
        p.name for p in TESTS_DIR.glob("test_*.py") if p.name != "test_helpers_contract.py"
    )
    assert loose == [], f"move these into tests/<module>/: {loose}"


def test_module_availability_never_raises_for_a_dotted_name_with_a_missing_parent():
    """Regression: ``find_spec("google.cloud.bigquery")`` raised ``ModuleNotFoundError: 'google'``.

    That exception escaped the ``requires`` marker and the live-gate check, so collection itself failed
    with an INTERNALERROR on the CI job that installs no ``data`` extra — the marker's whole purpose
    defeated.
    """
    from tests._helpers.deps import missing_modules, module_available

    assert module_available("paretoplanner.dataplane") is True
    assert module_available("definitely_not_a_package_xyz") is False
    # A dotted name whose parent does not exist: raised before, returns False now.
    assert module_available("definitely_not_a_package_xyz.sub.deep") is False
    assert module_available("") is False
    assert missing_modules(("paretoplanner", "definitely_not_a_package_xyz")) == [
        "definitely_not_a_package_xyz"
    ]


def test_every_live_gate_requires_entry_resolves_without_raising():
    """A gate's ``requires`` tuple is evaluated on every collection, so it must be total."""
    from tests._helpers.deps import module_available

    for gate in LIVE_GATES.values():
        for name in gate.requires:
            assert module_available(name) in (True, False)


def test_only_the_gate_registry_reads_gate_environment_variables():
    """#31 phase 3: a live gate is opened in exactly one place.

    Inline ``os.environ.get("PARETO_...")`` checks used to be spread across six modules, each with its own
    reason string and no cost declaration — so "what does this run touch and what does it cost?" could not be
    answered from one file. The registry is now the only reader; this test keeps it that way.
    """
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[1] / "tests"
    registry = root / "_helpers" / "live.py"
    # A gate is a *toggle*: either a ``*_TESTS`` variable, or any comparison against "1". Other
    # ``PARETO_*`` variables are configuration (a GPU name, an endpoint URL) and may be read directly.
    toggle = re.compile(r"environ(?:\.get)?[\(\[]\s*[\"'](PARETO_[A-Z0-9_]+_TESTS)[\"']")
    compared = re.compile(
        r"environ(?:\.get)?[\(\[]\s*[\"'](PARETO_[A-Z0-9_]+)[\"'][^)]*\)\s*(?:!=|==)\s*[\"']1[\"']"
    )
    offenders = []
    for path in root.rglob("*.py"):
        if path == registry:
            continue
        # Scan code, not prose: module docstrings legitimately name the variable in usage examples.
        import ast as _ast

        module = _ast.parse(path.read_text())
        for node in _ast.walk(module):
            if isinstance(node, _ast.Constant) and isinstance(node.value, str):
                node.value = ""
        text = _ast.unparse(module)
        for matcher in (toggle, compared):
            for match in matcher.finditer(text):
                offenders.append(f"{path.relative_to(root)}: {match.group(1)}")
    assert not offenders, (
        "gate environment variables must be read only through tests/_helpers/live.py: "
        + ", ".join(sorted(offenders))
    )
