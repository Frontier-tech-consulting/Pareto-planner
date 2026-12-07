"""Shared pytest configuration: paths, tiers, and the fixtures the suite reuses.

This file replaces twenty copies of ``ROOT = Path(__file__).resolve().parents[1]`` and the six
module-level YAML reads. Everything here is deliberately cheap — no network, no GPU, no optional
import at collection time — so the bare ``pytest`` job stays under a second of setup.

Tiers (registered in ``pyproject.toml`` and enforced with ``--strict-markers``):

===============  =========================================================  ==============
marker           what it may touch                                          default
===============  =========================================================  ==============
``unit``         pure functions and Pydantic models, no I/O                  runs
``contract``     Protocol/ABC conformance, injected fakes                    runs
``integration``  in-process composition (loader -> oracle -> evidence)       runs
``golden``       pinned digests guarding byte-identical output               runs
``live``         real infrastructure, opened only via a gate in _helpers    skipped
``requires``     skip unless an optional dependency is installed             auto-skips
===============  =========================================================  ==============
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from typing import Any

import pytest

from tests._helpers.determinism import frozen_clock
from tests._helpers.environments import (
    example_environment,
    make_edge_environment,
    make_hybrid_environment,
    make_rack_environment,
)
from tests._helpers.live import LIVE_GATES, open_gates
from tests._helpers.paths import DOCS_DIR, EXAMPLES_DIR, REPO_ROOT, SPECS_DIR, TOOLS_DIR
from tests._helpers.workloads import make_workload

# ---------------------------------------------------------------------------------------------
# Tier registration (mirrors pyproject.toml; asserted in tests/_helpers self-checks)
# ---------------------------------------------------------------------------------------------

TIER_MARKERS: tuple[str, ...] = ("unit", "contract", "integration", "golden", "live")


def pytest_configure(config: pytest.Config) -> None:
    """Register the tier markers and a ``requires(name)`` marker for optional dependencies."""
    for tier in TIER_MARKERS:
        config.addinivalue_line("markers", f"{tier}: ParetoPlanner test tier '{tier}'.")
    config.addinivalue_line(
        "markers",
        "requires(*names): skip when an optional dependency from pyproject extras is absent.",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Auto-skip ``@pytest.mark.requires(...)`` when the named package is not installed.

    This keeps optional extras honest: a test may declare what it needs, and the bare CI job reports
    it as skipped with a reason instead of failing or silently passing.
    """
    for item in items:
        requires = item.get_closest_marker("requires")
        if requires is None:
            continue
        missing = [name for name in requires.args if importlib.util.find_spec(name) is None]
        if missing:
            item.add_marker(
                pytest.mark.skip(reason=f"optional dependency not installed: {missing}")
            )


def pytest_report_header(config: pytest.Config) -> list[str]:
    """One line naming the repository root and which live gates happen to be open."""
    gates = open_gates()
    status = f"open live gates: {list(gates)}" if gates else "all live gates closed (default)"
    return [f"ParetoPlanner root: {REPO_ROOT}", status]


# ---------------------------------------------------------------------------------------------
# Path fixtures
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def repo_root() -> Any:
    """Absolute repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def examples_dir() -> Any:
    """Directory holding the shipped example environments and workloads."""
    return EXAMPLES_DIR


@pytest.fixture(scope="session")
def specs_dir() -> Any:
    """The spec ladder directory."""
    return SPECS_DIR


@pytest.fixture(scope="session")
def docs_dir() -> Any:
    """Research notes and recorded results."""
    return DOCS_DIR


@pytest.fixture(scope="session")
def tools_dir() -> Any:
    """Probe and gate scripts."""
    return TOOLS_DIR


# ---------------------------------------------------------------------------------------------
# Domain fixtures: in-memory objects, not YAML reads
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def rack_environment() -> Any:
    """A single-node ``nvidia/ada-l4`` vLLM rack, built in memory."""
    return make_rack_environment()


@pytest.fixture
def multi_node_rack() -> Any:
    """A two-class rack (H100 prefill + L4 decode) so the partitioner has something to choose."""
    from paretoplanner.environments import RackNode

    return make_rack_environment(
        RackNode(target="nvidia/hopper-h100-sxm", count=1, gpus_per_node=8, tp_degree=4),
        RackNode(target="nvidia/ada-l4", count=4, gpus_per_node=1, tp_degree=1),
        name="test-rack-mixed",
    )


@pytest.fixture
def edge_environment() -> Any:
    """A single Apple M-series edge device, built in memory."""
    return make_edge_environment()


@pytest.fixture
def hybrid_environment() -> Any:
    """The canonical hybrid setup: Snapdragon edge -> WAN -> L4 cloud tier + dlt data plane."""
    return make_hybrid_environment()


@pytest.fixture
def workload() -> Any:
    """A 512-in / 128-out single-sequence workload on a preset model."""
    return make_workload()


@pytest.fixture(scope="session")
def example_hybrid_environment() -> Any:
    """The shipped hybrid example, loaded once per session (loader coverage lives in its own test)."""
    return example_environment("hybrid-edge-cloud.yaml")


@pytest.fixture(scope="session")
def example_rack_environment() -> Any:
    """The shipped 90-GPU heterogeneous rack, loaded once per session."""
    return example_environment("rack-quickscale-90gpu.yaml")


# ---------------------------------------------------------------------------------------------
# Determinism fixtures
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def frozen_time(monkeypatch: pytest.MonkeyPatch) -> Iterator[float]:
    """Freeze wall-clock and monotonic time for the duration of a test."""
    with frozen_clock(monkeypatch) as epoch:
        yield epoch


@pytest.fixture(autouse=True)
def _isolated_random() -> Iterator[None]:
    """Give every test a freshly seeded global RNG so ordering cannot leak between tests.

    ``random.random`` is a bound method of ``random._inst``, so patching the ``_inst`` attribute does
    nothing. The state is saved, seeded and restored instead.
    """
    import random

    state = random.getstate()
    random.seed(0)
    try:
        yield
    finally:
        random.setstate(state)


# ---------------------------------------------------------------------------------------------
# Live-gate introspection (used by the gate self-checks, not by product tests)
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def live_gates() -> dict[str, Any]:
    """The declared live-gate registry, for tests that assert its shape."""
    return dict(LIVE_GATES)
