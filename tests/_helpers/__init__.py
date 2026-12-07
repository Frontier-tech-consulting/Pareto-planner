"""Shared test helpers: canonical fixtures, deterministic utilities and live-infrastructure gates.

Nothing in here imports an optional dependency at module load. Extras declared in ``pyproject.toml``
(``edge``, ``deploy``, ``kernel-cuda``, ``modal``, ``probe-*``, ``kv-offload``) are probed lazily so
the bare ``pytest`` job keeps working with only ``dev`` installed.

Modules
-------
* :mod:`tests._helpers.paths` — repository, example, spec and docs paths, resolved once.
* :mod:`tests._helpers.environments` — builders for ``RackEnvironment``, ``EdgeEnvironment`` and
  ``HybridEnvironment`` so a test never re-reads YAML unless it is testing the loader.
* :mod:`tests._helpers.workloads` — workload builders and the shipped example workloads.
* :mod:`tests._helpers.records` — ``EvidenceRecord`` factory for calibration/planner inputs.
* :mod:`tests._helpers.determinism` — frozen clock, fixed seed, rerun-stability assertions.
* :mod:`tests._helpers.live` — the single live-infrastructure gate registry with budget guards.
"""

from __future__ import annotations

from tests._helpers.determinism import (
    assert_deterministic_rerun,
    frozen_clock,
    seeded_numpy,
    seeded_random,
)
from tests._helpers.environments import (
    example_environment,
    make_edge_environment,
    make_hybrid_environment,
    make_rack_environment,
)
from tests._helpers.live import (
    LIVE_GATES,
    LiveGate,
    LiveGateError,
    budget_allows,
    live_gate,
    open_gates,
    require_live_gate,
)
from tests._helpers.paths import (
    DOCS_DIR,
    EXAMPLES_DIR,
    REPO_ROOT,
    SPECS_DIR,
    TOOLS_DIR,
    example_path,
)
from tests._helpers.records import record_factory
from tests._helpers.workloads import example_workload, make_workload

__all__ = [
    "DOCS_DIR",
    "LIVE_GATES",
    "EXAMPLES_DIR",
    "REPO_ROOT",
    "SPECS_DIR",
    "TOOLS_DIR",
    "LiveGate",
    "LiveGateError",
    "assert_deterministic_rerun",
    "budget_allows",
    "example_environment",
    "example_path",
    "example_workload",
    "frozen_clock",
    "live_gate",
    "make_edge_environment",
    "make_hybrid_environment",
    "make_rack_environment",
    "make_workload",
    "open_gates",
    "record_factory",
    "require_live_gate",
    "seeded_numpy",
    "seeded_random",
]
