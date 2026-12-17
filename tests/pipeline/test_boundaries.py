"""Gate ``G-ir-boundaries``: vendor-branch, import-boundary, and placement isolation — Spec 16 §5."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest
from tools.check_no_vendor_branches import GUARDED_TREES, scan_tree

from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.unit

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "paretoplanner.simulate",
        "paretoplanner.planner",
        "paretoplanner.deploy",
        "paretoplanner.edge",
        "paretoplanner.runtime",
    }
)
_PLACEMENT_PREFIXES: tuple[str, ...] = ("partition", "place_", "schedule_")


def test_no_vendor_branch_or_placement(tmp_path: Path) -> None:
    """G-ir-boundaries: pipeline/ is guarded by check_no_vendor_branches and holds no placement."""
    assert set(GUARDED_TREES) == {
        "src/paretoplanner/simulate",
        "src/paretoplanner/planner",
        "src/paretoplanner/pipeline",
    }
    assert scan_tree(REPO_ROOT) == []

    # Verify the CLI scanner also passes and catches a planted vendor leak inside pipeline/.
    clean = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "check_no_vendor_branches.py"), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert clean.returncode == 0, clean.stdout or clean.stderr

    leak_dir = tmp_path / "src" / "paretoplanner" / "pipeline"
    leak_dir.mkdir(parents=True)
    (leak_dir / "leaked.py").write_text(
        "def pick_backend(target):\n"
        "    if target == 'nvidia':\n"
        "        return 'cuda'\n"
        "    return 'cpu'\n",
        encoding="utf-8",
    )
    caught = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "check_no_vendor_branches.py"),
            "--root",
            str(tmp_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert caught.returncode == 1
    assert "nvidia" in caught.stdout

    # AST check: pipeline/ never imports placement/runtime/deploy/planner modules or defines
    # placement helpers (`partition*`, `place_*`, `schedule_*`).
    pipeline_dir = REPO_ROOT / "src" / "paretoplanner" / "pipeline"
    for py_file in sorted(pipeline_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in _FORBIDDEN_IMPORTS:
                        assert not alias.name.startswith(forbidden), (
                            f"{py_file.name}:{node.lineno} imports forbidden module {alias.name!r}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                for forbidden in _FORBIDDEN_IMPORTS:
                    assert not node.module.startswith(forbidden), (
                        f"{py_file.name}:{node.lineno} imports forbidden module {node.module!r}"
                    )
            elif isinstance(node, ast.FunctionDef) and node.name.startswith(_PLACEMENT_PREFIXES):
                raise AssertionError(
                    f"{py_file.name}:{node.lineno} defines placement function {node.name!r}"
                )

    # simulate/partition.py remains untouched relative to origin/main (when present in git).
    has_origin = subprocess.run(
        ["git", "rev-parse", "--verify", "origin/main"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if has_origin.returncode == 0:
        diff = subprocess.run(
            ["git", "diff", "origin/main", "--", "src/paretoplanner/simulate/partition.py"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert diff.returncode == 0
        assert diff.stdout.strip() == "", "simulate/partition.py must stay unchanged for Spec 16"
