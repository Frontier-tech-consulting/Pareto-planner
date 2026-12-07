"""Repository paths, resolved once.

Every test used to define its own ``ROOT = Path(__file__).resolve().parents[1]``. That is twenty
copies of the same expression, and it silently breaks if a test moves into a subdirectory. Import
from here instead.
"""

from __future__ import annotations

from pathlib import Path

#: Repository root (the directory that contains ``pyproject.toml``).
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
#: Shipped example environments and workloads.
EXAMPLES_DIR: Path = REPO_ROOT / "examples"
#: The spec ladder (``SPEC.md`` / ``DECISIONS.md`` / published artifacts).
SPECS_DIR: Path = REPO_ROOT / "specs"
#: Research notes and recorded results.
DOCS_DIR: Path = REPO_ROOT / "docs"
#: Probe and gate scripts.
TOOLS_DIR: Path = REPO_ROOT / "tools"
#: The test suite itself.
TESTS_DIR: Path = REPO_ROOT / "tests"


def example_path(name: str) -> Path:
    """Absolute path of a shipped example file.

    Args:
        name: File name inside ``examples/`` (for example ``"rack-quickscale-90gpu.yaml"``).

    Returns:
        The resolved path.

    Raises:
        FileNotFoundError: When the example does not exist, so a typo fails at the call site rather
            than as a confusing parse error later.
    """
    path = EXAMPLES_DIR / name
    if not path.is_file():
        available = sorted(p.name for p in EXAMPLES_DIR.glob("*.yaml"))
        raise FileNotFoundError(f"unknown example {name!r}; available: {available}")
    return path


__all__ = [
    "DOCS_DIR",
    "EXAMPLES_DIR",
    "REPO_ROOT",
    "SPECS_DIR",
    "TESTS_DIR",
    "TOOLS_DIR",
    "example_path",
]
