"""Import-availability checks that never raise — the basis of the ``requires`` marker and live gates.

``importlib.util.find_spec("google.cloud.bigquery")`` raises ``ModuleNotFoundError: No module named
'google'`` when the parent package is absent, because resolving a dotted name imports the parents. A
skip-decorator that raises during collection takes the whole session down with an ``INTERNALERROR``, which
is exactly what happened in CI on the bare (no ``data`` extra) job: the intent was "skip when BigQuery is
not installed", the effect was "fail to collect anything".

Both the marker in ``tests/conftest.py`` and the live gates in ``tests/_helpers/live.py`` therefore go
through this module.
"""

from __future__ import annotations

import importlib.util


def module_available(name: str) -> bool:
    """Whether ``name`` can be imported, without importing it and without raising.

    Args:
        name: A module name, optionally dotted (``"google.cloud.bigquery"``).

    Returns:
        ``True`` when the module resolves; ``False`` for a missing module, a missing *parent* package, or
        an empty/invalid name.
    """
    if not name:
        return False
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def missing_modules(names: tuple[str, ...] | list[str]) -> list[str]:
    """The subset of ``names`` that is not importable, preserving order."""
    return [name for name in names if not module_available(name)]


__all__ = ["missing_modules", "module_available"]
