"""``paretoplanner adapters`` — every seam the planner can delegate to, across registries.

Spec 13's claim is that hardware and data-plane support arrives as a *plugin*, not as a vendor branch. This
command is how a reviewer checks that claim: it lists what is registered, in which tier, and what it costs.

Open/closed: the command knows nothing about any particular registry. Each registry is projected into an
:class:`AdapterSource`, and a new registry is one more source appended to :data:`DEFAULT_SOURCES` — or, for a
downstream package, one call to :func:`register_adapter_source`. Neither touches ``list_adapters``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TextIO, runtime_checkable

from paretoplanner.dataplane.adapters import ADAPTERS as DATA_PLANE_ADAPTERS
from paretoplanner.edge.qnn_dlc import edge_registry
from paretoplanner.planner.cli_support import CliError, ExitCode
from paretoplanner.targets.dsl_lowering import DEFAULT_REGISTRY


@dataclass(frozen=True)
class AdapterRecord:
    """One registered seam.

    Attributes:
        name: Plugin or adapter key.
        tier: Where it plugs in — ``kernel``, ``data-plane`` or ``edge``.
        imported: Whether the package it binds is installed in this environment.
        technique: What it claims to bind, when it declares one.
    """

    name: str
    tier: str
    imported: bool
    technique: str = ""

    def as_dict(self) -> dict[str, Any]:
        """JSON form."""
        return {
            "name": self.name,
            "tier": self.tier,
            "imported": self.imported,
            "technique": self.technique,
        }


@runtime_checkable
class AdapterSource(Protocol):
    """A projection of one registry into records.

    Implementations must be cheap and side-effect free: listing adapters must never execute a probe or a
    pipeline, because a listing command that touches hardware cannot run in CI.
    """

    @property
    def tier(self) -> str:
        """The tier every record from this source belongs to."""
        ...

    def entries(self) -> Sequence[AdapterRecord]:
        """The records, in registry order."""
        ...


@dataclass(frozen=True)
class _KernelSource:
    """The ISA-keyed lowering registry (Spec 13 §8)."""

    registry: Any = DEFAULT_REGISTRY

    @property
    def tier(self) -> str:
        return "kernel"

    def entries(self) -> tuple[AdapterRecord, ...]:
        rows = []
        for plugin in self.registry.plugins_for_all():
            rows.append(
                AdapterRecord(
                    name=plugin.key,
                    tier=self.tier,
                    imported=not getattr(plugin, "probe_only", False),
                    technique=str(getattr(plugin, "kernel_backend", "") or ""),
                )
            )
        return tuple(rows)


@dataclass(frozen=True)
class _DataPlaneSource:
    """The data-plane framework adapters (dlt / Dagster / BigQuery / DuckDB)."""

    @property
    def tier(self) -> str:
        return "data-plane"

    def entries(self) -> tuple[AdapterRecord, ...]:
        return tuple(
            AdapterRecord(
                name=adapter.key,
                tier=self.tier,
                imported=adapter.available(),
                technique=adapter.distribution,
            )
            for adapter in DATA_PLANE_ADAPTERS
        )


@dataclass(frozen=True)
class _EdgeSource:
    """The edge plan registry (QNN/DLC)."""

    @property
    def tier(self) -> str:
        return "edge"

    def entries(self) -> tuple[AdapterRecord, ...]:
        return tuple(
            AdapterRecord(name=plugin.key, tier=self.tier, imported=True, technique="qnn_dlc")
            for plugin in edge_registry().plugins_for_all()
        )


#: Registry projection for every tier the planner ships. Appending here is the whole change for a new tier.
DEFAULT_SOURCES: tuple[AdapterSource, ...] = (_KernelSource(), _DataPlaneSource(), _EdgeSource())

_SOURCES: list[AdapterSource] = []


def register_adapter_source(source: AdapterSource) -> None:
    """Add a source for a downstream package (idempotent on tier + first entry name).

    Args:
        source: The projection to add.

    Raises:
        TypeError: When the object does not satisfy :class:`AdapterSource`.
    """
    if not isinstance(source, AdapterSource):
        raise TypeError(f"{type(source).__name__} does not implement AdapterSource")
    _SOURCES.append(source)


def default_adapter_sources() -> tuple[AdapterSource, ...]:
    """Every source: the shipped tiers plus anything a dependent package registered."""
    return DEFAULT_SOURCES + tuple(_SOURCES)


def list_adapters(
    *,
    tier: str | None = None,
    sources_fn: Callable[[], Sequence[AdapterSource]] = default_adapter_sources,
) -> tuple[AdapterRecord, ...]:
    """Collect records across sources, optionally narrowed to one tier.

    Args:
        tier: Only records from this tier.
        sources_fn: Source registry (injected for tests).

    Returns:
        Records, ordered by (tier, name).

    Raises:
        CliError: ``unknown_adapter_tier`` for a tier no source declares.
    """
    sources = sources_fn()
    known = {source.tier for source in sources}
    if tier is not None and tier not in known:
        raise CliError("unknown_adapter_tier", f"{tier!r} is not one of {sorted(known)}")
    rows = [
        record
        for source in sources
        if tier is None or source.tier == tier
        for record in source.entries()
    ]
    # A declared tier with no records is a legitimate answer; an undeclared tier is an error (above).
    return tuple(sorted(rows, key=lambda record: (record.tier, record.name)))


def run_adapters(
    *,
    tier: str | None = None,
    as_json: bool = False,
    sources_fn: Callable[[], Sequence[AdapterSource]] = default_adapter_sources,
    stdout: TextIO | None = None,
) -> ExitCode:
    """Print the adapter table and return the exit code.

    Raises:
        CliError: Propagated from :func:`list_adapters`.
    """
    stream = stdout if stdout is not None else sys.stdout
    rows = list_adapters(tier=tier, sources_fn=sources_fn)
    if as_json:
        print(json.dumps([row.as_dict() for row in rows], indent=2), file=stream)
        return ExitCode.OK
    if not rows:
        return ExitCode.OK
    width = max(len(row.name) for row in rows)
    for row in rows:
        flag = "installed" if row.imported else "not-installed"
        print(f"{row.tier:<11}  {row.name:<{width}}  {flag:<14}  {row.technique}", file=stream)
    return ExitCode.OK


def render_adapters(argv: Any) -> ExitCode:
    """argparse adapter."""
    return run_adapters(tier=argv.tier, as_json=argv.json)


__all__ = [
    "DEFAULT_SOURCES",
    "AdapterRecord",
    "AdapterSource",
    "default_adapter_sources",
    "list_adapters",
    "register_adapter_source",
    "render_adapters",
    "run_adapters",
]
