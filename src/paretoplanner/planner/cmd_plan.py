"""``paretoplanner plan`` — the frontier, optionally computed from an environment in-process.

`plan` answers "which configuration wins, given the evidence I have". `--environment` extends that to "…given
the evidence I have **plus** a projection of this environment", by running the same simulator `simulate` runs
and merging the result with the store. The merge is by record id, so re-running is idempotent and a simulated
record can never shadow a measured one: on a duplicate id the measured record wins.

The gate is the point of the command: a recommendation built on any non-measured point is refused unless
`--allow-modelled` says so, and the refusal names how many points were modelled. That is asserted both ways in
the tests.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from paretoplanner.environments import Environment, load_environment
from paretoplanner.evidence import EvidenceRecord, EvidenceStatus, EvidenceStore
from paretoplanner.planner.cli_support import CliError, ExitCode
from paretoplanner.planner.core import PlannerConstraints, amdahl_ceiling, build_plan_dossier
from paretoplanner.planner.render import plot_frontier_svg, render_dossier_markdown
from paretoplanner.simulate.engine import simulate
from paretoplanner.workload import WorkloadSpec


def merge_records(
    stored: Sequence[EvidenceRecord], simulated: Sequence[EvidenceRecord]
) -> tuple[EvidenceRecord, ...]:
    """Merge two record sets by id, preferring the more trustworthy one.

    Args:
        stored: Records already in the evidence store (possibly measured).
        simulated: Records produced by the in-process simulation (always modelled).

    Returns:
        One record per id. On a collision the record whose provenance is higher in
        :class:`~paretoplanner.evidence.EvidenceStatus` wins, so a projection can never displace a measurement.
    """
    order = {status: index for index, status in enumerate(EvidenceStatus)}
    by_id: dict[str, EvidenceRecord] = {}
    for record in (*stored, *simulated):
        existing = by_id.get(record.id)
        if existing is None or order.get(record.provenance, -1) > order.get(existing.provenance, -1):
            by_id[record.id] = record
    return tuple(by_id.values())


def _point(point: Any) -> dict[str, Any]:
    """Project a frontier point into the dossier's published shape."""
    return {
        "record_id": point.record_id,
        "provenance": point.provenance,
        "bound": point.bound,
        "quality": round(point.quality, 4),
        "cost_usd_per_1m": round(point.cost_usd_per_1m, 4),
        "latency_p95_ms": round(point.latency_p95_ms, 2),
        "config": point.config,
    }


def build_document(
    *,
    workload_name: str,
    records: Sequence[EvidenceRecord],
    dossier: Any,
    amdahl: dict[str, Any] | None,
    environment_name: str | None,
) -> dict[str, Any]:
    """Assemble the dossier document that `--out`, `--plot` and `--render` all consume."""
    document: dict[str, Any] = {
        "workload": workload_name,
        "records_considered": len(records),
        "provenance_counts": dossier.provenance_counts,
        "measured_frontier": [_point(point) for point in dossier.measured_frontier],
        "modelled_frontier": [_point(point) for point in dossier.modelled_frontier],
        "unscored_record_ids": dossier.unscored,
        "dominated_count": len(dossier.dominated),
        "records_excluded": dossier.excluded,
        "recommendation": _point(dossier.recommendation) if dossier.recommendation else None,
        "recommendation_reason": dossier.recommendation_reason,
        "warnings": dossier.warnings,
        "config_diff": dossier.config_diff,
    }
    if amdahl:
        document["amdahl_ceiling"] = amdahl
    if environment_name:
        document["environment"] = environment_name
    return document


def run_plan(
    *,
    workload_path: str,
    evidence_path: str,
    environment_path: str | None = None,
    layer: str | None = None,
    constraints: PlannerConstraints | None = None,
    amdahl: dict[str, Any] | None = None,
    allow_modelled: bool = False,
    out_path: str | None = None,
    plot_path: str | None = None,
    render_path: str | None = None,
    workload_loader: Callable[[str], WorkloadSpec] = WorkloadSpec.from_yaml,
    store_factory: Callable[[str], EvidenceStore] = EvidenceStore,
    env_loader: Callable[[str], Environment] = load_environment,
    simulator: Callable[..., list[EvidenceRecord]] = simulate,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> ExitCode:
    """Compute the frontier, write whatever was asked for, and return an exit code.

    Args:
        workload_path: Workload YAML (validated even when the records come from a store).
        evidence_path: Evidence store.
        environment_path: Optional environment to simulate in-process and merge.
        layer: Only records at this evidence layer.
        constraints: Planner constraints (SLO bounds, budget).
        amdahl: Pre-computed Amdahl table, when the caller has one.
        allow_modelled: Permit a recommendation built on modelled points.
        out_path: Dossier JSON destination (stdout when omitted).
        plot_path: SVG destination.
        render_path: Markdown destination.
        workload_loader: Injected loader.
        store_factory: Injected store factory.
        env_loader: Injected environment loader.
        simulator: Injected simulator.
        stdout: Report stream, resolved at call time.
        stderr: Diagnostics stream, resolved at call time.

    Returns:
        ``OK``; ``USAGE`` for an unreadable workload/environment or an empty pool; ``GATE`` when a
        modelled-only recommendation was refused.

    Raises:
        CliError: Only for conditions the caller should surface differently (an unwritable path).
    """
    stream = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    try:
        workload_loader(workload_path)
    except Exception as exc:  # noqa: BLE001 - re-raised with a named reason
        raise CliError("invalid_workload", f"{workload_path}: {exc}") from exc

    store = store_factory(evidence_path)
    stored = store.filter(layer=layer) if layer else store.load_all()

    simulated: list[EvidenceRecord] = []
    environment_name: str | None = None
    if environment_path:
        try:
            environment = env_loader(environment_path)
        except Exception as exc:  # noqa: BLE001
            raise CliError("invalid_environment", f"{environment_path}: {exc}") from exc
        environment_name = getattr(environment, "name", environment_path)
        workload = workload_loader(workload_path)
        simulated = list(simulator(workload, environment))

    records = merge_records(stored, simulated)
    if not records:
        print(
            f"no records in {evidence_path}"
            + (f" and none produced by {environment_path}" if environment_path else "")
            + "; import some (see import-ohlala) or pass --environment",
            file=err,
        )
        return ExitCode.USAGE

    dossier = build_plan_dossier(
        list(records),
        workload_name=workload_path,
        constraints=constraints or PlannerConstraints(),
        allow_modelled=allow_modelled,
        amdahl=amdahl,
    )
    document = build_document(
        workload_name=workload_path,
        records=records,
        dossier=dossier,
        amdahl=amdahl,
        environment_name=environment_name,
    )

    rendered = json.dumps(document, indent=2)
    if out_path:
        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")
        print(f"dossier written: {destination}", file=stream)
    else:
        print(rendered, file=stream)

    if plot_path:
        written = plot_frontier_svg(document, plot_path)
        print(f"plot written: {written}", file=stream)
    if render_path:
        written = render_dossier_markdown(document, render_path)
        print(f"memo written: {written}", file=stream)

    modelled = len(document["modelled_frontier"])
    if dossier.recommendation is None and dossier.recommendation_reason:
        print(
            f"no recommendation: {dossier.recommendation_reason} ({modelled} modelled point(s) on the frontier)",
            file=err,
        )
        # A refused recommendation is the gate doing its job, so the exit code says so rather than "ok".
        if "allow_modelled" in (dossier.recommendation_reason or ""):
            return ExitCode.GATE
    return ExitCode.OK


def render_plan(argv: Any) -> ExitCode:
    """argparse adapter: unpack the namespace, build the constraints, call :func:`run_plan`."""
    amdahl: dict[str, Any] = {}
    if argv.amdahl_json:
        components = json.loads(Path(argv.amdahl_json).read_text(encoding="utf-8"))
        times = next(iter(components.values())) if isinstance(next(iter(components.values())), dict) else components
        amdahl = amdahl_ceiling(
            times,
            argv.amdahl_component or next(iter(times)),
            argv.amdahl_speedup or 2.0,
            measured_e2e_speedup=argv.amdahl_measured_e2e,
        )
    return run_plan(
        workload_path=argv.workload,
        evidence_path=argv.evidence,
        environment_path=argv.environment,
        layer=argv.layer,
        constraints=PlannerConstraints(
            ttft_p95_ms_max=argv.ttft_max,
            quality_min=argv.quality_min,
            budget_usd_per_1m_max=argv.budget,
        ),
        amdahl=amdahl or None,
        allow_modelled=argv.allow_modelled,
        out_path=argv.out,
        plot_path=argv.plot,
        render_path=argv.render,
    )


__all__ = ["build_document", "merge_records", "render_plan", "run_plan"]
