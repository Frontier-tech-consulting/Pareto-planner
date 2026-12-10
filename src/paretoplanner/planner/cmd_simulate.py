"""``paretoplanner simulate`` — price a workload on an environment, and say what was skipped.

The reason this command exists next to ``plan``: ``plan`` answers "which configuration wins" from evidence
records it did not produce. ``simulate`` produces them and, crucially, **reports every candidate it dropped and
why**. A frontier with silent gaps is worse than no frontier — an operator cannot tell "this GPU is too slow"
from "arrival rate exceeds what the queue can absorb" without re-running the engine by hand.

Output has three parts, in this order:

1. **Candidates** — one line per node: evaluated, or skipped with the engine's own reason.
2. **Results** — one row per record: throughput, TTFT, ITL, cost per million tokens, provenance.
3. **Summary** — counts and the best point by throughput and by cost.

``--out`` writes the **dossier JSON**, the same artifact ``plan`` emits, so a downstream consumer has one
format and not two.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from paretoplanner.environments import Environment, load_environment
from paretoplanner.evidence import EvidenceRecord, EvidenceStore
from paretoplanner.planner.cli_support import CliError, ExitCode
from paretoplanner.planner.core import PlannerConstraints, build_plan_dossier
from paretoplanner.simulate.engine import SimulationOutcome, simulate_with_diagnostics
from paretoplanner.workload import WorkloadSpec


@dataclass(frozen=True)
class SimulatedRow:
    """One record, as the command displays it.

    Attributes:
        record_id: Deterministic id of the record.
        scope: What the record prices (``serving_e2e`` or a stage partition).
        tier: ``edge`` / ``cloud`` for a hybrid environment, empty when the environment is one tier.
        device: Device name the record was computed for.
        tok_s: Decode throughput per device, in tokens/s (``None`` when absent).
        ttft_ms: Time to first token, p50, in ms (``None`` when absent).
        itl_ms: Inter-token latency, p50, in ms (``None`` when absent).
        usd_per_1m: Cost per million output tokens, in USD (``None`` when absent).
        provenance: Trust tier of the record — ``modelled`` for anything this command produced.
        verdict: The record's own gate verdict, when it carries one.
    """

    record_id: str
    scope: str
    device: str
    tok_s: float | None
    ttft_ms: float | None
    itl_ms: float | None
    usd_per_1m: float | None
    provenance: str
    verdict: str
    tier: str = ""

    def as_dict(self) -> dict[str, Any]:
        """JSON form."""
        return {
            "record_id": self.record_id,
            "scope": self.scope,
            "device": self.device,
            "tok_s": self.tok_s,
            "ttft_p50_ms": self.ttft_ms,
            "itl_p50_ms": self.itl_ms,
            "usd_per_1m_tokens": self.usd_per_1m,
            "provenance": self.provenance,
            "verdict": self.verdict,
            "cascade_tier": self.tier,
        }


def _as_row(record: EvidenceRecord) -> SimulatedRow:
    """Project a record into the display row, tolerating absent metrics rather than inventing zeros."""
    metrics = record.metrics
    cost = record.cost
    usd: float | None = None
    if isinstance(cost, dict):
        usd = cost.get("usd_per_1m_tokens")
    elif cost is not None:
        # A record carries either a cloud (opex) or a sovereign (capex) cost model — read whichever is set,
        # never assume one and print a dash for a number that exists.
        for attribute in ("cloud_opex", "sovereign_capex"):
            model = getattr(cost, attribute, None)
            value = getattr(model, "usd_per_1m_tokens", None)
            if value is not None:
                usd = value
                break
    return SimulatedRow(
        record_id=record.id,
        scope=str(record.scope),
        device=str(getattr(record.device, "name", "") or ""),
        tok_s=getattr(metrics, "tok_s_per_gpu", None),
        ttft_ms=getattr(metrics, "ttft_p50_ms", None),
        itl_ms=getattr(metrics, "itl_p50_ms", None),
        usd_per_1m=usd,
        provenance=str(record.provenance),
        verdict=str(getattr(getattr(record, "verdict", None), "gate", "") or ""),
        tier=str((record.config or {}).get("cascade_tier", "")),
    )


def render_report(
    outcome: SimulationOutcome,
    *,
    workload_name: str,
    environment_name: str,
    as_json: bool,
    stream: TextIO,
) -> None:
    """Write the three-part report.

    Args:
        outcome: Records plus per-candidate verdicts.
        workload_name: Name of the workload, for the header.
        environment_name: Name of the environment, for the header.
        as_json: Emit one JSON document instead of tables.
        stream: Where to write.
    """
    rows = [_as_row(record) for record in outcome.records]
    if as_json:
        print(
            json.dumps(
                {
                    "workload": workload_name,
                    "environment": environment_name,
                    "candidates": [
                        {
                            "target": candidate.target_key,
                            "backend": candidate.backend_key,
                            "quant": candidate.quant,
                            "evaluated": candidate.evaluated,
                            "reason": candidate.reason,
                            "tier": candidate.tier,
                        }
                        for candidate in outcome.candidates
                    ],
                    "results": [row.as_dict() for row in rows],
                    "summary": _summary(rows, outcome),
                },
                indent=2,
            ),
            file=stream,
        )
        return

    print(f"workload   {workload_name}", file=stream)
    print(f"environment {environment_name}", file=stream)
    print(f"\ncandidates ({len(outcome.candidates)}):", file=stream)
    if not outcome.candidates:
        print("  none — the environment declares no nodes", file=stream)
    for candidate in outcome.candidates:
        marker = "ok  " if candidate.evaluated else "skip"
        tier = f"[{candidate.tier}] " if candidate.tier else ""
        print(f"  [{marker}] {tier}{candidate.describe()}", file=stream)

    print(f"\nresults ({len(rows)}):", file=stream)
    if rows:
        show_tier = any(row.tier for row in rows)
        tier_head = f" {'tier':<6}" if show_tier else ""
        header = (
            f"  {'device':<26} {'tok/s/dev':>10} {'ttft_ms':>9} {'itl_ms':>8} {'usd/1M':>11}"
            f"  {'provenance':<14}{tier_head} scope"
        )
        print(header, file=stream)
        for row in rows:
            tier_cell = f" {row.tier:<6}" if show_tier else ""
            print(
                f"  {row.device[:26]:<26} {_fmt(row.tok_s, 1):>10} {_fmt(row.ttft_ms, 1):>9} "
                f"{_fmt(row.itl_ms, 2):>8} {_fmt(row.usd_per_1m, 3):>11}  {row.provenance:<14}"
                f"{tier_cell} {row.scope}",
                file=stream,
            )
    summary = _summary(rows, outcome)
    partitions = summary["partitions"]
    tail = f", {partitions} stage partition(s)" if partitions else ""
    print(
        f"\nsummary: {summary['evaluated']} evaluated, {summary['skipped']} skipped{tail}",
        file=stream,
    )
    if summary["best_throughput"]:
        print(f"  fastest  {summary['best_throughput']['device']} at "
              f"{summary['best_throughput']['tok_s']} tok/s per device", file=stream)
    if summary["cheapest"]:
        priced_note = (
            f" (cheapest of {len(rows) - summary['unpriced']} priced; "
            f"{summary['unpriced']} unpriced)" if summary["unpriced"] else ""
        )
        print(f"  cheapest {summary['cheapest']['device']} at "
              f"{summary['cheapest']['usd_per_1m_tokens']:.3f} USD/1M{priced_note}", file=stream)
    if summary["skipped"]:
        print("  every skipped candidate names its reason above; a gap with no reason is a bug",
              file=stream)


def _fmt(value: float | None, digits: int) -> str:
    """Format a possibly-absent number without printing a misleading zero."""
    return "-" if value is None else f"{value:.{digits}f}"


def _summary(rows: Sequence[SimulatedRow], outcome: SimulationOutcome) -> dict[str, Any]:
    """Counts and the best point by throughput and by cost."""
    scored = [row for row in rows if row.tok_s is not None]
    priced = [row for row in rows if row.usd_per_1m is not None]
    return {
        "evaluated": sum(1 for candidate in outcome.candidates if candidate.evaluated),
        "skipped": len(outcome.skipped),
        "records": len(rows),
        "partitions": sum(1 for row in rows if "partition" in row.scope or "stage" in row.scope),
        # Per-device rates: a phone fleet's aggregate capacity is not what a row reports, and calling one
        # handset "the fastest" without saying so is how a per-device number gets read as a fleet number.
        "best_throughput": (
            max(scored, key=lambda row: row.tok_s).as_dict() if scored else None
        ),
        "cheapest": min(priced, key=lambda row: row.usd_per_1m).as_dict() if priced else None,
        "unpriced": len(rows) - len(priced),
    }


def _point(point: Any) -> dict[str, Any]:
    """Project a frontier point for the dossier.

    Spelled out rather than ``as_dict()``: the dossier field names are a published contract, and the point is a
    dataclass without one. ``plan`` uses the same shape, so both commands write the same artifact.
    """
    return {
        "record_id": point.record_id,
        "provenance": point.provenance,
        "bound": point.bound,
        "quality": round(point.quality, 4),
        "cost_usd_per_1m": round(point.cost_usd_per_1m, 4),
        "latency_p95_ms": round(point.latency_p95_ms, 2),
        "config": point.config,
    }


def run_simulate(
    *,
    workload_path: str,
    environment_path: str,
    evidence_path: str | None = None,
    out_path: str | None = None,
    allow_modelled: bool = False,
    as_json: bool = False,
    workload_loader: Callable[[str], WorkloadSpec] = WorkloadSpec.from_yaml,
    env_loader: Callable[[str], Environment] = load_environment,
    store_factory: Callable[[str], EvidenceStore] = EvidenceStore,
    simulator: Callable[..., SimulationOutcome] = simulate_with_diagnostics,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> ExitCode:
    """Run the simulation, print the report, optionally write the dossier.

    Args:
        workload_path: Workload YAML.
        environment_path: Environment YAML.
        evidence_path: Optional evidence store for calibration records.
        out_path: Optional dossier JSON destination.
        allow_modelled: Permit a recommendation built on modelled points.
        as_json: Emit JSON instead of tables.
        workload_loader: Workload loader (injected for tests).
        env_loader: Environment loader (injected).
        store_factory: Evidence store factory (injected).
        simulator: Simulation entry point (injected).
        stdout: Report stream (resolved at call time).
        stderr: Diagnostics stream (resolved at call time).

    Returns:
        ``OK`` when at least one candidate was evaluated, ``INFEASIBLE`` when every candidate was skipped —
        with the reasons printed, because "nothing is feasible here" is an answer that needs an explanation.

    Raises:
        CliError: ``invalid_workload`` or ``invalid_environment`` when a file cannot be read.
    """
    stream = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    try:
        workload = workload_loader(workload_path)
    except Exception as exc:  # noqa: BLE001 - re-raised with a named reason
        raise CliError("invalid_workload", f"{workload_path}: {exc}") from exc
    try:
        environment = env_loader(environment_path)
    except Exception as exc:  # noqa: BLE001
        raise CliError("invalid_environment", f"{environment_path}: {exc}") from exc

    calibration: tuple[EvidenceRecord, ...] = ()
    if evidence_path:
        store = store_factory(evidence_path)
        calibration = tuple(store.load_all())

    outcome = simulator(workload, environment, calibration_records=calibration)
    render_report(
        outcome,
        workload_name=workload.name,
        environment_name=getattr(environment, "name", environment_path),
        as_json=as_json,
        stream=stream,
    )

    if out_path:
        dossier = build_plan_dossier(
            list(outcome.records),
            workload_name=workload.name,
            constraints=PlannerConstraints(),
            allow_modelled=allow_modelled,
        )
        payload = {
            "workload": workload.name,
            "environment": getattr(environment, "name", environment_path),
            "records_considered": len(outcome.records),
            "provenance_counts": dossier.provenance_counts,
            "measured_frontier": [_point(point) for point in dossier.measured_frontier],
            "modelled_frontier": [_point(point) for point in dossier.modelled_frontier],
            "unscored_record_ids": dossier.unscored,
            "dominated_count": len(dossier.dominated),
            "records_excluded": dossier.excluded,
            "recommendation": _point(dossier.recommendation) if dossier.recommendation else None,
            "recommendation_reason": dossier.recommendation_reason,
            "warnings": dossier.warnings,
        }
        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"dossier written: {destination}", file=stream)
        if dossier.recommendation is None and dossier.recommendation_reason:
            print(f"no recommendation: {dossier.recommendation_reason}", file=stream)

    # "Nothing priced" is about candidates, not records: a tier can emit a partition record while every
    # candidate was skipped, and reporting OK for that would claim success with no priced hardware.
    if not any(candidate.evaluated for candidate in outcome.candidates):
        print("no candidate was feasible: every reason is listed above", file=err)
        return ExitCode.INFEASIBLE
    return ExitCode.OK


def render_simulate(argv: Any) -> ExitCode:
    """argparse adapter."""
    return run_simulate(
        workload_path=argv.workload,
        environment_path=argv.environment,
        evidence_path=argv.evidence,
        out_path=argv.out,
        allow_modelled=argv.allow_modelled,
        as_json=argv.json,
    )


__all__ = ["SimulatedRow", "render_report", "render_simulate", "run_simulate"]
