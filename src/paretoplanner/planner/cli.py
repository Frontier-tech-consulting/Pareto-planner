"""``paretoplanner`` CLI: workload in -> measured 3D frontier + deployable diff out.

Two commands:

* ``plan``  — compute the frontier from an evidence store and emit a dossier.
* ``import-ohlala`` — pull the ohlala-v1-model results into the evidence store,
  giving the planner its first real L0 records.

Both run offline; no GPU, no network. GPU work happens upstream (Modal) and
lands here as records.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..evidence import EvidenceStore
from ..workload import WorkloadSpec
from .core import (
    PlannerConstraints,
    amdahl_ceiling,
    compute_frontier,
    config_diff,
    excluded_records,
    recommend,
)


def _plan(args: argparse.Namespace) -> int:
    store = EvidenceStore(args.evidence)
    records = store.filter(layer=args.layer) if args.layer else store.load_all()
    if not records:
        print(f"no records in {args.evidence}; import some first (see import-ohlala)", file=sys.stderr)
        return 2

    constraints = PlannerConstraints(
        ttft_p95_ms_max=args.ttft_max,
        quality_min=args.quality_min,
        budget_usd_per_1m_max=args.budget,
    )

    frontier, dominated = compute_frontier(records)
    excluded = excluded_records(records)

    chosen = recommend(frontier, constraints)
    baseline = frontier[0] if frontier else None
    diff = config_diff({r.id: r for r in records}, chosen, baseline) if chosen else {"changed": {}}

    dossier = {
        "workload": args.workload,
        "records_considered": len(records),
        "records_excluded": excluded,
        "frontier": [
            {
                "record_id": p.record_id,
                "quality": round(p.quality, 4),
                "cost_usd_per_1m": round(p.cost_usd_per_1m, 4),
                "latency_p95_ms": round(p.latency_p95_ms, 2),
                "config": p.config,
            }
            for p in frontier
        ],
        "dominated_count": len(dominated),
        "recommendation": {
            "record_id": chosen.record_id,
            "quality": round(chosen.quality, 4),
            "cost_usd_per_1m": round(chosen.cost_usd_per_1m, 4),
            "latency_p95_ms": round(chosen.latency_p95_ms, 2),
        }
        if chosen
        else None,
        "config_diff": diff,
    }

    if args.amdahl_json:
        with open(args.amdahl_json, encoding="utf-8") as handle:
            components = json.load(handle)
        # Amdahl input format: {"component": times_dict} or flat dict of times
        if isinstance(next(iter(components.values())), dict):
            times = next(iter(components.values()))
        else:
            times = components
        dossier["amdahl_ceiling"] = amdahl_ceiling(
            times, args.amdahl_component or next(iter(times)), args.amdahl_speedup or 2.0
        )

    out = Path(args.out) if args.out else None
    rendered = json.dumps(dossier, indent=2)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        print(f"dossier written: {out}")
    else:
        print(rendered)
    return 0


def _import_ohlala(args: argparse.Namespace) -> int:
    from .ohlala_import import import_ohlala_results

    count = import_ohlala_results(args.source, args.out)
    print(f"imported {count} records into {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paretoplanner",
        description="ParetoPlanner: measured Quality-Cost-Latency co-design for LLM inference",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="compute the 3D Pareto frontier and emit a dossier")
    plan.add_argument("--workload", required=True, help="path to a WorkloadSpec YAML")
    plan.add_argument("--evidence", default="evidence.jsonl", help="EvidenceStore JSONL path")
    plan.add_argument("--layer", default=None, help="filter by layer (L0..L4, X1)")
    plan.add_argument("--ttft-max", type=float, default=None, help="SLO: max TTFT p95 (ms)")
    plan.add_argument("--quality-min", type=float, default=None, help="SLO: min quality score")
    plan.add_argument("--budget", type=float, default=None, help="SLO: max $/1M tokens")
    plan.add_argument("--amdahl-json", default=None, help="component-time breakdown JSON for the ceiling")
    plan.add_argument("--amdahl-component", default=None)
    plan.add_argument("--amdahl-speedup", type=float, default=None)
    plan.add_argument("--out", default=None, help="write the dossier JSON here instead of stdout")

    imp = sub.add_parser("import-ohlala", help="import ohlala-v1-model results as L0 evidence")
    imp.add_argument("--source", required=True, help="path to ohlala results dir or benchmark md")
    imp.add_argument("--out", default="evidence.jsonl")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "plan":
        # Validate the workload loads even though the frontier comes from records:
        # a typo'd workload file should fail loud before any planning happens.
        WorkloadSpec.from_yaml(args.workload)
        return _plan(args)
    if args.command == "import-ohlala":
        return _import_ohlala(args)
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
