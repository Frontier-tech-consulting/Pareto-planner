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
from typing import Any

from paretoplanner.evidence import EvidenceStore
from paretoplanner.planner.cli_support import CliError
from paretoplanner.planner.cmd_adapters import render_adapters
from paretoplanner.planner.cmd_backends import render_backends
from paretoplanner.planner.cmd_doctor import render_doctor
from paretoplanner.planner.cmd_simulate import render_simulate
from paretoplanner.planner.cmd_targets import render_targets
from paretoplanner.planner.core import PlannerConstraints, amdahl_ceiling, build_plan_dossier
from paretoplanner.workload import WorkloadSpec


def _plan(args: argparse.Namespace) -> int:
    store = EvidenceStore(args.evidence)
    records = store.filter(layer=args.layer) if args.layer else store.load_all()
    if not records:
        print(
            f"no records in {args.evidence}; import some first (see import-ohlala)", file=sys.stderr
        )
        return 2

    constraints = PlannerConstraints(
        ttft_p95_ms_max=args.ttft_max,
        quality_min=args.quality_min,
        budget_usd_per_1m_max=args.budget,
    )

    amdahl_table: dict = {}
    if args.amdahl_json:
        with open(args.amdahl_json, encoding="utf-8") as handle:
            components = json.load(handle)
        # Amdahl input format: {"component": times_dict} or flat dict of times
        if isinstance(next(iter(components.values())), dict):
            times = next(iter(components.values()))
        else:
            times = components
        amdahl_table = amdahl_ceiling(
            times,
            args.amdahl_component or next(iter(times)),
            args.amdahl_speedup or 2.0,
            measured_e2e_speedup=args.amdahl_measured_e2e,
        )

    dossier = build_plan_dossier(
        records,
        workload_name=args.workload,
        constraints=constraints,
        allow_modelled=args.allow_modelled,
        amdahl=amdahl_table or None,
    )

    def _point(p):
        return {
            "record_id": p.record_id,
            "provenance": p.provenance,
            "bound": p.bound,
            "quality": round(p.quality, 4),
            "cost_usd_per_1m": round(p.cost_usd_per_1m, 4),
            "latency_p95_ms": round(p.latency_p95_ms, 2),
            "config": p.config,
        }

    out_dossier = {
        "workload": args.workload,
        "records_considered": len(records),
        "provenance_counts": dossier.provenance_counts,
        "measured_frontier": [_point(p) for p in dossier.measured_frontier],
        "modelled_frontier": [_point(p) for p in dossier.modelled_frontier],
        "unscored_record_ids": dossier.unscored,
        "dominated_count": len(dossier.dominated),
        "records_excluded": dossier.excluded,
        "recommendation": _point(dossier.recommendation) if dossier.recommendation else None,
        "recommendation_reason": dossier.recommendation_reason,
        "warnings": dossier.warnings,
        "config_diff": dossier.config_diff,
    }
    if dossier.amdahl_ceiling:
        out_dossier["amdahl_ceiling"] = dossier.amdahl_ceiling

    out = Path(args.out) if args.out else None
    rendered = json.dumps(out_dossier, indent=2)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        print(f"dossier written: {out}")
        if dossier.recommendation_reason:
            print(f"no recommendation: {dossier.recommendation_reason}", file=sys.stderr)
    else:
        print(rendered)
    return 0


def _import_ohlala(args: argparse.Namespace) -> int:
    from paretoplanner.planner.ohlala_import import import_ohlala_results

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
    plan.add_argument(
        "--amdahl-json", default=None, help="component-time breakdown JSON for the ceiling"
    )
    plan.add_argument("--amdahl-component", default=None)
    plan.add_argument("--amdahl-speedup", type=float, default=None)
    plan.add_argument(
        "--amdahl-measured-e2e",
        type=float,
        default=None,
        help="measured end-to-end speedup to check against the Amdahl ceiling",
    )
    plan.add_argument(
        "--allow-modelled",
        action="store_true",
        help="recommend from the modelled frontier when no measured point exists",
    )
    plan.add_argument("--out", default=None, help="write the dossier JSON here instead of stdout")

    simulate = sub.add_parser(
        "simulate",
        help="price a workload on an environment, reporting every candidate that was skipped",
        description="Runs the simulator, then prints the candidates it evaluated and dropped, the results, "
        "and a summary. --out writes the same dossier JSON that `plan` writes.",
        epilog="example: paretoplanner simulate --workload w.yaml --environment env.yaml --out d.json",
    )
    simulate.add_argument("--workload", required=True, help="workload YAML")
    simulate.add_argument("--environment", required=True, help="environment YAML (rack, edge or hybrid)")
    simulate.add_argument("--evidence", default=None, help="evidence store used for calibration records")
    simulate.add_argument("--out", default=None, help="write the dossier JSON here")
    simulate.add_argument(
        "--allow-modelled",
        action="store_true",
        help="permit a recommendation built on modelled points",
    )
    simulate.add_argument("--json", action="store_true", help="machine-readable report")

    doctor = sub.add_parser(
        "doctor",
        help="check this installation and the registries it depends on",
        description="Python, optional extras, credentials, CLIs, git hooks, and target/backend coverage. "
        "Exit 0 all good, 5 a fatal check failed, 2 usage.",
        epilog="example: paretoplanner doctor --strict",
    )
    doctor.add_argument("--evidence", default=None, help="also check this evidence store")
    doctor.add_argument("--strict", action="store_true", help="treat warnings as failures")
    doctor.add_argument("--json", action="store_true", help="machine-readable report")

    # --- taxonomy commands: the point is that a reviewer can audit what the planner believes ---------
    targets = sub.add_parser(
        "targets",
        help="list hardware targets with their derived provenance",
        description="Every target the planner knows, with the trust tier derived from its own provenance.",
        epilog="example: paretoplanner targets --status measured --json",
    )
    targets.add_argument("--status", default=None, help="measured | vendor_claim | arch_ready | modelled | unverified")
    targets.add_argument("--isa", default=None, help="cuda | rocm | oneapi | sycl | metal | npu | vulkan | avx")
    targets.add_argument("--json", action="store_true", help="machine-readable output")

    backends = sub.add_parser(
        "backends",
        help="list backends, or verify one (target, backend, quant) triple",
        description="The backend matrix; with --target and --backend it resolves and prices that triple.",
        epilog="example: paretoplanner backends --target nvidia/ada-l4 --backend vllm --quant awq",
    )
    backends.add_argument("--isa", default=None, help="narrow the matrix to one instruction set")
    backends.add_argument("--target", default=None, help="target key, to verify a triple")
    backends.add_argument("--backend", default=None, help="backend key, to verify a triple")
    backends.add_argument("--quant", default=None, help="quantisation identifier (optional)")
    backends.add_argument("--intent", default="decode", help="stage to price: prefill | decode (default decode)")
    backends.add_argument("--json", action="store_true", help="machine-readable output")

    adapters = sub.add_parser(
        "adapters",
        help="list every registered seam by tier (kernel / data-plane / edge)",
        description="What the planner can delegate to, across every registry, and whether it is installed.",
        epilog="example: paretoplanner adapters --tier data-plane",
    )
    adapters.add_argument("--tier", default=None, help="kernel | data-plane | edge")
    adapters.add_argument("--json", action="store_true", help="machine-readable output")

    imp = sub.add_parser("import-ohlala", help="import ohlala-v1-model results as L0 evidence")
    imp.add_argument("--source", required=True, help="path to ohlala results dir or benchmark md")
    imp.add_argument("--out", default="evidence.jsonl")

    return parser


_RENDERERS: dict[str, Any] = {
    "simulate": render_simulate,
    "doctor": render_doctor,
    "targets": render_targets,
    "backends": render_backends,
    "adapters": render_adapters,
}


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
    renderer = _RENDERERS.get(args.command)
    if renderer is not None:
        try:
            return int(renderer(args))
        except CliError as err:
            # One place renders a failure, so every subcommand reports in the same shape:
            # a named reason on stderr and a documented exit code.
            print(f"{err.reason}: {err.detail}", file=sys.stderr)
            return int(err.exit_code)
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
