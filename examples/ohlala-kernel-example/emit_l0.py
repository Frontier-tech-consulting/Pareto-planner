#!/usr/bin/env python3
"""Emit and validate L0 kernel evidence from the ohlala-v1-model kernel work.

This is the only integration surface between a Triton kernel repository and
ParetoPlanner. There are two directions, and they are deliberately separate:

    kernel repo  --(make evidence)-->  l0_evidence.jsonl  --(this script)-->  EvidenceStore

The kernel side writes plain JSONL and never imports ``paretoplanner``. This side
owns validation and ingestion, so the kernels stay dependency-clean and the
schema stays in one place (``paretoplanner.evidence.l0_import``).

What this script will not do
---------------------------
It will not invent a row. If ``l0_evidence.jsonl`` is absent it tells you which
command produces it and exits non-zero. A kernel benchmark that was never run is
not evidence, and a placeholder with ``provenance="measured"`` would be worse
than no record at all.

Usage
-----
    # import a file produced upstream
    python examples/ohlala-kernel-example/emit_l0.py --jsonl results/l0_evidence.jsonl

    # or point at a results directory and let it find l0_evidence.jsonl
    python examples/ohlala-kernel-example/emit_l0.py --results results/

    # write the planner-side store next to it
    python examples/ohlala-kernel-example/emit_l0.py --jsonl ... --out evidence.jsonl

Exit codes
----------
0  rows imported and the G-evidence gate passed
1  rows imported but the gate failed (the detail names what is missing)
2  no input file: nothing to import, and no row was fabricated
3  the input could not be ingested (schema or parity error); nothing was written

With no ``--jsonl`` or ``--results``, the script looks in its own ``results/``
directory first, so a locally generated ``l0_evidence.jsonl`` is picked up
without arguments.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from paretoplanner.evidence import EvidenceStore, import_l0_jsonl, validate_l0_evidence_gate

DEFAULT_FILENAME = "l0_evidence.jsonl"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"

UPSTREAM_HINT = """\
No L0 evidence file found.

L0 rows are produced by the kernel repository, not by this example. In
`ohlala-v1-model`, run:

    make evidence                      # parity -> IR/PTX audit -> ncu -> bench
    # writes docs/results/l0_evidence.jsonl via infra/app.py::emit_evidence

Then point this script at it:

    python examples/ohlala-kernel-example/emit_l0.py \\
        --jsonl ../ohlala-v1-model/docs/results/l0_evidence.jsonl

Each line must satisfy `paretoplanner.evidence.l0_import.L0EvidenceRow`:
scope="kernel_l0", a discriminated metrics kind (rmsnorm | flash_attn), typed
L0Controls, verdict.gate="pass", and a unique (kernel, config_winner, shape) key.
"""


def _resolve_jsonl(jsonl: Path | None, results: Path | None) -> Path | None:
    if jsonl is not None:
        return jsonl if jsonl.is_file() else None
    directory = results if results is not None else DEFAULT_RESULTS_DIR
    candidate = directory / DEFAULT_FILENAME
    return candidate if candidate.is_file() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import ohlala L0 kernel evidence into a ParetoPlanner store.",
        epilog="Exit 2 means no input file: no row is ever fabricated.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--jsonl", type=Path, help=f"path to {DEFAULT_FILENAME}")
    source.add_argument(
        "--results",
        type=Path,
        default=None,
        help=f"results dir containing {DEFAULT_FILENAME} (default: this example's results/)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="planner EvidenceStore JSONL to append to (default: none, validate only)",
    )
    parser.add_argument(
        "--skip-failed",
        action="store_true",
        help="ingest passing rows and drop failing ones instead of aborting",
    )
    args = parser.parse_args(argv)

    path = _resolve_jsonl(args.jsonl, args.results)
    if path is None:
        print(UPSTREAM_HINT, file=sys.stderr)
        return 2

    # Ingest into a throwaway store first. The gate runs on the records, and the
    # caller's --out is only touched once the gate has passed: a failing row must
    # never reach the planner's store just because a write was requested.
    with tempfile.TemporaryDirectory() as scratch:
        staging = EvidenceStore(Path(scratch) / "staging.jsonl")
        try:
            records = import_l0_jsonl(path, staging, skip_failed=args.skip_failed)
        except Exception as exc:  # schema or parity failure: report, do not traceback
            print(f"ingest failed: {exc}", file=sys.stderr)
            return 3

    gate = validate_l0_evidence_gate(records)

    persisted = False
    if gate.passed and args.out is not None:
        out_store = EvidenceStore(args.out)
        for record in records:
            out_store.append(record)
        persisted = True

    summary = {
        "input": str(path),
        "imported": len(records),
        "kernels": sorted({record.config.get("kernel", "?") for record in records}),
        "gate": gate.name,
        "gate_passed": gate.passed,
        "store": str(args.out) if persisted else None,
    }
    print(json.dumps(summary, indent=2))
    if not gate.passed:
        print(f"G-evidence failed: {gate.detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
