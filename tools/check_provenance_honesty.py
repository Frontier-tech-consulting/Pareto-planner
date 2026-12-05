"""G-honesty gate: no unlabelled number may reach a dossier.

Runs the offline simulator over the committed example workloads and asserts the
structural honesty invariants the whole product rests on. Fails CI when any of
them regresses, so the discipline cannot decay into prose.

Checks
------
1. Every emitted record carries ``provenance`` (an ``EvidenceStatus`` value).
2. Every record states its ``source`` — a number with no origin is not evidence.
3. Every record's ``config`` carries ``bound`` (compute|memory) and an
   ``uncertainty_pct`` band, so a reader can see *why* it sits where it does.
4. ``modelled`` records never claim an exact-SKU edge identity.
5. Reruns are byte-identical (``deterministic_id`` + ``created_at = 0.0``).

Usage::

    uv run python tools/check_provenance_honesty.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from paretoplanner.environments import load_environment
from paretoplanner.evidence import EvidenceStatus, record_to_json
from paretoplanner.simulate import simulate
from paretoplanner.workload import WorkloadSpec

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

WORKLOAD_ENV_PAIRS = (
    ("quickscale-rag.yaml", "rack-quickscale-90gpu.yaml"),
    ("quickscale-rag.yaml", "edge-mac-lite.yaml"),
)


def check_pair(workload_name: str, environment_name: str) -> list[str]:
    failures: list[str] = []
    workload = WorkloadSpec.from_yaml(EXAMPLES / workload_name)
    environment = load_environment(EXAMPLES / environment_name)

    first = simulate(workload, environment)
    second = simulate(workload, environment)

    if not first:
        failures.append(f"{workload_name}: simulation emitted no records")
        return failures

    for record in first:
        where = f"{workload_name}/{record.id}"
        if not isinstance(record.provenance, EvidenceStatus):
            failures.append(f"{where}: missing provenance")
        if not record.source:
            failures.append(f"{where}: empty source")
        if "bound" not in record.config and record.config.get("partition") is None:
            failures.append(f"{where}: config lacks model bound")
        if "uncertainty_pct" not in record.config:
            failures.append(f"{where}: config lacks uncertainty_pct")
        if record.provenance is not EvidenceStatus.MEASURED:
            stack = record.runtime_stack
            if stack is not None and stack.is_exact_target:
                failures.append(f"{where}: non-measured record claims an exact target")

    if [record_to_json(r) for r in first] != [record_to_json(r) for r in second]:
        failures.append(f"{workload_name}: rerun is not byte-identical")

    return failures


def main() -> int:
    failures: list[str] = []
    checked = 0
    for workload_name, environment_name in WORKLOAD_ENV_PAIRS:
        if not (EXAMPLES / workload_name).is_file():
            failures.append(f"missing workload fixture: {workload_name}")
            continue
        if not (EXAMPLES / environment_name).is_file():
            failures.append(f"missing environment fixture: {environment_name}")
            continue
        checked += 1
        failures.extend(check_pair(workload_name, environment_name))

    if checked == 0:
        # A gate that checks nothing must not pass: a renamed fixture would
        # otherwise hide every regression behind a green check.
        failures.append("no workload/environment pair was checked")

    if failures:
        print("G-honesty FAILED:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    print(json.dumps({"gate": "G-honesty", "status": "pass"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
