#!/usr/bin/env python3
"""Spec-index gate: the ladder index must match the specs on disk.

The index (`specs/README.md`) is only useful if it cannot drift from the specs it
describes, so this gate reads it and fails closed on any disagreement.

Checks
------
1. Every directory under ``specs/`` appears exactly once in the live-specs table,
   and every directory the table names exists.
2. Each live row links its own ``<dir>/SPEC.md``; each roadmap row uses the
   ``ROADMAP`` status and states what is explicitly not built.
3. The live-specs status is one of ``IMPLEMENTED`` / ``IMPLEMENTED (core)`` /
   ``IN PROGRESS``, and the ``SPEC.md`` header status agrees with the index row.
4. Every live spec has a gate table with at least one gate; the ``Gates`` cell
   count matches the table.
5. An ``IMPLEMENTED`` / ``IMPLEMENTED (core)`` spec's gate table has a ``Status``
   column and every gate is green; ``IMPLEMENTED (core)`` names a deferred scope
   in a heading.
6. Every live spec's decision-log link resolves inside its own directory, and ids
   are unique across both tables.

Usage::

    uv run python tools/check_spec_index.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "specs"

LIVE_STATUSES = {"IMPLEMENTED", "IMPLEMENTED (core)", "IN PROGRESS"}
ROADMAP_STATUS = "ROADMAP"
IMPLEMENTED_PREFIX = "IMPLEMENTED"
GREEN = "✅"
NOT_BUILT = "Explicitly not built:"
_DEFERRAL = re.compile(
    r"^#{1,6}\s+.*(out of scope|non-goals|deferred)", re.IGNORECASE | re.MULTILINE
)
_STATUS_TOKEN = re.compile(r"^(IMPLEMENTED \(core\)|IMPLEMENTED|IN PROGRESS|ROADMAP)(?=[\s—(]|$)")
_HEADER_STATUS = re.compile(r"\*\*Status:\*\*\s*(.+)")
_GATES = re.compile(r"^\s*(?:(\d+)\s*/\s*(\d+)|(\d+)\s+gates?)\s*(✅)?\s*$", re.IGNORECASE)
_LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def _is_separator(cells: list[str]) -> bool:
    return all(c and set(c) <= set("-: ") for c in cells)


def _all_tables(text: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    rows: list[list[str]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            rows.append([c.strip() for c in s.strip("|").split("|")])
        elif rows:
            tables.append(rows)
            rows = []
    if rows:
        tables.append(rows)
    return [[r for r in t if not _is_separator(r)] for t in tables]


def _table_under_heading(text: str, heading: str) -> list[list[str]] | None:
    lines = text.splitlines()
    idx = next((i for i, line in enumerate(lines) if line.strip() == heading), None)
    if idx is None:
        return None
    rows: list[list[str]] = []
    for line in lines[idx + 1 :]:
        if line.strip().startswith("## "):
            break
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            rows.append([c.strip() for c in s.strip("|").split("|")])
    rows = [r for r in rows if not _is_separator(r)]
    return rows or None


def _gate_table(spec_text: str, *, require_status: bool) -> list[list[str]] | None:
    """The acceptance-gate table: a table whose header has exactly the column
    ``Gate`` (and ``Status`` when required). Exact header cells, so a table headed
    ``Aggregate`` or ``Delegate`` cannot masquerade as the gate table."""
    for table in _all_tables(spec_text):
        if not table:
            continue
        header = [h.lower() for h in table[0]]
        if "gate" in header and (not require_status or "status" in header):
            return table
    return None


def _parse_gates(match: re.Match[str]) -> tuple[int | None, int]:
    """Return ``(passing, total)`` for a Gates cell; ``passing`` is None for
    the ``N gates`` form, which states a total but not a green count."""
    if match.group(1) is not None:
        return int(match.group(1)), int(match.group(2))
    return None, int(match.group(3))


def _is_green(cell: str) -> bool:
    """A gate is green only if its status cell leads with ✅ and carries no ❌.
    This rejects the masquerade ``❌ (needs ✅)`` while allowing ``✅ asserted by tests``."""
    cell = cell.strip()
    return cell.startswith(GREEN) and "❌" not in cell


def _link_target(cell: str) -> str | None:
    match = _LINK.search(cell)
    return match.group(1) if match else None


def _header_status(spec_text: str) -> str | None:
    match = _HEADER_STATUS.search(spec_text)
    if not match:
        return None
    token = _STATUS_TOKEN.match(match.group(1).strip())
    return token.group(1) if token else match.group(1).strip()


def _columns(
    header: list[str], required: tuple[str, ...], label: str, violations: list[str]
) -> dict[str, int] | None:
    lower = [h.lower() for h in header]
    index: dict[str, int] = {}
    for name in required:
        if name not in lower:
            violations.append(f"{label} table is missing a '{name}' column")
        else:
            index[name] = lower.index(name)
    return index if len(index) == len(required) else None


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def check(specs_dir: Path) -> list[str]:
    """Return the list of violations (empty means the index is consistent)."""
    violations: list[str] = []
    index_path = specs_dir / "README.md"
    if not index_path.is_file():
        return [f"missing index: {index_path}"]
    text = index_path.read_text(encoding="utf-8")

    live = _table_under_heading(text, "## Live specs")
    if not live or len(live) < 2:
        return ["the index has no '## Live specs' table"]
    live_cols = _columns(
        live[0], ("#", "spec", "status", "gates", "decision log"), "live-specs", violations
    )
    roadmap = _table_under_heading(text, "## Roadmap")
    if not roadmap or len(roadmap) < 2:
        violations.append("the index has no '## Roadmap' table")
        roadmap_cols = None
    else:
        roadmap_cols = _columns(
            roadmap[0], ("#", "status", "explicitly not built"), "roadmap", violations
        )
    if violations:
        return violations

    indexed_dirs: list[str] = []
    ids: list[str] = []
    assert live_cols is not None
    for row in live[1:]:
        if len(row) < len(live[0]):
            violations.append(f"short row in live-specs table: {row}")
            continue
        ids.append(row[live_cols["#"]])
        status = row[live_cols["status"]]
        target = _link_target(row[live_cols["spec"]])
        if target is None:
            violations.append(f"spec cell has no link: {row[live_cols['spec']]!r}")
            continue
        spec_dir = target.split("/")[0]
        indexed_dirs.append(spec_dir)

        if status not in LIVE_STATUSES:
            violations.append(f"{spec_dir}: status {status!r} is not a live-specs status")
        if target != f"{spec_dir}/SPEC.md":
            violations.append(f"{spec_dir}: spec link must be {spec_dir}/SPEC.md, got {target!r}")
            continue
        spec_md = specs_dir / target
        if not spec_md.is_file():
            violations.append(f"{spec_dir}: spec link does not resolve: {target}")
            continue

        spec_text = spec_md.read_text(encoding="utf-8")
        header_status = _header_status(spec_text)
        if header_status != status:
            violations.append(
                f"{spec_dir}: SPEC.md header status {header_status!r} != index status {status!r}"
            )

        implemented = status.startswith(IMPLEMENTED_PREFIX)
        table = _gate_table(spec_text, require_status=implemented)
        if not table:
            need = " with a Status column" if implemented else ""
            violations.append(f"{spec_dir}: no acceptance-gate table{need}")
            continue
        gate_rows = len(table) - 1
        if gate_rows < 1:
            violations.append(f"{spec_dir}: acceptance-gate table has no gates")
        if implemented:
            status_col = next(i for i, h in enumerate(table[0]) if h.lower() == "status")
            for gate_row in table[1:]:
                cell = gate_row[status_col] if len(gate_row) > status_col else ""
                if not _is_green(cell):
                    violations.append(
                        f"{spec_dir}: gate {gate_row[0]!r} is not green ({cell!r}) while status is {status!r}"
                    )
            if status == "IMPLEMENTED (core)" and not _DEFERRAL.search(spec_text):
                violations.append(f"{spec_dir}: IMPLEMENTED (core) but names no deferred scope")

        gates_cell = row[live_cols["gates"]]
        gate_match = _GATES.match(gates_cell)
        if not gate_match:
            violations.append(f"{spec_dir}: Gates cell is not 'N/M' or 'N gates': {gates_cell!r}")
        else:
            passing, total = _parse_gates(gate_match)
            if total != gate_rows:
                violations.append(
                    f"{spec_dir}: Gates cell says {total} but the gate table has {gate_rows} rows"
                )
            if (implemented or "✅" in gates_cell) and passing is not None and passing != total:
                violations.append(f"{spec_dir}: Gates cell claims {passing}/{total} green")

        decision_target = _link_target(row[live_cols["decision log"]])
        if decision_target is None:
            violations.append(f"{spec_dir}: decision-log cell has no link")
        elif not _inside(specs_dir / decision_target, specs_dir / spec_dir):
            violations.append(
                f"{spec_dir}: decision-log link is outside its own directory: {decision_target}"
            )
        elif not (specs_dir / decision_target).is_file():
            violations.append(f"{spec_dir}: decision-log link does not resolve: {decision_target}")

    if roadmap_cols is not None:
        for row in roadmap[1:]:
            if len(row) < len(roadmap[0]):
                violations.append(f"short row in roadmap table: {row}")
                continue
            ids.append(row[roadmap_cols["#"]])
            if row[roadmap_cols["status"]] != ROADMAP_STATUS:
                violations.append(
                    f"roadmap row {row[roadmap_cols['#']]!r} status must be {ROADMAP_STATUS!r}"
                )
            note = row[roadmap_cols["explicitly not built"]]
            if NOT_BUILT not in note or not note.split(NOT_BUILT, 1)[1].strip():
                violations.append(
                    f"roadmap row {row[roadmap_cols['#']]!r} does not state what is explicitly not built"
                )

    actual_dirs = sorted(p.name for p in specs_dir.iterdir() if p.is_dir())
    if sorted(indexed_dirs) != actual_dirs:
        missing = sorted(set(actual_dirs) - set(indexed_dirs))
        extra = sorted(set(indexed_dirs) - set(actual_dirs))
        if missing:
            violations.append(f"directories missing from the index: {missing}")
        if extra:
            violations.append(f"index names directories that do not exist: {extra}")
    duplicates = sorted({d for d in indexed_dirs if indexed_dirs.count(d) > 1})
    if duplicates:
        violations.append(f"directories listed more than once: {duplicates}")
    duplicate_ids = sorted({i for i in ids if ids.count(i) > 1})
    if duplicate_ids:
        violations.append(f"ids listed more than once: {duplicate_ids}")

    return violations


def main() -> int:
    violations = check(SPECS)
    if violations:
        print(
            json.dumps({"gate": "spec-index", "status": "fail", "violations": violations}, indent=2)
        )
        return 1
    print(json.dumps({"gate": "spec-index", "status": "pass"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
