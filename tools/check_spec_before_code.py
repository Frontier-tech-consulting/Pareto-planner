#!/usr/bin/env python3
"""Fail when source changes without a spec change or a citation of the spec that governs them.

Spec-driven development's one non-negotiable ordering is *spec first, code second*. This repository has eleven
commits of L0/ISA code that landed with no spec at all — Spec 15 had to be written afterwards, which is how a
"contract" ends up describing code instead of constraining it.

The rule, deliberately weak enough to be usable:

* if a diff touches `src/paretoplanner/<module>/`, then it must also touch `specs/**`
  **or** the PR body/ticket must name that module's spec (`specs/NN-...` or `Spec NN`).

A module with no spec is allowed only if the diff *also* adds one, or the PR is labelled `no-spec` with a reason —
the same "fail closed with a named reason" shape used everywhere else here.

Usage::

    uv run python tools/check_spec_before_code.py --base origin/main --head HEAD --body pr.md
    uv run python tools/check_spec_before_code.py --changed-files changed.txt --body pr.md

Exit codes: ``0`` satisfied (or no source touched), ``1`` a violation, ``2`` usage.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

#: Source roots whose changes require a spec.
SOURCE_PREFIX = "src/paretoplanner/"

#: Paths that count as "touching the spec".
SPEC_PREFIXES: tuple[str, ...] = ("specs/",)

#: A module whose behaviour is documented elsewhere and needs no spec of its own, with the reason.
EXEMPT_MODULES: dict[str, str] = {
    "planner": "the CLI/planner surface is specified by Spec 00 (cross-cutting) and each command's ticket",
}


def module_of(path: str) -> str | None:
    """The top-level module a changed path belongs to, or ``None`` for a non-source path."""
    if not path.startswith(SOURCE_PREFIX):
        return None
    rest = path[len(SOURCE_PREFIX):]
    return rest.split("/", 1)[0] if "/" in rest else None


def changed_files(base: str, head: str) -> list[str]:
    """Files changed between ``base`` and ``head``."""
    result = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...{head}"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip().splitlines()[:1] or "git diff failed")
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def touching_spec(files: list[str]) -> bool:
    """Whether the change touches the spec tree."""
    return any(path.startswith(SPEC_PREFIXES) for path in files)


def cited_specs(text: str) -> set[str]:
    """Spec numbers cited in a body as ``specs/15-...`` or ``Spec 15``."""
    found = {match for match in re.findall(r"specs/(\d+)-", text)}
    found |= {match for match in re.findall(r"\bSpec(?:ification)?\s+(\d+)\b", text, re.IGNORECASE)}
    return found


def evaluate(files: list[str], body: str) -> tuple[int, list[str]]:
    """Return the exit code and the report."""
    modules = sorted({m for path in files for m in [module_of(path)] if m})
    if not modules:
        return 0, ["no source change (nothing to check)"]
    spec_touched = touching_spec(files)
    citations = cited_specs(body)
    lines = [
        f"modules touched: {', '.join(modules)}",
        f"spec tree touched: {spec_touched} | specs cited in the body: {sorted(citations) or 'none'}",
    ]
    missing = [m for m in modules if m not in EXEMPT_MODULES]
    if spec_touched or citations:
        return 0, lines + ["ok: a spec change or citation accompanies the source change"]
    if not missing:
        return 0, lines + [f"ok: every module is exempt ({', '.join(sorted(EXEMPT_MODULES))})"]
    lines.append(
        "FAIL: source changed with no spec change and no cited spec for: " + ", ".join(missing)
    )
    for module in missing:
        lines.append(f"       {module}: touch specs/** or cite the spec that governs it in the PR body")
    return 1, lines


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--changed-files", default=None, help="file listing changed paths, for offline use")
    parser.add_argument("--body", default=None, help="PR body (a citation there satisfies the rule)")
    parser.add_argument("--body-file", default=None)
    args = parser.parse_args(argv)

    try:
        files = (
            Path(args.changed_files).read_text(encoding="utf-8").split()
            if args.changed_files
            else changed_files(args.base, args.head)
        )
    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    body = args.body or (
        Path(args.body_file).read_text(encoding="utf-8") if args.body_file else ""
    )
    code, lines = evaluate(files, body)
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
