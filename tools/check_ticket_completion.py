#!/usr/bin/env python3
"""Fail when a PR claims to close a ticket whose own checklist is not ticked.

Why this exists: **#31 was closed with 0 of 6 acceptance boxes ticked** and four of the six were measurably false;
**#16 was delivered by a merged PR and stayed open with 0 of 7 ticked** until someone read it. A closing PR is a
claim about the world, and the ticket body is the only place the world is written down — so the claim is
checkable, and this is the check.

Scope: a PR body line `Closes #N` / `Fixes #N` / `Resolves #N`. Unticked boxes in that ticket's body are a
failure. `Part of #N` is exempt by design: partial work against a ticket is normal.

Usage::

    uv run python tools/check_ticket_completion.py --pr-body pr.md --titles tickets.json
    uv run python tools/check_ticket_completion.py --body-file pr.md --gh     # ask gh for the ticket bodies

Exit codes: ``0`` nothing claimed or all claimed tickets complete, ``1`` a closing claim with unticked boxes,
``2`` usage (an unreadable file, or gh unavailable while it was asked for).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

#: ``Closes #12`` / ``Fixes #12, #13`` / ``Resolves #12`` — the verbs GitHub treats as a closing claim.
CLOSING = re.compile(r"\b(?:close[sd]?|fix(?:es|ed)?|resolve[sd]?)\b[^\n#]*((?:#\d+[,\s]*)+)", re.IGNORECASE)

#: A markdown task list item: ``- [ ]`` or ``* [x]``.
CHECKBOX = re.compile(r"^\s*[-*]\s+\[(?P<mark>[ xX])\]\s+(?P<text>.+)$", re.MULTILINE)


@dataclass(frozen=True)
class TicketState:
    """The checkbox state of one ticket body.

    Attributes:
        number: Issue number.
        open_boxes: Unticked item texts.
        done_boxes: Ticked item texts.
    """

    number: int
    open_boxes: tuple[str, ...]
    done_boxes: tuple[str, ...]

    @property
    def has_checklist(self) -> bool:
        """Whether the ticket carries a task list at all."""
        return bool(self.open_boxes or self.done_boxes)

    @property
    def complete(self) -> bool:
        """Whether the claim is satisfied: no unticked box.

        A ticket with no checklist is vacuously complete — a bug report has no acceptance list, and demanding one
        would block every bug fix. The report distinguishes the two cases so nobody reads "complete" as "verified".
        """
        return not self.open_boxes

    def describe(self) -> str:
        """One-line rendering."""
        if not (self.open_boxes or self.done_boxes):
            return f"#{self.number}: no checklist (nothing to verify)"
        return (
            f"#{self.number}: {len(self.done_boxes)} ticked, {len(self.open_boxes)} open"
        )


def claimed_tickets(body: str) -> tuple[int, ...]:
    """Issue numbers a PR body claims to close, in order, without duplicates."""
    numbers: list[int] = []
    for match in CLOSING.finditer(body):
        numbers.extend(int(value) for value in re.findall(r"#(\d+)", match.group(1)))
    return tuple(dict.fromkeys(numbers))


def parse_ticket(number: int, body: str) -> TicketState:
    """Extract the checkbox state from a ticket body."""
    open_boxes, done_boxes = [], []
    for match in CHECKBOX.finditer(body):
        text = match.group("text").strip()[:80]
        (done_boxes if match.group("mark").lower() == "x" else open_boxes).append(text)
    return TicketState(number=number, open_boxes=tuple(open_boxes), done_boxes=tuple(done_boxes))


def load_titles(path: str) -> dict[int, TicketState]:
    """Read a ``{"1": {"body": "..."}}`` style JSON map of ticket bodies, for offline use."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    states: dict[int, TicketState] = {}
    for key, value in payload.items():
        body = value.get("body", "") if isinstance(value, dict) else str(value)
        states[int(key)] = parse_ticket(int(key), body)
    return states


def fetch_from_gh(numbers: tuple[int, ...]) -> dict[int, TicketState]:
    """Ask ``gh`` for each ticket body, failing closed when it cannot read one."""
    states: dict[int, TicketState] = {}
    for number in numbers:
        result = subprocess.run(
            ["gh", "issue", "view", str(number), "--json", "body"],
            capture_output=True, text=True, check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"could not read #{number}: {result.stderr.strip().splitlines()[:1]}")
        states[number] = parse_ticket(number, json.loads(result.stdout).get("body", ""))
    return states


def evaluate(body: str, tickets: dict[int, TicketState]) -> tuple[int, list[str]]:
    """Return the exit code and a readable report."""
    numbers = claimed_tickets(body)
    if not numbers:
        return 0, ["no closing claim in the PR body (nothing to verify)"]
    lines: list[str] = []
    failed = False
    for number in numbers:
        state = tickets.get(number)
        if state is None:
            lines.append(f"#{number}: unknown ticket (cannot verify)")
            failed = True
            continue
        lines.append(("ok   " if state.complete else "FAIL ") + state.describe())
        if not state.complete:
            failed = True
            lines.extend(f"       unticked: {item}" for item in state.open_boxes[:6])
    return (1 if failed else 0), lines


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--body-file", default=None, help="file holding the PR body")
    parser.add_argument("--body", default=None, help="PR body as an argument")
    parser.add_argument("--tickets", default=None, help="JSON map of ticket bodies (offline)")
    parser.add_argument("--gh", action="store_true", help="read the ticket bodies through gh")
    args = parser.parse_args(argv)

    body = args.body or (Path(args.body_file).read_text(encoding="utf-8") if args.body_file else "")
    if not body:
        print("usage: pass --body or --body-file", file=sys.stderr)
        return 2
    numbers = claimed_tickets(body)
    if args.tickets:
        tickets = load_titles(args.tickets)
    elif args.gh:
        try:
            tickets = fetch_from_gh(numbers)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        print("usage: pass --tickets <json> or --gh", file=sys.stderr)
        return 2
    code, lines = evaluate(body, tickets)
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
