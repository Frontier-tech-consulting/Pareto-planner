#!/usr/bin/env python3
"""Commit ↔ ticket gate: every commit in a range must name an open ticket, conventionally.

Why this exists
---------------
A private repository on a plan without branch protection cannot be protected server-side (GitHub returns
``403 Upgrade to GitHub Pro``), so "push to main" had nothing stopping it and did: eleven commits landed
without a PR or a review on 2026-12-08. This checker is the enforcement that travels with the clone: the
pre-push hook calls it, and CI calls it too, so a clone that never installed the hook still fails.

What it checks, per commit in ``base..head``:

1. **Conventional prefix** — ``feat|fix|docs|test|refactor|chore|perf|build|ci|style|revert`` with an
   optional scope. A commit that does not say what kind of change it is cannot be triaged later.
2. **A ticket reference** — ``Refs: #12``, ``Closes #12``, `Fixes #12`` or a bare ``#12`` in the body.
3. **The ticket exists and is open** — shipping to a closed ticket is a process bug, not a detail. The
   lookup goes through ``gh`` unless a ``--tickets`` file is supplied (which is how the tests run offline).

Merge commits are skipped: a merge *is* the PR path.

Usage::

    uv run python tools/check_commit_tickets.py                     # merge-base(origin/main)..HEAD
    uv run python tools/check_commit_tickets.py --base origin/main  # explicit base
    uv run python tools/check_commit_tickets.py --tickets tickets.json --json
    uv run python tools/check_commit_tickets.py --base 6eaf543 --allow-closed   # audit merged history

Exit codes: ``0`` every commit passes, ``1`` violations, ``2`` usage error (bad ref, empty range).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Commit types this repository accepts (Conventional Commits, restricted to the ones we use).
CONVENTIONAL_TYPES: tuple[str, ...] = (
    "feat",
    "fix",
    "docs",
    "test",
    "refactor",
    "perf",
    "build",
    "ci",
    "chore",
    "style",
    "revert",
)

#: ``feat(scope): subject`` / ``fix!: subject``
SUBJECT_PATTERN = re.compile(
    r"^(?P<type>" + "|".join(CONVENTIONAL_TYPES) + r")(?:\((?P<scope>[a-z0-9._/-]+)\))?!?: (?P<subject>\S.*)$"
)

#: ``Refs: #12``, ``Closes #12``, ``refs #12,#13`` — anywhere in the message body.
TICKET_PATTERN = re.compile(
    r"\b(?:refs?|closes?|fix(?:es)?)\s*:?\s*((?:#\d+[,\s]*)+)", re.IGNORECASE
)

#: A bare ``#12`` mention still counts: it is explicit, and demanding a keyword only invites fake ones.
#: A bare ``#12`` counts, but not a hex colour (``#000``), a URL anchor (``…#12``) or a cross-repo
#: reference (``other/repo#12``) or a leading-zero numeric (``#000``) — those would attribute
#: work to a ticket nobody named.
BARE_TICKET_PATTERN = re.compile(r"(?<![\w/#-])#([1-9]\d*)\b")


@dataclass(frozen=True)
class TicketState:
    """What the lookup learned about one ticket, including *why* it could not be read.

    Attributes:
        state: ``OPEN``, ``CLOSED`` or ``UNKNOWN``.
        detail: The lookup's own error when it is ``UNKNOWN``, so a CI failure that is really a permissions
            problem does not masquerade as "this ticket does not exist".
    """

    state: str
    detail: str = ""


@dataclass(frozen=True)
class Commit:
    """One commit in the range, as the checker sees it.

    Attributes:
        sha: Full hash.
        subject: First line of the message.
        body: The rest of the message.
        parents: Parent hashes (two or more means a merge).
    """

    sha: str
    subject: str
    body: str
    parents: tuple[str, ...]

    @property
    def is_merge(self) -> bool:
        """Whether this commit is a merge (the PR path, exempt from the checks)."""
        return len(self.parents) > 1

    @property
    def short(self) -> str:
        """Seven-character hash for messages."""
        return self.sha[:7]

    def tickets(self) -> tuple[int, ...]:
        """Ticket numbers named anywhere in the message, in order, without duplicates."""
        found: list[int] = []
        for match in TICKET_PATTERN.finditer(f"{self.subject}\n{self.body}"):
            found.extend(int(number) for number in re.findall(r"#(\d+)", match.group(1)))
        if not found:
            found = [int(number) for number in BARE_TICKET_PATTERN.findall(f"{self.subject}\n{self.body}")]
        return tuple(dict.fromkeys(found))


@dataclass
class Violation:
    """One reason a commit was refused.

    Attributes:
        sha: The offending commit.
        reason: ``bad_subject``, ``no_ticket``, ``unknown_ticket`` or ``closed_ticket``.
        detail: Human-readable specifics.
    """

    sha: str
    reason: str
    detail: str

    def describe(self) -> str:
        """One-line rendering for a terminal."""
        return f"{self.sha[:7]}  {self.reason:<15} {self.detail}"


@dataclass
class Report:
    """The checker's answer for a whole range.

    Attributes:
        base: Base ref/commit the range started at.
        head: Head ref/commit the range ended at.
        checked: Commits that were examined (merges excluded).
        skipped_merges: Merge commits that were exempted.
        violations: Everything that failed.
        tolerated_closures: Commits whose ticket is closed and which ``--allow-closed`` waived, so an audit
            can show exactly what it passed over instead of silently succeeding.
    """

    base: str
    head: str
    checked: tuple[Commit, ...] = ()
    skipped_merges: int = 0
    violations: list[Violation] = field(default_factory=list)
    tolerated_closures: list[Violation] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether every commit passed."""
        return not self.violations

    def as_dict(self) -> dict[str, Any]:
        """JSON-serialisable form (used by CI and by the hook's ``--json`` mode)."""
        return {
            "base": self.base,
            "head": self.head,
            "checked": len(self.checked),
            "skipped_merges": self.skipped_merges,
            "ok": self.ok,
            "violations": [violation.__dict__ for violation in self.violations],
            "tolerated_closures": [item.__dict__ for item in self.tolerated_closures],
        }


class GitError(RuntimeError):
    """Raised when git cannot answer (missing ref, not a repository, corrupt object)."""


class EmptyRangeError(GitError):
    """Raised when ``base..head`` contains no commits — the *only* condition ``--allow-empty`` excuses."""


def _git(*args: str, cwd: Path | None = None) -> str:
    """Run a git command and return stdout, raising a named error when it fails."""
    result = subprocess.run(
        ["git", *args], cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed: {result.stderr.strip().splitlines()[:1]}")
    return result.stdout


def commits_in_range(base: str, head: str, *, cwd: Path | None = None) -> list[Commit]:
    """Read every commit in ``base..head`` with its parents.

    Raises:
        GitError: When either ref is unknown or the range is empty.
    """
    raw = _git(
        "log", "--format=%H%x00%P%x00%s%x00%b%x1e", f"{base}..{head}", cwd=cwd
    )
    commits: list[Commit] = []
    for record in raw.split("\x1e"):
        record = record.strip("\n")
        if not record:
            continue
        sha, parents, subject, body = record.split("\x00", 3)
        commits.append(
            Commit(
                sha=sha.strip(),
                subject=subject.strip(),
                body=body.strip(),
                parents=tuple(parents.split()),
            )
        )
    if not commits:
        raise EmptyRangeError(f"empty range {base}..{head}: nothing to check")
    return commits


def load_tickets(path: Path) -> dict[int, str]:
    """Read a ``[{"number": 12, "state": "OPEN"}, ...]`` JSON file into ``{number: state}``."""
    payload = json.loads(path.read_text())
    if not isinstance(payload, list):
        raise ValueError(f"{path}: expected a JSON list of issues")
    tickets: dict[int, str] = {}
    for entry in payload:
        number = int(entry["number"])
        if "state" not in entry:
            raise ValueError(f"{path}: ticket #{number} has no 'state' (refusing to assume OPEN)")
        state = str(entry["state"]).upper()
        if state not in ("OPEN", "CLOSED"):
            raise ValueError(f"{path}: ticket #{number} has state {state!r}, expected OPEN or CLOSED")
        tickets[number] = state
    return tickets


def fetch_tickets(numbers: set[int], *, cwd: Path | None = None) -> dict[int, TicketState]:
    """Look tickets up through ``gh``.

    Returns:
        ``{number: TicketState}``. A lookup that fails for a reason other than "no such issue" carries that
        reason in ``detail`` — a 403 from a workflow token without ``issues: read`` must not be reported as
        "the ticket does not exist", which sends the reader hunting for the wrong problem.
    """
    resolved: dict[int, TicketState] = {}
    for number in sorted(numbers):
        try:
            result = subprocess.run(
                ["gh", "issue", "view", str(number), "--json", "state"],
                capture_output=True,
                text=True,
                check=False,
                cwd=str(cwd) if cwd else None,
            )
        except OSError as exc:  # gh not on PATH, or not executable
            resolved[number] = TicketState("UNKNOWN", f"could not run gh: {exc}")
            continue
        if result.returncode != 0:
            message = (result.stderr or result.stdout).strip().splitlines()
            first = message[0] if message else f"gh exited {result.returncode}"
            hint = ""
            if "403" in first or "Forbidden" in first or "not accessible" in first:
                hint = " (grant `issues: read` to the workflow token)"
            resolved[number] = TicketState("UNKNOWN", f"could not read #{number}: {first}{hint}")
            continue
        try:
            state = json.loads(result.stdout).get("state", "UNKNOWN").upper()
        except json.JSONDecodeError:
            state = "UNKNOWN"
        resolved[number] = TicketState(state, "" if state != "UNKNOWN" else "gh returned no state")
    return resolved


def check_commits(
    commits: list[Commit],
    *,
    tickets: dict[int, str | TicketState],
    base: str = "",
    head: str = "",
    allow_closed: bool = False,
) -> Report:
    """Apply the three rules to every non-merge commit.

    Args:
        commits: Commits in the range (merges are skipped internally).
        tickets: ``{number: state}`` for the tickets that were resolved.
        base: Recorded on the report.
        head: Recorded on the report.
        allow_closed: Tolerate a **closed** ticket as a note. For auditing merged history, where the commit
            that closed the ticket necessarily names a now-closed one. An unknown ticket is still a
            violation: the flag excuses closure, not fabrication.

    Returns:
        A :class:`Report`; ``report.ok`` is ``True`` when nothing was refused.
    """
    report = Report(base=base, head=head)
    checked: list[Commit] = []
    for commit in commits:
        if commit.is_merge:
            report.skipped_merges += 1
            continue
        checked.append(commit)
        if not SUBJECT_PATTERN.match(commit.subject):
            report.violations.append(
                Violation(commit.sha, "bad_subject", f"{commit.subject!r} is not conventional")
            )
        numbers = commit.tickets()
        if not numbers:
            report.violations.append(
                Violation(commit.sha, "no_ticket", "no `Refs: #N` / `#N` in the message")
            )
            continue
        for number in numbers:
            entry = tickets.get(number)
            state = entry.state if isinstance(entry, TicketState) else (entry or "UNKNOWN")
            detail = entry.detail if isinstance(entry, TicketState) else ""
            if state == "UNKNOWN":
                report.violations.append(
                    Violation(commit.sha, "unknown_ticket", detail or f"#{number} does not exist")
                )
            elif state != "OPEN":
                violation = Violation(commit.sha, "closed_ticket", f"#{number} is {state.lower()}")
                if allow_closed:
                    report.tolerated_closures.append(violation)
                else:
                    report.violations.append(violation)
    report.checked = tuple(checked)
    return report


def is_merge_commit(sha: str, *, cwd: Path | None = None) -> bool:
    """Whether ``sha`` has two or more parents — the structural half of "main only accepts PR merges".

    Exposed as a function so the rule can be tested without a GitHub event: the CI guard's second half (an
    associated merged PR) needs the API, but "is this commit a merge at all" does not.
    """
    parents = _git("rev-list", "--no-walk", "--parents", "-1", sha, cwd=cwd).split()
    return len(parents) >= 3  # the first token is the commit itself


def main(argv: list[str] | None = None) -> int:
    """Run the checker as a command line tool."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="", help="base ref (default: merge-base with origin/main)")
    parser.add_argument("--head", default="HEAD", help="head ref (default: HEAD)")
    parser.add_argument("--tickets", type=Path, default=None, help="JSON file of issues (offline mode)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument(
        "--allow-closed",
        action="store_true",
        help="audit mode: tolerate a closed ticket (the commit that closed it names one); "
        "an unknown ticket is still a violation",
    )
    parser.add_argument("--allow-empty", action="store_true", help="tolerate an empty range")
    parser.add_argument("--repo", type=Path, default=None, help="repository to inspect (default: cwd)")
    parser.add_argument(
        "--require-merge",
        metavar="SHA",
        default=None,
        help="fail (exit 1) unless SHA is a merge commit; used by the CI main-branch guard",
    )
    args = parser.parse_args(argv)

    if args.require_merge is not None:
        try:
            merged = is_merge_commit(args.require_merge, cwd=args.repo)
        except GitError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if not merged:
            print(
                f"{args.require_merge} is not a merge commit: main only accepts PR merges",
                file=sys.stderr,
            )
            return 1
        if not args.base:
            print(f"{args.require_merge} is a merge commit")
            return 0

    base = args.base
    if not base:
        try:
            base = _git("merge-base", "origin/main", args.head, cwd=args.repo).strip()
        except GitError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    try:
        commits = commits_in_range(base, args.head, cwd=args.repo)
    except EmptyRangeError as exc:
        if args.allow_empty:
            empty = Report(base=base, head=args.head)
            print(json.dumps(empty.as_dict(), indent=2) if args.json else f"nothing to check ({exc})")
            return 0
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except GitError as exc:
        # A bad ref, a missing object or a corrupt repository must never be waved through.
        print(f"error: {exc}", file=sys.stderr)
        return 2

    numbers = {number for commit in commits if not commit.is_merge for number in commit.tickets()}
    if args.tickets is not None:
        known = load_tickets(args.tickets)
        tickets: dict[int, str | TicketState] = {
            number: known.get(number, TicketState("UNKNOWN", f"#{number} is not in {args.tickets}"))
            for number in numbers
        }
    else:
        tickets = fetch_tickets(numbers, cwd=args.repo)

    report = check_commits(
        commits, tickets=tickets, base=base, head=args.head, allow_closed=args.allow_closed
    )

    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        print(
            f"checked {len(report.checked)} commit(s) in {base[:12]}..{args.head}"
            f" ({report.skipped_merges} merge(s) skipped)"
        )
        for violation in report.violations:
            print(f"  {violation.describe()}")
        if report.tolerated_closures:
            print(f"  ({len(report.tolerated_closures)} closure(s) tolerated by --allow-closed)")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
