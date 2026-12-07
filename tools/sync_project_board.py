"""Sync the GitHub Projects v2 board from issue labels.

The labels are the source of truth; the project board is a mirror. That ordering
matters: a label moves with the issue through review, a pull request, and a
revert, while a project field does not. So this script never reads the board to
decide anything — it reads `status:*` labels and writes them to the board.

Idempotent: re-running adds only missing items and edits only changed statuses.
Safe to run in CI on a schedule or by hand after triaging.

Usage
-----
    gh auth refresh -h github.com -s project,read:project   # one time

    python tools/sync_project_board.py --dry-run
    python tools/sync_project_board.py

Requires the `project` scope on the `gh` token. That scope cannot be granted
non-interactively, which is why this is a script the owner runs rather than
something the agent can do on their behalf.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass

PROJECT_NUMBER = 10
OWNER = "Frontier-tech-consulting"
REPO = "Frontier-tech-consulting/Pareto-planner"

#: Board columns, in board order. These are the single-select option names.
COLUMNS = ("Backlog", "Current", "Test", "Completed")
#: Label suffix -> column. `status:backlog` -> Backlog.
DEFAULT_COLUMN = "Backlog"


@dataclass(frozen=True)
class SyncItem:
    number: int
    url: str
    column: str
    item_id: str | None = None
    current_column: str | None = None


def gh(*args: str) -> str:
    """Run a gh command, returning stdout. Raises with stderr on failure."""
    proc = subprocess.run(["gh", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        stderr = proc.stderr.strip()
        if "required scopes" in stderr:
            raise SystemExit(
                "The gh token cannot read projects. Grant the scope once, then re-run:\n"
                "    gh auth refresh -h github.com -s project,read:project\n"
                "(GitHub requires browser confirmation for this scope, so it cannot be "
                "granted by a script.)"
            )
        raise RuntimeError(f"gh {' '.join(args)} failed:\n{stderr}")
    return proc.stdout


def gh_json(*args: str) -> dict:
    return json.loads(gh(*args) or "{}")


def project_meta() -> tuple[str, str, str, dict[str, str]]:
    """Return (project_id, status_field_id, status_field_name, {option: option_id})."""
    project = gh_json("project", "view", str(PROJECT_NUMBER), "--owner", OWNER, "--format", "json")
    fields = gh_json(
        "project",
        "field-list",
        str(PROJECT_NUMBER),
        "--owner",
        OWNER,
        "--format",
        "json",
        "--limit",
        "50",
    )
    for field in fields.get("fields", []):
        if field.get("name") == "Status" and field.get("options"):
            options = {opt["name"]: opt["id"] for opt in field["options"]}
            return project["id"], field["id"], field["name"], options
    raise RuntimeError("project has no single-select 'Status' field")


def ensure_columns(
    project_id: str, field_name: str, options: dict[str, str], *, dry_run: bool
) -> dict[str, str]:
    """Ensure the four board columns exist as Status options, in order.

    A project created from the Kanban template ships Todo / In Progress / Done.
    Setting the full option list is the only supported way to rename them, and it
    clears existing assignments — which is fine, because every assignment is
    rewritten immediately afterwards from the labels.
    """
    missing = [c for c in COLUMNS if c not in options]
    if not missing:
        return options
    if dry_run:
        print(f"  would set Status options to {', '.join(COLUMNS)} (missing: {', '.join(missing)})")
        return options
    gh(
        "project",
        "field-edit",
        "--id",
        _status_field_id(project_id, field_name),
        "--name",
        field_name,
        "--single-select-options",
        ",".join(COLUMNS),
    )
    _, _, _, refreshed = project_meta()
    return refreshed


def _status_field_id(project_id: str, field_name: str) -> str:
    fields = gh_json(
        "project",
        "field-list",
        str(PROJECT_NUMBER),
        "--owner",
        OWNER,
        "--format",
        "json",
        "--limit",
        "50",
    )
    for field in fields.get("fields", []):
        if field.get("name") == field_name:
            return field["id"]
    raise RuntimeError(f"status field {field_name!r} disappeared during sync")


def issues() -> list[SyncItem]:
    raw = gh_json(
        "issue",
        "list",
        "--repo",
        REPO,
        "--state",
        "all",
        "--limit",
        "200",
        "--json",
        "number,url,labels,state",
    )
    items: list[SyncItem] = []
    for issue in raw if isinstance(raw, list) else raw.get("issues", []):
        names = [label["name"] for label in issue.get("labels", [])]
        column = next(
            (
                name.split(":", 1)[1].capitalize()
                for name in names
                if name.startswith("status:") and name.split(":", 1)[1].capitalize() in COLUMNS
            ),
            DEFAULT_COLUMN,
        )
        if issue.get("state") == "CLOSED":
            column = "Completed"
        items.append(SyncItem(number=issue["number"], url=issue["url"], column=column))
    return items


def existing_items() -> dict[str, SyncItem]:
    raw = gh_json(
        "project",
        "item-list",
        str(PROJECT_NUMBER),
        "--owner",
        OWNER,
        "--format",
        "json",
        "--limit",
        "200",
    )
    by_url: dict[str, SyncItem] = {}
    for item in raw.get("items", []):
        content = item.get("content") or {}
        url = content.get("url")
        if not url:
            continue
        status = (item.get("status") or item.get("Status") or "") or ""
        by_url[url] = SyncItem(
            number=content.get("number", 0),
            url=url,
            column="",
            item_id=item.get("id"),
            current_column=status or None,
        )
    return by_url


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the plan, change nothing")
    args = parser.parse_args()

    project_id, field_id, field_name, options = project_meta()
    print(f"project {OWNER}/{PROJECT_NUMBER} ({project_id}) status field {field_name!r}")

    options = ensure_columns(project_id, field_name, options, dry_run=args.dry_run)
    present = existing_items()
    wanted = issues()

    added = edited = unchanged = 0
    for item in wanted:
        existing = present.get(item.url)
        if existing is None:
            if args.dry_run:
                print(f"  + #{item.number} -> {item.column} (not on board)")
                added += 1
                continue
            created = gh_json(
                "project",
                "item-add",
                str(PROJECT_NUMBER),
                "--owner",
                OWNER,
                "--url",
                item.url,
                "--format",
                "json",
            )
            item = SyncItem(
                number=item.number, url=item.url, column=item.column, item_id=created.get("id")
            )
            added += 1
        else:
            if existing.current_column == item.column:
                unchanged += 1
                continue
            item = SyncItem(
                number=item.number,
                url=item.url,
                column=item.column,
                item_id=existing.item_id,
            )

        option_id = options.get(item.column)
        if option_id is None:
            print(f"  ! #{item.number}: no Status option named {item.column!r}", file=sys.stderr)
            continue
        if args.dry_run:
            print(f"  ~ #{item.number} {existing.current_column or '(none)'} -> {item.column}")
            edited += 1
            continue
        gh(
            "project",
            "item-edit",
            "--project-id",
            project_id,
            "--id",
            item.item_id or "",
            "--field-id",
            field_id,
            "--single-select-option-id",
            option_id,
        )
        edited += 1

    verb = "would add" if args.dry_run else "added"
    verb_edit = "would move" if args.dry_run else "moved"
    print(f"{verb} {added}, {verb_edit} {edited}, unchanged {unchanged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
