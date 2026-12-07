"""Tests for the spec-index gate (`tools/check_spec_index.py`).

The gate is what makes the index's acceptance criteria enforceable: every spec
directory appears once, an `IMPLEMENTED` spec has all gates green, and every
roadmap row states what is not built. These tests pin the gate's own behaviour
so a later edit to the index cannot quietly weaken it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from tests._helpers.paths import REPO_ROOT

ROOT = REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "check_spec_index", ROOT / "tools" / "check_spec_index.py"
)
check_spec_index = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(check_spec_index)


def _fixture(
    tmp_path: Path,
    *,
    status: str = "IMPLEMENTED",
    header_status: str | None = None,
    gate_marker: str = "✅",
    gate_rows: int = 1,
    deferral_heading: bool = True,
    deferral_prose: bool = False,
    gates_cell: str = "1/1",
    roadmap_note: str = "Explicitly not built: nothing yet",
    roadmap_status: str = "ROADMAP",
    dirs: tuple[str, ...] = ("00-a",),
    index_dirs: tuple[str, ...] | None = None,
    decision_link: str | None = None,
) -> Path:
    specs = tmp_path / "specs"
    specs.mkdir()
    for name in dirs:
        (specs / name).mkdir()
        heading = "## 5. Out of scope\n\n- later\n" if deferral_heading else ""
        prose = "Some deferred work is mentioned in a sentence.\n" if deferral_prose else ""
        rows = "\n".join(f"| `G-{i}` | it holds | {gate_marker} |" for i in range(gate_rows))
        (specs / name / "SPEC.md").write_text(
            f"# Spec\n\n**Status:** {header_status or status}\n\n{prose}\n"
            "## 4. Acceptance gates\n\n"
            "| Gate | Threshold | Status |\n|---|---|---|\n"
            f"{rows}\n\n{heading}"
        )
        (specs / name / "DECISIONS.md").write_text("# DECISIONS\n")
    listed = index_dirs if index_dirs is not None else dirs
    live_rows = "\n".join(
        f"| 0{i} | [{d}]({d}/SPEC.md) | L0 | W1 | {status} | {gates_cell} | "
        f"[DECISIONS]({decision_link or f'{d}/DECISIONS.md'}) | review |"
        for i, d in enumerate(listed)
    )
    (specs / "README.md").write_text(
        "# Spec ladder\n\n## Live specs\n\n"
        "| # | Spec | Layer | Wave | Status | Gates | Decision log | Gating review |\n"
        "|---|---|---|---|---|---|---|---|\n"
        f"{live_rows}\n\n"
        "## Roadmap\n\n"
        "| # | Working name | Layer | Status | Explicitly not built |\n|---|---|---|---|---|\n"
        f"| 04 | Future | L1 | {roadmap_status} | {roadmap_note} |\n"
    )
    return specs


def test_the_repository_index_is_consistent():
    assert check_spec_index.check(ROOT / "specs") == []


def test_valid_fixture_passes(tmp_path):
    assert check_spec_index.check(_fixture(tmp_path)) == []


def test_a_directory_missing_from_the_index_is_flagged(tmp_path):
    specs = _fixture(tmp_path, dirs=("00-a", "01-b"), index_dirs=("00-a",))
    assert any("missing from the index" in v for v in check_spec_index.check(specs))


def test_an_indexed_directory_that_does_not_exist_is_flagged(tmp_path):
    specs = _fixture(tmp_path, dirs=("00-a",), index_dirs=("00-a", "09-ghost"))
    assert any("do not exist" in v for v in check_spec_index.check(specs))


def test_a_duplicate_directory_is_flagged(tmp_path):
    specs = _fixture(tmp_path, dirs=("00-a",), index_dirs=("00-a", "00-a"))
    assert any("listed more than once" in v for v in check_spec_index.check(specs))


def test_an_unknown_status_is_flagged(tmp_path):
    assert any(
        "not a live-specs status" in v
        for v in check_spec_index.check(_fixture(tmp_path, status="DONE"))
    )


def test_roadmap_status_in_the_live_table_is_flagged(tmp_path):
    specs = _fixture(tmp_path, status="ROADMAP")
    assert any("not a live-specs status" in v for v in check_spec_index.check(specs))


def test_a_spec_link_that_is_not_its_spec_md_is_flagged(tmp_path):
    specs = _fixture(tmp_path)
    readme = (
        (specs / "README.md")
        .read_text()
        .replace("[00-a](00-a/SPEC.md)", "[00-a](00-a/DECISIONS.md)")
    )
    (specs / "README.md").write_text(readme)
    assert any("must be 00-a/SPEC.md" in v for v in check_spec_index.check(specs))


def test_implemented_with_a_red_gate_is_flagged(tmp_path):
    assert any(
        "is not green" in v for v in check_spec_index.check(_fixture(tmp_path, gate_marker="❌"))
    )


def test_a_red_gate_masquerading_with_a_check_is_flagged(tmp_path):
    specs = _fixture(tmp_path, gate_marker="❌ (needs ✅)")
    assert any("is not green" in v for v in check_spec_index.check(specs))


def test_implemented_without_a_gate_table_is_flagged(tmp_path):
    specs = _fixture(tmp_path)
    (specs / "00-a" / "SPEC.md").write_text("# Spec\n\n**Status:** IMPLEMENTED\n\nNo gates here.\n")
    assert any("no acceptance-gate table" in v for v in check_spec_index.check(specs))


def test_a_header_status_mismatch_is_flagged_for_every_live_row(tmp_path):
    specs = _fixture(tmp_path, status="IN PROGRESS", header_status="SPEC")
    assert any("header status" in v for v in check_spec_index.check(specs))


def test_implemented_core_without_a_deferral_heading_is_flagged(tmp_path):
    specs = _fixture(tmp_path, status="IMPLEMENTED (core)", deferral_heading=False)
    assert any("no deferred scope" in v for v in check_spec_index.check(specs))


def test_deferral_prose_without_a_heading_does_not_satisfy_the_rule(tmp_path):
    specs = _fixture(
        tmp_path, status="IMPLEMENTED (core)", deferral_heading=False, deferral_prose=True
    )
    assert any("no deferred scope" in v for v in check_spec_index.check(specs))


def test_a_gates_count_that_disagrees_with_the_table_is_flagged(tmp_path):
    specs = _fixture(tmp_path, gate_rows=2, gates_cell="1/1")
    assert any("Gates cell says 1" in v for v in check_spec_index.check(specs))


def test_a_gates_total_that_disagrees_is_flagged(tmp_path):
    specs = _fixture(tmp_path, gate_rows=5, gates_cell="5/6 ✅")
    assert any("Gates cell says 6" in v for v in check_spec_index.check(specs))


def test_a_gates_claim_of_all_green_with_a_lower_passing_count_is_flagged(tmp_path):
    specs = _fixture(tmp_path, gate_rows=2, gates_cell="1/2 ✅")
    assert any("claims 1/2 green" in v for v in check_spec_index.check(specs))


def test_a_gates_cell_that_is_not_a_count_is_flagged(tmp_path):
    specs = _fixture(tmp_path, gates_cell="unknown")
    assert any("Gates cell is not" in v for v in check_spec_index.check(specs))


def test_the_n_gates_form_is_accepted(tmp_path):
    assert check_spec_index.check(_fixture(tmp_path, gate_rows=2, gates_cell="2 gates")) == []


def test_a_roadmap_row_without_a_not_built_note_is_flagged(tmp_path):
    specs = _fixture(tmp_path, roadmap_note="planned someday")
    assert any("explicitly not built" in v for v in check_spec_index.check(specs))


def test_a_roadmap_row_with_an_empty_not_built_note_is_flagged(tmp_path):
    specs = _fixture(tmp_path, roadmap_note="Explicitly not built:")
    assert any("explicitly not built" in v for v in check_spec_index.check(specs))


def test_a_broken_decision_log_link_is_flagged(tmp_path):
    specs = _fixture(tmp_path, decision_link="00-a/MISSING.md")
    assert any("decision-log link does not resolve" in v for v in check_spec_index.check(specs))


def test_a_decision_log_link_outside_the_spec_dir_is_flagged(tmp_path):
    specs = _fixture(tmp_path, decision_link="elsewhere/DECISIONS.md")
    assert any("outside its own directory" in v for v in check_spec_index.check(specs))


def test_a_decision_log_link_using_parent_traversal_is_flagged(tmp_path):
    traversal = "00-a/.." + "/elsewhere/DECISIONS.md"  # noqa: E501 (the traversal is the input under test)
    specs = _fixture(tmp_path, decision_link=traversal)
    assert any("outside its own directory" in v for v in check_spec_index.check(specs))


def test_a_missing_index_is_flagged(tmp_path):
    empty = tmp_path / "specs"
    empty.mkdir()
    assert any("missing index" in v for v in check_spec_index.check(empty))
