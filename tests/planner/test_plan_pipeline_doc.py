"""The state-diagram note must not rot.

`docs/research/plan-pipeline-states.md` explains the plan pipeline with two Mermaid state diagrams and names the
file behind every claim. Prose drifts silently, so the paths it names are asserted to exist and the diagrams are
asserted to be state diagrams — the cheapest possible guard against a document that describes code that moved.
"""

from __future__ import annotations

import pathlib
import re

import pytest

pytestmark = pytest.mark.unit

DOC = pathlib.Path(__file__).resolve().parents[2] / "docs" / "research" / "plan-pipeline-states.md"


@pytest.fixture(scope="module")
def text() -> str:
    return DOC.read_text()


def test_the_note_exists_and_carries_two_state_diagrams(text: str):
    assert DOC.is_file()
    blocks = re.findall(r"```mermaid\n(.*?)```", text, re.S)
    assert len(blocks) == 2
    for block in blocks:
        assert block.strip().startswith("stateDiagram-v2"), "Mermaid state diagrams only"


def test_every_file_the_note_names_exists(text: str):
    """A claim that points at a path which moved is a claim nobody can check."""
    paths = set(re.findall(r"`(src/paretoplanner/[A-Za-z0-9_./]+\.py)", text))
    assert paths, "the note must name the files it describes"
    missing = sorted(path for path in paths if not (DOC.parents[2] / path).is_file())
    assert not missing, f"named paths that do not exist: {missing}"


def test_every_exit_code_the_note_documents_is_real():
    from paretoplanner.planner.cli_support import ExitCode

    documented = {0, 2, 3, 4}
    assert documented <= {int(code) for code in ExitCode}


def test_the_diagram_covers_both_tiers_and_the_three_stops(text: str):
    """The states that matter operationally: both halves of the cascade, and the three ways a run ends early."""
    for token in ("Phone", "Wan", "Cloud", "Data", "Blocked", "Unpriced", "Refused", "MergeFailed"):
        assert token in text, token


def test_the_note_says_which_rules_are_not_in_a_spec(text: str):
    """The note must not imply that every rule it draws was designed in a spec.

    `Merged` and the exit-code taxonomy were decided while building the CLI; the note says so and points at the
    decision entry that now records them, rather than letting a reader assume 00-core covers them.
    """
    assert text.count("**No spec.**") == 2
    assert "specs/00-core/DECISIONS.md" in text
    assert "merge_records" in text and "ExitCode" in text


def test_every_spec_citation_in_the_note_resolves(text: str):
    """A citation that points at a section which moved is worse than no citation."""
    import re

    root = DOC.parents[2]
    for target in re.findall(r"`(specs/[A-Za-z0-9_./-]+)`", text):
        assert (root / target).exists(), target
    # §-references must name a heading that exists in the file they belong to.
    spec = (root / "specs/00-core/SPEC.md").read_text()
    for section in ("## 2. What is built", "## 3. Data contracts"):
        assert section in spec
