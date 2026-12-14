"""Gate `G-isa-review-documented`: the L0/ISA review must stay tied to the code it describes.

The document is the #16 deliverable, and prose about architecture rots faster than anything else in a
repository. Two properties are checkable without judging the writing:

1. every **repo** path it names resolves — a row pointing at a file that moved is a claim nobody can follow;
2. every row states a **disposition** (`a path`, `seam only`, `not built`) and a **reason** — a row that says
   "rejected" with no reason is a preference, not a decision.
"""

from __future__ import annotations

import re

import pytest

from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.unit

DOC = REPO_ROOT / "docs" / "l0-isa-design-review.md"


@pytest.fixture(scope="module")
def text() -> str:
    return DOC.read_text()


def test_the_document_exists(text: str):
    assert DOC.is_file(), "the #16 deliverable is missing"
    assert "# L0/ISA design review" in text


def test_every_repo_path_it_names_resolves(text: str):
    paths = set(re.findall(r"`((?:src|docs|tests|specs|tools)/[A-Za-z0-9_./-]+)`", text))
    assert paths, "the document must name the files it describes"
    missing = sorted(path for path in paths if not (REPO_ROOT / path).is_file())
    assert not missing, f"named paths that do not exist: {missing}"


def test_every_row_states_a_disposition_and_a_reason(text: str):
    rows = [line for line in text.splitlines() if line.startswith("| **")]
    assert len(rows) >= 12, f"expected the full mechanism table, found {len(rows)} rows"
    for row in rows:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert len(cells) >= 4, f"row without a disposition/reason column: {row[:60]}"
        where, reason = cells[2], cells[3]
        assert where, f"row with no 'where' cell: {cells[0][:50]}"
        assert reason and reason not in {"—", "-"}, f"row with no reason: {cells[0][:50]}"


def test_the_row_kinds_are_used_as_the_document_defines_them(text: str):
    """The document defines three row kinds; at least the 'not built' and 'seam only' ones must appear."""
    assert "`seam only`" in text
    assert "`not built`" in text
    rows = [line for line in text.splitlines() if line.startswith("| **")]
    marked = [row for row in rows if "`seam only`" in row or "`not built`" in row]
    assert marked, "no row carries a disposition marker, so the legend is describing nothing"


def test_the_document_does_not_claim_a_measurement(text: str):
    """Checked against the registry, not against prose: if a target ever becomes `measured`, the document's
    "zero measured targets" line becomes false and this test says so."""
    from paretoplanner.evidence import EvidenceStatus
    from paretoplanner.targets import TARGETS

    measured = [key for key, target in TARGETS.items() if target.status is EvidenceStatus.MEASURED]
    if not measured:
        assert "zero" in text.lower()
    else:  # the document must then name them, or it is out of date
        for key in measured:
            assert key in text, f"{key} is measured but the review does not say so"
