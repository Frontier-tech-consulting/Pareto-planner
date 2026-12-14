"""The two SDD checks: a closing claim needs a complete ticket, and source changes cite a spec.

Both were written because the human-maintained half of the process failed twice in one week — #31 closed with 0 of
6 boxes ticked (four of them measurably false) and #16 delivered but left open with 0 of 7. A checklist nobody
reads is not a gate; these turn the checklist into one.
"""

from __future__ import annotations

import pytest
from tools.check_spec_before_code import cited_specs, evaluate, module_of
from tools.check_ticket_completion import claimed_tickets, parse_ticket
from tools.check_ticket_completion import evaluate as evaluate_completion

pytestmark = pytest.mark.unit


# --- closing claims ------------------------------------------------------------------------------


def test_closing_verbs_are_recognised():
    assert claimed_tickets("Closes #31.") == (31,)
    assert claimed_tickets("fixes #7 and resolves #8") == (7, 8)
    assert claimed_tickets("Closes #1, #2") == (1, 2)
    assert claimed_tickets("Closes #1\nCloses #1") == (1,)


def test_part_of_is_not_a_closing_claim():
    """`Part of #16` is partial work against a ticket; only a closing verb is a claim about completion."""
    assert claimed_tickets("Part of #16 — adds the gates.") == ()
    assert claimed_tickets("Refs: #16") == ()


def test_a_ticket_with_unticked_boxes_blocks_the_claim():
    body = "- [x] done\n- [ ] not done\n- [ ] also not done"
    code, lines = evaluate_completion("Closes #31", {31: parse_ticket(31, body)})
    assert code == 1
    assert any("FAIL" in line for line in lines)
    assert any("not done" in line for line in lines)


def test_a_fully_ticked_ticket_passes():
    body = "- [x] one\n- [x] two"
    code, _ = evaluate_completion("Closes #31", {31: parse_ticket(31, body)})
    assert code == 0


def test_a_ticket_with_no_checklist_does_not_block():
    """A bug report has no checklist; demanding one would block every bug fix."""
    code, _ = evaluate_completion("Closes #5", {5: parse_ticket(5, "Just prose, no boxes.")})
    assert code == 0


def test_an_unknown_ticket_fails_closed():
    code, lines = evaluate_completion("Closes #999", {})
    assert code == 1
    assert any("unknown ticket" in line for line in lines)


def test_no_closing_claim_passes_trivially():
    code, lines = evaluate_completion("Some prose", {})
    assert code == 0
    assert "no closing claim" in lines[0]


# --- spec before code ----------------------------------------------------------------------------


def test_module_extraction_only_for_source_paths():
    assert module_of("src/paretoplanner/targets/backends.py") == "targets"
    assert module_of("src/paretoplanner/standards/__init__.py") == "standards"
    assert module_of("docs/research/x.md") is None
    assert module_of("tests/targets/test_x.py") is None


def test_source_without_a_spec_or_citation_is_refused():
    code, lines = evaluate(["src/paretoplanner/targets/backends.py"], "Closes #16, no mention of a spec")
    assert code == 1
    assert any("targets" in line for line in lines[-3:])


def test_touching_the_spec_tree_satisfies_the_rule():
    code, _ = evaluate(["src/paretoplanner/targets/backends.py", "specs/15-l0-isa/SPEC.md"], "")
    assert code == 0


def test_citing_the_spec_in_the_body_satisfies_the_rule():
    code, _ = evaluate(["src/paretoplanner/targets/backends.py"], "implements specs/15-l0-isa/SPEC.md §4")
    assert code == 0
    code, _ = evaluate(["src/paretoplanner/standards/kernel_backends.py"], "Part of Spec 15")
    assert code == 0


def test_a_docs_only_change_needs_no_spec():
    assert evaluate(["docs/research/x.md", "README.md"], "")[0] == 0


def test_the_planner_module_is_exempt_with_a_stated_reason():
    """The exemption exists so the rule is usable; an unstated exemption would be a hole."""
    from tools.check_spec_before_code import EXEMPT_MODULES

    assert "planner" in EXEMPT_MODULES
    assert EXEMPT_MODULES["planner"], "an exemption without a reason is a hole"
    assert evaluate(["src/paretoplanner/planner/cli.py"], "")[0] == 0


def test_citation_parsing_accepts_both_forms():
    assert cited_specs("see specs/15-l0-isa/SPEC.md") == {"15"}
    assert cited_specs("implements Spec 13 §8") == {"13"}
    assert cited_specs("nothing here") == set()
