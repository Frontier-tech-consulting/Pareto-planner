# Agent entry point

Read these, in this order, before changing anything:

1. **`.ai/steering/`** — product, conventions, tech stack, principles. Short, and every rule there has a checker.
2. **`CONTRIBUTING.md`** — the reviewable-change rules and the local loop.
3. **`specs/README.md`** — the spec ladder; a spec's gate table is its acceptance criteria.

Hard rules an agent cannot negotiate (each is a CI gate):

- Every commit names an **open** ticket (`Refs: #N`), and `main` only accepts PR merges. A pre-push hook and the
  CI `process` job enforce both; there is no server-side protection on this private repo.
- Every number is `measured`, `modelled` or `vendor_claim` (`G-honesty`).
- Spec status, gate count and gate table agree (`check_spec_index.py`).
- No vendor or ISA branch inside `simulate/` or `planner/` (`check_no_vendor_branches.py`).

Do not create a second spec tree. `specs/` is the source of truth; a workflow pack that wants `.ai/sdd/specs/`
or `.specs/` must be pointed back at the ladder.
