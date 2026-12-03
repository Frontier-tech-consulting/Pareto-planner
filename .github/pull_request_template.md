## What this changes

<!-- One paragraph. What behaviour changes, for whom, and which ticket it closes. -->

Closes #

## Why

<!-- The problem in terms of the system: what breaks, costs money, or reports a wrong number today. -->

## Type of change

- [ ] `feat` — new behaviour
- [ ] `fix` — corrects wrong behaviour (a wrong number is a bug)
- [ ] `perf` — same behaviour, faster
- [ ] `refactor` — no behaviour change
- [ ] `test` / `docs` / `ci` / `chore`

## Provenance impact

Every number this repo emits must be labelled. Answer all four:

- [ ] No new numbers are emitted
- [ ] New numbers are `measured` (probe path: ______)
- [ ] New numbers are `modelled` (and carry `bound` + `uncertainty_pct`)
- [ ] `modelled` / `arch_ready` records still cannot enter `measured_frontier`

## Evidence

<!-- Paste the real commands and their real output. "Tests pass" alone is not evidence. -->

```bash
uv run pytest -q            # -> ... passed, ... skipped
uv run ruff check src tests tools
uv run python tools/check_provenance_honesty.py
```

For hardware work:

```bash
PARETO_GPU_TESTS=1 PARETO_MODAL_GPU=L4 uv run pytest tests/backends -v   # -> ...
```

## Units and naming

- [ ] Every new metric field ends in its unit (`_ms`, `_us`, `_gb`, `_mb`, `_pct`, `_rps`, `_usd_per_1m_tokens`)
- [ ] No silent default on a value that can corrupt a measurement
- [ ] Concepts an installed package already defines are imported, not re-declared

## Risks and rollback

<!-- What could regress, how it would be detected, and how to revert. -->

## Reviewer checklist

- [ ] Tests cover the behaviour, not just the happy path
- [ ] No secrets, tokens, personal paths, or screenshots of credentials
- [ ] `specs/**/DECISIONS.md` updated if this reverses or sets a design decision
- [ ] Commit messages follow `.gitmessage`
