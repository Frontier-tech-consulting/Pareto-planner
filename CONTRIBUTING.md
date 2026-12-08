# Contributing to ParetoPlanner

## The one rule that is not negotiable

**Measured or labelled.** Any number that reaches a dossier must be `measured`, cited as a
`vendor_claim`, or explicitly tagged `modelled` / `arch_ready`. If you cannot say where a number came
from, it does not ship. `tools/check_provenance_honesty.py` enforces this in CI, and it is the single
gate we will not waive.

## Before you write code

1. **Open an issue.** State the problem, the interface you intend to add, and what would falsify your
   approach. Large diffs without a landed design get sent back.
2. **Check the spec ladder** in `specs/`. If your change belongs to a spec, put the decision in that
   spec's append-only `DECISIONS.md` — including the alternatives you rejected and why.
3. **Prefer a port over a fork.** New hardware, serving engines, and edge SDKs plug in behind the
   `ports/` protocols. If you find yourself editing `simulate/` or `planner/` to support a new vendor,
   the seam is in the wrong place — say so in the issue.

## Install the hooks first (once per clone)

```bash
./tools/install_git_hooks.sh      # sets core.hooksPath = .githooks
```

`.githooks/pre-push` refuses a push whose destination is `main`/`master`/`release/*`, checks that every
commit in the push names an **open** ticket, then runs `ruff` and `pytest`. The repository is private on a
plan without GitHub branch protection (the API returns `403 Upgrade to GitHub Pro` for both
`branches/main/protection` and `rulesets`), so this hook and the `process` CI job are the enforcement.
`PARETO_HOOK_SKIP_TESTS=1` defers the test run to CI; `PARETO_HOOK_BYPASS=1` skips everything and must be
recorded on a ticket.

## Local loop

```bash
uv sync --extra dev --extra edge
uv run pytest -q                    # offline: no GPU, no network, under 5 s
uv run ruff check src tests tools
uv run python tools/check_provenance_honesty.py
uv run python tools/check_spec_index.py
```

The spec-feature → check map, the compile matrix, and the merge-evidence format are in
[`docs/ci.md`](docs/ci.md).

Live-silicon tests are opt-in and never run by default:

| Variable | Enables |
|---|---|
| `PARETO_GPU_TESTS=1` | Modal NVIDIA probes (L4 / A100 / H100 / B200) |
| `PARETO_FIREWORKS_TESTS=1` | Fireworks serverless latency probe |
| `PARETO_AMD_SSH=user@host` | AMD ROCm probe over SSH |
| `PARETO_AMD_TARGET=amd/cdna3-mi300x` | which AMD preset the SSH probe asserts |
| `PARETO_PROBE_TESTS=1` | the real-probe end-to-end simulation (host + iPhone + Modal L4/A100), budget-guarded < $2 |

## What a reviewable change looks like

- **Tests come with the behaviour.** A physics, unit, or provenance claim without a test is a
  hypothesis, not a feature.
- **No silent defaults.** A default that can corrupt a measurement (a zero weight offset, a missing
  `graph_role`, a guessed quantisation format) must be required, not defaulted.
- **Units in the name.** `_ms`, `_gb`, `_mb`, `_us`, `_pct`, `_rps`, `_usd_per_1m_tokens`. Microseconds
  versus milliseconds has already cost this project a 1000× measurement error once.
- **Delegate to installed packages.** If a dependency already defines a concept (an SDK's backend
  enum, a protobuf descriptor), import it. A local copy drifts, and a drifted copy mislabels every
  measurement downstream.
- **Small functions, explicit data flow.** No hidden global state, no import-time side effects, and no
  reaching outside the package for fixtures.

## Commit and release conventions

Conventional Commits are required; the release workflow parses them, and `tools/check_commit_tickets.py`
refuses a commit whose subject is not conventional or whose message names no open ticket:

```bash
git checkout -b feat/<slice>-<topic>
git commit -m "feat(dataplane): declare corpora per DataNode" -m "Refs: #33"
git push -u origin HEAD          # the hook checks the range, then opens the PR
```

A **closed** ticket is refused as well: shipping to a finished ticket leaves the work without an owner. If
the work spans two tickets, name both (`Refs: #33, #34`) — all of them must be open.

```
feat(targets): add BPU backend matrix entry
fix(simulate): reject M/D/1 utilization >= 1.0
docs(specs): record the Spec 02 split into 02 / 02b / 02c
chore(ci): pin uv to 0.9.13
```

A spec or feature closes only when its acceptance gates are green **and** every review finding is
triaged in that spec's `DECISIONS.md` as `ACCEPT`, `REJECT`, or `DEFER` with a reason.
[`specs/README.md`](specs/README.md) is the index of specs, their gates, their status, and their
decision logs; `tools/check_spec_index.py` enforces the index in CI.

## Commit message structure

This repo sets `git config commit.template .gitmessage`, so `git commit` opens with the required
sections. Pi users also get `/commit`, which writes the message from the staged diff and refuses to
invent evidence.

```
<type>(<scope>)<!>: <imperative summary, <= 66 chars, no trailing period>

Why
- the problem in terms of system behaviour, not code shape

What changed
- <module>: <the specific change, named by symbol>

Evidence
- the command run and its real output, or "No behaviour change: <why safe>"

Invariants
- which design rule or gate this preserves

Risks
- what could regress, and how it would be detected

Refs: <ticket> | <#issue> | <spec path>
```

A commit that changes runtime behaviour and claims otherwise is rejected in review. If the diff holds
two unrelated changes, split it — the template is not a place to rationalise a mixed commit.

## Where work lives

The `status:*` labels are the source of truth for where a ticket sits — relabel to move it:

| Column | Label | Meaning |
|---|---|---|
| Backlog | `status:backlog` | sized, not started |
| Current | `status:current` | being implemented now |
| Test | `status:test` | implemented, awaiting the gates in its acceptance list |
| Completed | `status:completed` | gates green, merged, evidence recorded on the ticket |

Tickets carry subtasks as checklists and acceptance criteria that name a command. A ticket is not
"done" because the code merged; it is done when its acceptance list is ticked with real output.

## The board

The `status:*` labels are the **source of truth** and the GitHub Projects board is a mirror, because
a label travels with the issue through a PR, a revert, and a closure while a project field does not.

```bash
gh auth refresh -h github.com -s project,read:project   # once; browser confirmation required
python tools/sync_project_board.py --dry-run            # show the plan
python tools/sync_project_board.py                      # add missing items, align columns
```

The sync is idempotent: it adds only issues that are not on the board and moves only items whose
label disagrees with their column. Closed issues land in `Completed` regardless of label.
