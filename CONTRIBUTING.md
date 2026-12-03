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

## Local loop

```bash
uv sync --extra dev --extra edge
uv run pytest -q                    # offline: no GPU, no network, under 5 s
uv run ruff check src tests tools
uv run python tools/check_provenance_honesty.py
```

Live-silicon tests are opt-in and never run by default:

| Variable | Enables |
|---|---|
| `PARETO_GPU_TESTS=1` | Modal NVIDIA probes (L4 / A100 / H100 / B200) |
| `PARETO_FIREWORKS_TESTS=1` | Fireworks serverless latency probe |
| `PARETO_AMD_SSH=user@host` | AMD ROCm probe over SSH |
| `PARETO_AMD_TARGET=amd/cdna3-mi300x` | which AMD preset the SSH probe asserts |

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

Conventional Commits are required; the release workflow parses them.

```
feat(targets): add BPU backend matrix entry
fix(simulate): reject M/D/1 utilization >= 1.0
docs(specs): record the Spec 02 split into 02 / 02b / 02c
chore(ci): pin uv to 0.9.13
```

A spec or feature closes only when its acceptance gates are green **and** every review finding is
triaged in that spec's `DECISIONS.md` as `ACCEPT`, `REJECT`, or `DEFER` with a reason.
