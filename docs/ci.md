# CI in a spec-driven repository

This is the project's policy for what continuous integration enforces, which
spec feature each job proves, and what counts as merge evidence. It follows the
[SpecDD guide on using specs in CI](https://specdd.ai/how-to/testing-and-quality/how-to-use-specs-in-ci/):
CI catches the cheap, reliable problems (broken specs, failing gates, drift),
and human review owns intent.

## What CI enforces

| Layer | Runs on | Job(s) | Cost |
|---|---|---|---|
| **Fast gates** | every push / PR | `static` (lint, spec ladder, provenance), `test`, `wheel` | seconds |
| **Targeted behaviour** | every PR | the spec suites inside `test` (below) | seconds |
| **Compilation** | dispatch, weekly, or a `run-compile` label | `compile` (CUDA / ROCm / Qualcomm) | minutes, platform-bound |

The fast layer is the merge gate. The compilation layer needs a GPU runner or a
provider token, so it is not on the pull-request critical path — a slow gate is a
gate people learn to bypass.

## Spec feature → CI check

Each row is one spec feature and the job that proves it. A feature is not "done"
because code merged; it is done when its check is green.

| Spec | Feature | Check |
|---|---|---|
| 00-core | evidence schema, trust lattice, `deterministic_id` | `tests/test_evidence.py`, `G-honesty` |
| 00-core | roofline, quant physics, M/D/1 queueing | `tests/test_simulate.py` |
| 00-core | provenance-partitioned dossier, Amdahl validator | `tests/test_planner_v01.py` |
| 01-triton | L0 parity / quality / bench / evidence gates | `tests/test_l0_import.py`, `tests/test_provenance_gate.py`, `examples/ohlala-kernel-example` |
| 02-zml-llmd | cross-ISA parity, measurement provenance | roadmap — no code yet; the index says so |
| 03-edge | SDK delegation, units, metric kind, quantiles | `tests/test_edge.py`, `tests/test_qai_hub_runner.py`, `tests/test_edge_session.py` |
| 03-edge | Qualcomm AI Hub compilation across device families | `compile` → `qualcomm` |
| ladder | the index matches the specs on disk | `static` → `tools/check_spec_index.py` |
| provenance | no unlabelled number reaches a dossier | `static` → `tools/check_provenance_honesty.py` |

## The checks

```bash
uv run ruff check src tests tools                  # lint
uv run python tools/check_spec_index.py            # the ladder index is consistent
uv run python tools/check_provenance_honesty.py    # G-honesty
uv run pytest -q                                   # behaviour + gates
uv build && pip install dist/*.whl                 # the wheel imports standalone
```

## Compilation matrix

`tools/compile_smoke.py` compiles one tiny artifact per target and reports
`compiled`, `skipped (reason)`, or `error`. A skip is honest: it never claims a
compile that did not run.

```bash
uv run python tools/compile_smoke.py --target all
uv run python tools/compile_smoke.py --target qualcomm --json
uv run python tools/compile_smoke.py --target cuda --require cuda   # a skip fails
```

| Target | Needs | Status today |
|---|---|---|
| `cuda` | a CUDA runner + a CUDA `torch` build | set `require: "true"` when the runner exists |
| `rocm` | a ROCm runner (optional) | no runner; reports a skip |
| `qualcomm` | `QAI_HUB_API_TOKEN` + `qai_hub` + torch | set `require: "true"` once the token is a repo secret |

Run it by hand from **Actions → Compile matrix → Run workflow**, or add the
`run-compile` label to a pull request.

## Done-when as merge evidence

A pull request body states, in this order:

```
Static gates: passed (lint, spec ladder, provenance)
Tests: passed (py3.12 + edge, py3.13 + edge, py3.11 bare)
Wheel: imports standalone
Compile: cuda skipped (no CUDA runner) · rocm skipped (optional) · qualcomm skipped (no token)
```

It names what passed **and** what is skipped or unverified. A skipped check is
reported, never hidden — the same rule the provenance gate applies to numbers.

## Boundaries

- `specs/**/DECISIONS.md` is append-only; CI checks the index, not the prose.
- The index is enforced (`tools/check_spec_index.py`): a spec marked
  `IMPLEMENTED` with a red gate fails the build.
- A spec does not close with an untriaged review finding — see
  [`CONTRIBUTING.md`](../CONTRIBUTING.md).
