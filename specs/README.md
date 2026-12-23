# Spec ladder

The specs in this folder are the source of truth for *what* each layer of ParetoPlanner must do and
*how* we know it is done. This index is the map: one row per spec, its layer, its status, its gate
count, and the path to the decision log that records every review finding and its triage.

An index row is not a summary of the spec. Read the row to find the spec, then read the spec.

## Status vocabulary

Exactly one of these values appears in the `Status` column. Each has a mechanical test:

| Status | Test |
|---|---|
| `IMPLEMENTED` | a `SPEC.md` exists and **every** row of its gate table carries an explicit ✅ |
| `IMPLEMENTED (core)` | every current gate is ✅; the spec names the scope it defers to a later spec |
| `IN PROGRESS` | a `SPEC.md` exists but at least one gate is not yet ✅ |
| `ROADMAP` | no `SPEC.md` exists yet; the roadmap row states what is explicitly not built |

A spec may not be marked `IMPLEMENTED` (or `IMPLEMENTED (core)`) while any of its gates is red.
`tools/check_spec_index.py` enforces this in CI.

## Gates and tickets

A spec's gate table is its **decision gates** — the acceptance criteria a change must satisfy. The
`Gates` column states the count as `passing/total ✅` for an implemented spec, or `N gates` for one
still in progress; the checker compares it with the gate table so the count cannot drift.

The delivering ticket is named in the spec's `DECISIONS.md` entries and in the `Gating review` column.
A ticket is not done until its subtasks are ticked with real output **and** the gates it touches are
green: the checker owns the gate side, the ticket's acceptance list is the human side.

## Live specs

| # | Spec | Layer | Wave | Status | Gates | Decision log | Gating review |
|---|---|---|---|---|---|---|---|
| 00 | [00-core](00-core/SPEC.md) | cross-cutting | W1 | IMPLEMENTED | 5/5 ✅ | [DECISIONS](00-core/DECISIONS.md) | plan v1 triage — gemini-4-neon, 2026-12-01, 21 findings |
| 01 | [01-triton-kernel-optimizer](01-triton-kernel-optimizer/SPEC.md) | L0 | W1 | IN PROGRESS | 4 gates | [DECISIONS](01-triton-kernel-optimizer/DECISIONS.md) | gemini-4-hydrogen, 2026-12-02, 18 findings |
| 02 | [02-zml-llmd-benchmark](02-zml-llmd-benchmark/SPEC.md) | L0–L3 | W1 | IN PROGRESS | 12 gates | [DECISIONS](02-zml-llmd-benchmark/DECISIONS.md) | reviews and their dispositions are tabulated in the [DECISIONS](02-zml-llmd-benchmark/DECISIONS.md) log; human sign-off pending |
| 03 | [03-edge-sdk-layer](03-edge-sdk-layer/SPEC.md) | L4 | W1 | IMPLEMENTED (core) | 15/15 ✅ | [DECISIONS](03-edge-sdk-layer/DECISIONS.md) | gemini-4-neon edge review, 2026-12-02, 21 findings — triage in [00-core/DECISIONS.md](00-core/DECISIONS.md) and [SPEC §8a](03-edge-sdk-layer/SPEC.md) |
| 13 | [13-runtime-middle-layer](13-runtime-middle-layer/SPEC.md) | L1 | W1 | IN PROGRESS | 16/16 | [DECISIONS](13-runtime-middle-layer/DECISIONS.md) | gemini-4-neon, 2026-12-05, 10 findings (slice S2); gemini-4-hydrogen, 2026-12-06, 11 findings (S2.1 review, triaged); gemini-4-hydrogen, 2026-12-07, 7 findings (S2.3 seam, all fixed) |
| 14 | [14-e2e-inference-benchmark](14-e2e-inference-benchmark/SPEC.md) | L1–L4 | W1 | IN PROGRESS | 7 gates | [DECISIONS](14-e2e-inference-benchmark/DECISIONS.md) | gemini-4-neon, 2026-12-07 (flex tier) — plan from MLPerf v6.1 / Modular MAX / llm-d / Qualcomm AI Hub methodologies |
| 16 | [16-pipeline-ir](16-pipeline-ir/SPEC.md) | L1–L2 | W1 | IN PROGRESS | 10/10 | [DECISIONS](16-pipeline-ir/DECISIONS.md) | 10/10 gates green (PR #58); human review & sign-off pending |
| 15 | [15-l0-isa](15-l0-isa/SPEC.md) | L0 (vocabulary contract) | W1 | IN PROGRESS | 11/11 | [DECISIONS](15-l0-isa/DECISIONS.md) | 3 reviews, all findings triaged — see the [review register](15-l0-isa/DECISIONS.md#review-register); human sign-off pending |
| 32 | [32-evaluate-pipeline-facade](32-evaluate-pipeline-facade/SPEC.md) | L2 | W1 | IN PROGRESS | 7 gates | [DECISIONS](32-evaluate-pipeline-facade/DECISIONS.md) | S3.3 pre-implementation spec review (`#9`) — grounded in `llm-d`, NVIDIA Dynamo, Anthropic, Mistral, MIST, DualPath, Pareto Atlas |

Review artifacts under `docs/reviews/` were removed in the v0.1 cleanup, so the `Gating review` column
names the review (model, date, findings) and the triage itself lives in the linked `DECISIONS.md`.

## Roadmap

Roadmap rows have no `SPEC.md` yet. Each states what is explicitly **not** built.

| # | Working name | Layer | Status | Explicitly not built |
|---|---|---|---|---|
| 04 | Grammar decoding | L1 | ROADMAP | Explicitly not built: constrained / grammar decoding (XGrammar, Outlines) |
| 05 | MoE kernels | L0 | ROADMAP | Explicitly not built: MoE GEMMs and flash-attention backward (Wave 3) |
| 06 | Quantisation & calibration | L1 | ROADMAP | Explicitly not built: llm-compressor / GPTQ / AWQ quantisation and calibration |
| 07 | TBD (reserved) | — | ROADMAP | Explicitly not built: scope to be decided with the inference / training integration |
| 08 | Kubernetes + KEDA / llm-d | L2–L3 | ROADMAP | Explicitly not built: K8s execution plane, KEDA autoscaling, llm-d routing, Terraform |
| 09 | TBD (reserved) | — | ROADMAP | Explicitly not built: scope to be decided with the inference / training integration |
| 10 | TBD (reserved) | — | ROADMAP | Explicitly not built: scope to be decided with the inference / training integration |
| 11 | Edge fallback / on-device | L4 | ROADMAP | Explicitly not built: on-device app deployment and non-LiteRT edge runtimes (MLX, llama.cpp, ONNX Runtime, WebGPU) |

## How to read a spec

1. Read the **header** — layer, wave, status.
2. Read the **gate table** — the gates are the acceptance criteria; a green spec has every one ✅.
3. Read the **decision log** — every review finding and its triage, append-only.

A spec does not close with an untriaged review finding. That rule lives in
[`CONTRIBUTING.md`](../CONTRIBUTING.md).
