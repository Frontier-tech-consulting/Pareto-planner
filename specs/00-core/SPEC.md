# Spec 00 — Core schema & contracts

**Layer:** cross-cutting (evidence schema → planner) · **Wave:** W1
**Status:** IMPLEMENTED
**Home:** `src/paretoplanner/`
**Decision log:** [`DECISIONS.md`](DECISIONS.md)

This spec records the base that every other spec builds on. It was written after the modules shipped,
from the completed base commits, and states only what exists — no planned surface is claimed here.

---

## 1. Objective

One evidence vocabulary, one record schema, one trust lattice, and the planner that consumes records.
No later spec may re-declare a concept this spec owns.

## 2. What is built

| Package | Contract |
|---|---|
| `workload` | `WorkloadSpec`, DAG stages, `ModelArchSpec` |
| `targets` | `ISATarget` presets, `RuntimeBackend` matrix, `QuantId`, `GpuAdapterSpec` taxonomy |
| `environments` | `EdgeEnvironment`, `RackEnvironment`, derived IT power, >25 % power-drift guard |
| `evidence` | `EvidenceRecord` (schema 0.2), `EvidenceStatus`, trust lattice, `RuntimeStack`, L0 importer, append-only JSONL store |
| `gates` | parity / argmax / grammar / quality gates with a fail-fast chain |
| `ports` | `ServingPort`, `RuntimePort`, `KernelPort`, `ClusterPort`, `EdgePort`, `ExecutionPlane` |
| `simulate` | batch-correct roofline, quant physics, efficiency calibration, greedy P/D partition |
| `serving` | vLLM adapter with a strict flag map |
| `edge` | capability probing, LiteRT-LM session runner, Qualcomm Workbench runner |
| `infra` | `LocalExecutionPlane`, `ModalExecutionPlane` |
| `planner` | 3D dominance, Amdahl ceiling, provenance-partitioned dossier, `recommend()`, CLI |

## 3. Data contracts

- **`EvidenceStatus`** (one enum, ordered): `unverified < arch_ready < modelled < vendor_claim < measured`.
  `min_trust()` is the weakest link across inputs; nothing is silently promoted.
- **`EvidenceRecord`** (schema `0.2`): `id`, `created_at`, `spec_ref`, `layer`, `scope`, `provenance`,
  `source`, `device`, `runtime_stack`, `software`, `workload`, `config`, `metrics`, `quality`, `cost`,
  `controls`, `verdict`.
- **`deterministic_id()`** — a modelled rerun is byte-identical (`created_at = 0.0`), so a dossier diffs.
- **`RuntimeStack`** — the SDK path is part of an edge measurement's identity, not metadata.

**Validators that fail closed:** a `measured` record on an `arch_ready` device, a `measured` record with
no `source`, and a `measured` **L4** record with no `runtime_stack` are each rejected.

## 4. Acceptance gates

Gates are the CI jobs that verify this spec; the release job re-runs all of them.

| Gate | Threshold | Status |
|---|---|---|
| `lint` | `ruff check src tests tools` clean | ✅ |
| `test` | offline suite passes on Python 3.11 / 3.12 / 3.13 | ✅ |
| `G-honesty` | every emitted number is labelled, sourced, bounded, and rerun-stable | ✅ |
| `wheel` | the wheel installs with no extras and imports standalone | ✅ |
| `release` | tag equals package version and all gates pass | ✅ |

## 5. Out of scope

- Serving beyond vLLM (SGLang / ZML / TRT-LLM) — roadmap.
- Kernels, cross-ISA benchmarks, edge SDKs — Specs 01 / 02 / 03.
- Any concept an installed package already defines is imported, never re-declared.
