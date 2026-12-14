# Steering — what this project is, and what it must never do

> Steering docs are loaded into an agent session, unlike a `CONTRIBUTING.md` nobody opens. Each line below has a
> reason, because "we use Postgres because payment records need ACID" survives three sessions and "use Postgres"
> does not. **Nothing here duplicates `specs/`** — the ladder is the source of truth, this file points at it.

## What ParetoPlanner is

A co-design and planning framework: it **prices and measures** whole inference pipelines (ETL → preprocess →
prefill/decode → postprocess) across GPU, CPU, WAN and edge, and emits a cost-normalised Pareto frontier. It is
**not** a runtime, a scheduler, or a kernel library — it delegates to vLLM/SGLang/LLMD/llama.cpp/Magni and prices
what they do.

**Why that matters to an agent:** if a task reads as "make inference faster", the work is *measuring* or
*pricing* faster, not writing a kernel or a server. Two things follow, and both have bitten:

- A number without a provenance label does not ship. `measured` means a probe produced it in this repo;
  `vendor_claim` means the vendor published it; `modelled` means our arithmetic. `tools/check_provenance_honesty.py`
  is a CI gate, not a style preference.
- A frontier is a *decision*, so it must show which points are projections. A chart with filled markers for
  modelled points is the single worst artefact this repo can produce.

## Where the truth lives

| Question | Answer lives in | Enforced by |
|---|---|---|
| What must this layer do, and how do we know? | `specs/NN-*/SPEC.md` (gate table) | `tools/check_spec_index.py` |
| Why was a decision made, what was rejected? | `specs/NN-*/DECISIONS.md` (append-only) | review discipline |
| What is currently being built? | the ticket + its `Refs: #N` commits | `.githooks/pre-push`, CI `process` |
| What are the working rules? | `CONTRIBUTING.md` | review |

**Never** create a second spec tree (no `.specs/`, no `.ai/sdd/specs/`). `specs/README.md` says the ladder is the
source of truth, and two sources is how a project starts arguing with itself.
