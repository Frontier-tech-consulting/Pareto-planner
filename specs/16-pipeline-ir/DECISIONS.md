# DECISIONS — Spec 16 (pipeline IR)

Append-only. Each entry: decision, rationale, alternatives rejected.

## 2026-12-09 — the ticket's three vocabularies are replaced by the three the repo publishes

**Decision.** The ticket asked for `stage_kind` (`ingest|preprocess|prefill|decode|infer|postprocess`), `ir_intent`
(`host I/O|CPU transform|GPU compute|GPU memory`) and a free-form `provenance`. The IR uses instead:

| Ticket asked for | IR uses | Mapping |
|---|---|---|
| `stage_kind` | **`StageIntent` v1** (published, with a checked-in JSON artifact) | `ingest` → `ETL`; `infer` is **not** a stage (see the next entry) |
| `ir_intent` | **`StageBound`** (`compute|memory_bandwidth|host_throughput`) | one-to-one, and it already says which efficiency dial a stage fills |
| free-form `provenance` | **`Provenance`** (`measured|modelled|vendor_claim|unverified|arch_ready`) | one-to-one; `unverified` + a number is refused |

**Rationale.** Two vocabularies for the same axis is the drift Spec 15 exists to stop. `ingest` and `etl` are the
same stage; a reader who sees both will assume they differ. `StageBound` already carries the host/accelerator
distinction the ticket wanted from `ir_intent`, and it is consumed by the lowering seam.

**Alternatives rejected.** *Add `ingest`/`infer` to `StageIntent`* (it is a published, additive-only standard —
adding a member for a synonym breaks the one property it has). *Keep `ir_intent` as a second enum* (two enums, two
mappings, and no consumer for either).

## 2026-12-09 — `infer` is a **federation** node, not sugar for prefill + decode

**Decision.** A stage whose inference is executed by several execution domains at once is one node carrying a
`FederationSpec`: members (each with `domain_id`, a `target_key` from `TARGETS`, `share_pct`, `expected_ms`,
`provenance`), an `Arbitration` policy (`static_split | latency | failover | collaborate`), a **named**
`aggregation` (`max | min | primary | sum`) and the resulting `derived_ms`.

**Rationale.** The case that motivated it is an edge datacentre where one inference stage is served by AMD *and*
NVIDIA domains, with an arbitration policy between them. Sugar that expanded to `prefill + decode` would say
nothing about *which* domains execute it, and would conflate two different questions:

- **"Prefill on AMD, decode on NVIDIA"** is **two ordinary nodes with an edge**. The IR already expresses it, and
  keeping it as an edge preserves the fact that the two halves are bound by different physics (compute vs
  bandwidth) and by a KV hand-off that Spec 13 prices.
- **"One stage served by AMD and NVIDIA together"** is the federation, and it is the only shape a federation node
  represents.

**Derived latency is labelled, never silently aggregated.** `aggregation` names the rule, so `derived_ms` is
reproducible by a reader; and the node's provenance is the *weakest* member's (`min_trust`), so one unmeasured
member cannot be averaged into a measured-looking federation.

**Alternatives rejected.** *`.infer()` emits prefill+decode* (hides the federation, which is the whole request).
*Members as child nodes in the same graph* (a federation would then be a second DAG: cycle detection and
topological order would have to reason about two graphs, and a member could appear to depend on its own stage).
*Average the member latencies* (a mean of `max`-bound members is not a latency any request experiences).

## 2026-12-09 — the IR never invents a latency

**Decision.** `expected_ms` is `None` when nothing recorded it, and a numeric value requires a provenance other
than `unverified`. `compile_workload()` therefore produces nodes with `expected_ms=None` throughout, and a test
asserts it.

**Rationale.** The ticket's acceptance criterion says compilation must "preserve all latency figures" — true for
nodes a caller supplied, false for a `WorkloadSpec`, which carries no per-stage latency at all. Filling in a
number from the guardrail-free path would put a fabricated millisecond in a dossier that a reviewer would read as
a measurement.

**Alternatives rejected.** *Default to `0.0`* (a zero is indistinguishable from "free"). *Estimate from the
roofline during compilation* (that is Spec 13's job, and it belongs to pricing, not topology).

## Review register

| # | Date | Reviewer | Scope | Findings | Disposition | Human sign-off |
|---|---|---|---|---|---|---|
| — | — | — | not yet reviewed — the spec precedes the code | — | — | ☐ |

Reviews are recorded here, in one table, as they happen. A review is not closed until the owner signs it.
