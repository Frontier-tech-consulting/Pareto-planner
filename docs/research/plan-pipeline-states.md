# The plan pipeline — states, transitions, and where the stack interacts

Two diagrams and a plain-language walkthrough. The first is the **command's own state machine** (what
`paretoplanner plan` is doing at each moment, and what can reject it). The second is the **physical stack** the
plan is pricing: phone → WAN → GPU pool → data plane, with the two boundaries where a number can be lost.

Everything below is implemented; the diagrams name the files that hold each state.

## 1. The command: `plan --environment --plot --render`

```mermaid
stateDiagram-v2
    [*] --> Parsing: paretoplanner plan …

    Parsing --> Loaded: flags valid<br/>(argparse)
    Parsing --> Rejected: unknown flag / missing --workload

    Loaded --> Simulated: --environment given<br/>simulate(workload, env)
    Loaded --> Merged: no --environment<br/>(store records only)

    Simulated --> Simulated: candidate skipped<br/>(named reason recorded)
    Simulated --> MergeFailed: every candidate skipped
    Simulated --> Merged: records from both tiers

    Merged --> Frontier: build_plan_dossier()
    Frontier --> Gated: a recommendation exists
    Frontier --> Unpriced: no point has cost+latency
    Frontier --> Refused: no record at all

    Gated --> Emitted: measured,<br/>or --allow-modelled
    Gated --> Blocked: modelled-only<br/>and no --allow-modelled

    Emitted --> [*]: exit 0<br/>--out / --plot / --render written
    Blocked --> [*]: exit 3<br/>(dossier still written, recommendation null)
    Unpriced --> [*]: exit 4<br/>(render refuses an empty plot)
    Refused --> [*]: exit 2<br/>("pass --environment")
    MergeFailed --> [*]: exit 4<br/>(every skip reason printed)
    Rejected --> [*]: exit 2
```

### What each state means, what object it produces, and where the rule comes from

A state in the diagram is only worth drawing if it corresponds to a named object and a rule that somebody can
check. The last column is the honest part: two of these rules are **not** in any spec, and saying so is more
useful than implying they were designed in one.

| State | The object it produces | Rule, and where it is stated |
|---|---|---|
| **Parsing** | an `argparse.Namespace` | no rule beyond `argparse`; flags are declared in `src/paretoplanner/planner/cli.py` |
| **Loaded** | a `WorkloadSpec` + an open `EvidenceStore` | `specs/00-core/SPEC.md` §2 (`workload`, `evidence`); the store is append-only JSONL per §3 |
| **Simulated** | `list[EvidenceRecord]`, all `modelled`, plus one `CandidateOutcome` per node | `specs/00-core/SPEC.md` §2 (`simulate`) and §3 (`deterministic_id`, `min_trust`); the per-candidate skip reason is from ticket #14 / the `simulate` command, recorded in `src/paretoplanner/simulate/engine.py` |
| **Merged** | `tuple[EvidenceRecord]`, one per id | **No spec.** The rule — *merge by `record.id`; on a collision the higher trust tier wins via the `EvidenceStatus` ordering* — is stated in `specs/00-core/DECISIONS.md` (2026-12-09 entry) and implemented in `src/paretoplanner/planner/cmd_plan.py::merge_records`. The ticket line ("runs simulate in-process, merges, then plans") said *that*, not *how* |
| **Frontier** | `PlanDossier.measured_frontier` / `.modelled_frontier` / `.unscored` / `.dominated` / `.excluded` | `specs/00-core/SPEC.md` §2: *"3D dominance, Amdahl ceiling, provenance-partitioned dossier, `recommend()`, CLI"*; §3 fixes the trust lattice that partitions it. Which records may enter the measured frontier is set by `specs/00-core/DECISIONS.md` rows 4 (`unverified` excluded), 12 (`unscored` bucket, never a silently empty frontier) and 19 (`kernel_l0` routed to the Amdahl ceiling, not the frontier) |
| **Gated** | the `recommendation` field, or `None` + `recommendation_reason` | `specs/00-core/DECISIONS.md` row 13: *"The opt-in gate moves into the library: `recommend(..., allow_modelled=False)` returns `None` rather than a modelled pick. The CLI flag wires straight to it, so Python consumers cannot bypass it."* The preference order is documented in `src/paretoplanner/planner/core.py::recommend` |
| **Emitted** | dossier JSON, SVG, Markdown | JSON shape: `docs/results/…` dossiers and `src/paretoplanner/planner/cmd_plan.py::build_document`; presentation in `src/paretoplanner/planner/render.py` (no spec governs the file format) |
| **Exit codes** (`2` / `3` / `4`) | `ExitCode` | **No spec.** Declared in `src/paretoplanner/planner/cli_support.py` and recorded in the same `DECISIONS.md` entry — a script depends on them, so they are documented even though no spec drafted them |

**Why the distinction matters.** `Frontier` and `Gated` are spec'd behaviour: 00-core names the 3D dominance and
provenance partition, and three decision rows fix exactly which records may appear where. `Merged` and the exit
codes are **not** — they were decided while building the CLI, and the only reason they now have a citation is
that this note created one. If a future reader assumes "it is in the spec", they will look for a rule that never
existed there.

### The three ways it can stop, and why they are different exit codes

| Exit | Meaning | Why it is not the same as the others |
|---|---|---|
| `2` | *you asked for something that is not there* — no records, an unreadable file | a usage error; a script should fix its arguments |
| `3` | *the answer exists but may not be emitted* — every feasible point is `modelled` and `--allow-modelled` was not given | the gate, not a failure: the dossier is still written with `recommendation: null` |
| `4` | *the hardware says no* — no candidate survived, or nothing has both a cost and a latency to plot | a physical answer; retrying with the same input will not change it |

**Why the gate is `3` and not `2`:** `2` means "your request was malformed". A modelled-only frontier is a
well-formed request with an untrustworthy answer, and a script needs to tell those apart.

## 2. The stack the plan prices

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Phone

    state "Phone (edge tier)" as Phone {
        [*] --> Idle
        Idle --> Prefill: prompt arrives<br/>QNN w8a8, Hexagon HTP
        Prefill --> Decode: first token emitted
        Decode --> Idle: last token / timeout
        Prefill --> Skipped: numerics not priceable<br/>(unmapped_edge_numerics)
    }

    Phone --> Wan: tokens (not KV)<br/>55 ms RTT, 0.125 GB/s
    state "WAN hop" as Wan {
        [*] --> Crossing
        Crossing --> Crossing: retransmit / queue
    }

    Wan --> Cloud: escalated request
    state "GPU pool (cloud tier)" as Cloud {
        [*] --> Queued
        Queued --> PrefillC: batch admitted<br/>fp8-e4m3, L4 or H100
        PrefillC --> DecodeC: TTFT
        DecodeC --> Queued: stream complete
        Queued --> Dropped: rho ≥ 1<br/>(queue_unstable)
    }

    Cloud --> Data: corpus / eval rows
    state "Data plane" as Data {
        [*] --> Ingest: dlt pipeline
        Ingest --> Landed: rows + bytes written
        Ingest --> NotEngaged: zero rows / missing columns
    }

    Data --> [*]
    Cloud --> [*]
```

### The two places a number disappears

1. **Phone → WAN.** The phone's KV cache is **not** shipped: the geometry differs from the cloud model, so the
    handoff is refused (`incompatible_kv_geometry`) and the cloud re-prefills. On a 1.9 MB/s link the transfer
    would take 34.7 s against 0.8 s of re-prefill — so tokens cross, not cache. This is why the cascade prices
    a *re-prefill* on escalation, not a transfer.
2. **Cloud → data plane.** A pipeline that loads zero rows has not produced a corpus, so the record is refused
    (`EtlNotEngaged`) rather than priced. The ETL stage only binds for corpora in the tens of millions of rows.

### How a state becomes a row in the report

| Report column | Comes from | Can it be wrong? |
|---|---|---|
| `tok/s/dev` | the roofline for that device, **per device** | yes — it is `modelled` until a probe replaces it |
| `ttft_ms`, `itl_ms` | the same roofline (queueing included) | yes — same reason |
| `usd/1M` | that tier's **own** declared capex, amortised over its own devices | absent (`-`) when the tier declares no cost; never `0` |
| `tier` | `cascade_tier` on the record | no — it is a tag, not a measurement |
| `provenance` | the record's trust tier | no — it is the label the gate reads |

## 3. A worked run, in words

```
paretoplanner plan --workload w.yaml --evidence empty.jsonl \
    --environment examples/fleet-qualcomm-edge-cloud.yaml \
    --out plan.json --plot plan.svg --render plan.md
```

1. **Loaded** — the workload parses; the store is empty, which is allowed *because* `--environment` will
   produce records.
2. **Simulated** — 100 handsets (two models) and two GPU pools are priced. Every candidate is evaluated; had
   one declared activations we cannot price, it would appear as a skip with the reason.
3. **Merged** — nothing was in the store, so the pool is the projection.
4. **Frontier** — H100 dominates on cost *and* latency; the phones are dominated, which is the finding.
5. **Gated** — the only point is `modelled`, so the recommendation is refused: **exit 3**, dossier written with
   `recommendation: null`.
6. **Emitted** — `plan.svg` (hollow markers for projections, solid for measurements), `plan.md` (the memo that
   repeats the refusal in prose).

Re-running with `--allow-modelled` performs the same steps and exits **0**.

## 4. What the diagrams deliberately omit

- **No retries or backoff** are modelled; a queue either admits a request or is unstable.
- **No multi-turn state** — each request is independent, so there is no session state to draw.
- **No KV-cache lifecycle** across tiers; that is `src/paretoplanner/runtime/kv_cache.py` and Spec 13 §6(a), where the states are
  *resident → spilled → recomputed*.
