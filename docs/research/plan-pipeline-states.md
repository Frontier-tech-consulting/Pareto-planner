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

### What each state means

| State | What has happened | Where it lives |
|---|---|---|
| **Parsing** | flags are read; nothing has been computed | `src/paretoplanner/planner/cli.py` |
| **Loaded** | the workload YAML parses; the evidence store is open | `src/paretoplanner/planner/cmd_plan.py` |
| **Simulated** | the environment is priced in-process, **per candidate**, and every candidate that was dropped is recorded with the engine's own reason (`queue_unstable: rho=9.15`, `unmapped_edge_numerics: …`) | `src/paretoplanner/simulate/engine.py` |
| **Merged** | stored and simulated records are merged **by id**; on a collision the **measured** record wins | `src/paretoplanner/planner/cmd_plan.py::merge_records` |
| **Frontier** | dominance is computed; each point keeps its provenance tier | `src/paretoplanner/planner/core.py` |
| **Gated** | the recommendation is checked against the trust rule | `src/paretoplanner/planner/core.py::build_plan_dossier` |
| **Emitted** | dossier JSON, SVG, Markdown | `src/paretoplanner/planner/cmd_plan.py`, `src/paretoplanner/planner/render.py` |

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
