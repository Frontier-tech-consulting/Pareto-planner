# Spec 13 — Runtime & middle layer: paged KV sizing, tier break-even, and the lowering seam (slice S2)

**Layer:** L1 (runtime levers) · **Wave:** W1
**Status:** IN PROGRESS
**Home:** `src/paretoplanner/runtime/kv_cache.py` (S2.1) · `src/paretoplanner/environments/hybrid.py` (S2.2) · `src/paretoplanner/targets/dsl_lowering.py` (S2.3) · `tests/test_runtime.py`, `tests/test_hybrid_env.py` (S2.4)
**Tickets:** [#3](https://github.com/Frontier-tech-consulting/Pareto-planner/issues/3) (S2.1), [#4](https://github.com/Frontier-tech-consulting/Pareto-planner/issues/4) (S2.2), [#5](https://github.com/Frontier-tech-consulting/Pareto-planner/issues/5) (S2.3), [#6](https://github.com/Frontier-tech-consulting/Pareto-planner/issues/6) (S2.4)
**Decision log:** [`DECISIONS.md`](DECISIONS.md)
**Gating review:** `gemini-4-neon`, 2026-12-05 (AI Studio transport) — architecture authored by the model, triaged below.

> **Spec number.** The ladder's `04`–`11` are the planned Wave-1 layers and `12` is reserved for the
> TRT-LLM serving adapter ([`00-core/DECISIONS.md`](../00-core/DECISIONS.md) #18). This spec takes the
> next free id, `13`, so it can be indexed without renumbering the roadmap. It delivers slice **S2**.

---

## 1. Problem

`runtime/__init__.py` is a three-line docstring. `simulate/roofline.py` already answers "is this
configuration memory-bound, and does it fit in VRAM at all?" — it computes
`decode_bytes = weights_bytes + batch * ctx * kv_bytes_per_token`, applies the
`weights + batch*ctx*kv <= 0.9 * mem_capacity_gb` gate, and returns `vram_oom` when it fails
(`VRAM_USABLE_FRACTION = 0.90`). What it cannot answer is the next three questions an operator asks
before signing off a deployment:

1. **How much KV actually fits**, in *units a scheduler allocates* — how many PagedAttention blocks,
   not how many gigabytes. A byte total cannot be divided into a page table.
2. **How many concurrent sequences that admits** — the physical concurrency ceiling that the M/D/1
   queueing model needs as an input, rather than the abstract `concurrency` field.
3. **Whether moving a tier's worth of KV across the memory hierarchy is cheaper than recomputing it** —
   the VRAM → host RAM → NVMe spill decision, which is a comparison of two *times* (transfer vs.
   saved prefill), not of two capacities.

Without these, the dossier can label a point "memory-bound" but cannot price the memory subsystem, and
`simulate/partition.py` has no basis to choose between a local prefix cache, a disaggregated KV
transfer, and a recompute. The same gap makes the simulation *generic*: it can model a rack but cannot
distinguish it from a phone.

## 2. The module's role — the memory-economics oracle

This is the system-design core of the slice, written so a product owner and an AI engineer read the
same paragraph.

**The module is the planner's memory-economics oracle.** It is the one place that converts an abstract
architecture plus a concrete silicon target into the three quantities the simulator and the planner
actually consume: how much KV fits (`blocks_per_gpu`), how many sequences that admits
(`max_concurrent_sequences`), and whether a tier move pays (`tier_break_even`). Before it, the planner
could only say *"this is memory-bound"*; with it, the planner can say *"this configuration serves ten
concurrent 4 k sequences, spills warm prefixes to host RAM because that is 21 ms against 102 ms of
recompute, and must not spill to NVMe because that is 153 ms — slower than recomputing."* That
sentence is the product: it is what turns a generic roofline into a simulation of a *specific*
infrastructure setup.

**Why block sizing and the hierarchy are one module, not two.** The spill decision is a coupled
invariant. Whether host RAM is worth using depends simultaneously on the model's exact KV byte density
(`ModelArchSpec.kv_bytes_per_token`), the block granularity (only *full* blocks are cacheable and
movable), the tier's sustained `transfer_gbps`, and the roofline's context-dependent `prefill_tok_s`
(which itself degrades under `O(S²)` attention). Split block sizing from hierarchy traversal and illegal
configurations slip between the two: a tier priced on a partition smaller than one block, or a
full-block rounding cost ignored on one side and counted on the other. One module keeps the arithmetic
in one place and the provenance tag on every number.

**Why the same arithmetic prices a phone and a rack.** The oracle works only over byte density, usable
tier capacities, link bandwidths, and prefill throughput — no vendor branches. A phone NPU presents one
unified LPDDR pool and a slow flash tier: the oracle immediately proves a tight
`max_concurrent_sequences`, rejects on-chip SRAM smaller than one block as
`tier_smaller_than_one_block`, and marks flash `not_worth_spilling`. A multi-GPU node presents HBM, a
PCIe/C2C host-RAM tier, NVMe, and — via S2.2's `HybridEnvironment` — a `WanLink`: the *same equations*
now return `worth_spilling` for shared prefixes and a per-GPU admission cap. `simulate/roofline`
receives admissible batch sizes and active KV read bytes, `simulate/partition` places prefill vs decode
using the tier verdicts, and `planner/core` projects the result onto the 3D frontier with `modelled`
vs `measured` provenance intact.

**What it feeds, named by module.**

| Consumer | What it takes from the oracle | Why it matters |
|---|---|---|
| `simulate/roofline.py` | `blocks_per_gpu`, `max_concurrent_sequences`, active KV read bytes | Turns the abstract `batch`/`concurrency` into a physically admissible number; keeps decode memory-bound honestly |
| `simulate/partition.py` | per-tier `TierBreakEven` verdicts, per-GPU admission cap | Decides collocated vs disaggregated P/D and whether a KV tier is used or a prefix recomputed |
| `planner/core.py` | `feasibility_reason`, `break_even_gbps`, spill verdicts | A point is priced only if the memory subsystem can actually hold it; infeasibility is a named reason, not a zero |
| `environments/` (S2.2) | tier capacities and `transfer_gbps` for RAM/NVMe/WAN | The hierarchy is data, so a new box is a new YAML, not a code path |

## 2a. Delegation aim — edge SLM vs server reasoning, and distributed KV across model categories

Why this module exists, in one line: **to decide how much of a request a small specialised model (SLM)
on the edge can finish, and how much must escalate to a server reasoning model for the extended
thinking trace — and to price the KV that lives on each side and the handoff between them.**

The product runs a request as a *cascade*, not a single model call:

1. the **SLM** runs on-device and either answers directly or produces a draft / partial reasoning trace;
2. a **quality gate** accepts the draft or escalates;
3. on escalation the **server reasoning model** continues the trace, with a much larger, longer-lived KV.

The insight that makes the KV module the right place for this: **the edge device is just another tier
in the same hierarchy.** The edge→server handoff is a `tier_break_even` over the WAN:

- **reuse** the edge's KV (or a compressed form of it) to seed the server's prefix cache, skipping
  server prefill — **legal only when the KV geometry matches** (`num_layers`, `num_kv_heads`, `head_dim`)
  **and `kv_bits` matches**, per the repository's block-reuse invariant; otherwise the server must
  re-prefill from the raw tokens;
- **worth it** iff `transfer_ms_state < server_prefill_saved_ms` — the identical arithmetic as the
  VRAM→RAM→NVMe decision, with the edge as the source tier and the WAN as the link.

So *distributed KV across model categories* means the module prices a **union of tiers across two model
categories**: the SLM's on-device KV, the reasoning model's HBM/RAM/NVMe KV (sharded by tensor / data /
context parallelism), and the WAN link between them — each with its own `KVBlockSpec` and its own
break-even. The planner then chooses a delegation split for a given (edge, cloud, network) setup: what
fraction the SLM finishes, what fraction escalates, and whether the escalated KV is handed off or
recomputed.

The parameters to evaluate, and how each is evaluated:

| Parameter | Unit | How it is evaluated | What it decides |
|---|---|---|---|
| `slm_kv_bytes_per_token` | bytes/token | `KVBlockSpec` of the SLM | Edge residency, SLM concurrent sessions |
| `reason_kv_bytes_per_token` | bytes/token | `KVBlockSpec` of the reasoning model | Server residency, long-trace feasibility |
| `kv_geometry_match` | flag | equality of layers / kv_heads / head_dim | Whether a KV handoff is legal at all |
| `kv_bits_match` | flag | equality of `kv_bits` | Whether a reused block is numerically valid |
| `handoff_state_bytes` | bytes | SLM KV footprint of the shared prefix | What actually moves on escalation |
| `wan_transfer_gbps` / `wan_rtt_ms` | GB/s / ms | S2.2 `WanLink` (measured or `vendor_claim`) | Handoff latency floor |
| `wan_usd_per_gb` | USD/GB | S2.2 `WanLink` | Handoff cost |
| `server_prefill_saved_ms` | ms | `prefix_tokens / server_prefill_tok_s * 1000` | Recompute avoided by reuse |
| `handoff_worth_it` | flag | `transfer_ms < server_prefill_saved_ms` | Hand off vs re-prefill |
| `tp_degree` / `dp_degree` / `cp_degree` | int | server parallelism | KV sharded / replicated / sequence-split |
| `delegation_fraction` | ratio | `1 - escalation_rate` | Share the SLM finishes locally |
| `escalation_rate` | ratio | measured on traffic | Share escalated to the reasoning model |
| `quality_gate_threshold` | score | gate on the SLM draft | Accept the draft vs escalate |

```mermaid
flowchart LR
    R["Request"] --> SLM["Edge SLM: prefill + draft"]
    SLM --> G{"Quality gate: accept?"}
    G -->|"accept"| A["Answer on device"]
    G -->|"escalate"| MODE{"KV handoff mode?"}
    MODE -->|"reuse (geometry + kv_bits match)"| RE["Seed server prefix cache"]
    MODE -->|"recompute (incompatible)"| RC["Server re-prefill from raw tokens"]
    RE --> SRV["Server reasoning model: extended trace, TP/DP/CP KV"]
    RC --> SRV
    SRV --> A2["Answer with reasoning trace"]
    KV["runtime/kv_cache: prices residency + handoff break-even"] -.-> SLM
    KV -.-> MODE
    KV -.-> SRV
```

## 3. Non-goals

- **Implementing the offloader.** This is the arithmetic the planner prices, not a runtime. No KV
  transfer is executed here.
- **A block manager / page table.** No allocation, eviction, or ref-counting is implemented; the
  `stateDiagram` in §6 is the *priced* lifecycle, not a scheduler.
- **Cache-aware routing.** Prefix-hash routing and replica scoring are L3 (Spec 08 roadmap), not this
  slice.
- **A real MLIR/StableHLO backend.** S2.3 is the lowering *seam* (a plugin registry), not a compiler.
- **Network topology beyond one WAN hop.** S2.2 models a single `WanLink`; multi-hop routing is out.
- **Measured tier bandwidths.** Tier `transfer_gbps` defaults are `vendor_claim`/`modelled`; a
  `measured` value may only arrive from `evidence/`, never be asserted here.

## 4. Architecture — where the middle layer sits

```mermaid
flowchart LR
    subgraph Inputs["System inputs"]
        W["WorkloadSpec + ModelArchSpec"]
        T["ISATarget / RuntimeBackend"]
        E["Environment: Edge / Rack / Hybrid tiers"]
        P["TrafficProfile"]
    end

    subgraph Middle["S2 middle layer (this spec)"]
        KV["runtime/kv_cache.py<br/>memory-economics oracle"]
        DSL["targets/dsl_lowering.py<br/>LoweringRegistry"]
    end

    subgraph Sim["Simulation engine"]
        RF["simulate/roofline<br/>batch-correct roofline"]
        PT["simulate/partition<br/>prefill/decode placement"]
    end

    subgraph Plan["Planning and provenance"]
        PL["planner/core<br/>3D Pareto + Amdahl"]
        EV["evidence<br/>trust lattice + schema 0.2/0.3"]
    end

    W -->|"kv_bytes_per_token (_bytes), seq_len_tokens, kv_bits"| KV
    E -->|"vram_capacity_gb, tier_capacity_gb, transfer_gbps"| KV
    T -->|"mem_capacity_gb, mem_bandwidth_gbs, quant_bits"| KV

    W -->|"StageIntent: prefill / decode / etl"| DSL
    T -->|"ISATarget, RuntimeBackend"| DSL
    DSL -->|"LoweredPlan: eff_flops, eff_bw, tile_bytes"| RF

    RF -->|"prefill_tok_s, decode_tok_s"| KV
    KV -->|"bytes_per_block (_bytes), blocks_per_gpu (_blocks), max_concurrent_sequences"| RF
    KV -->|"TierBreakEven: transfer_ms, prefill_saved_ms, verdict"| PT
    RF -->|"prefill_ms (_ms), decode_ms (_ms)"| PT
    E -->|"wan_rtt_ms, wan_bandwidth_gbps, usd_per_gb"| PT
    P -->|"arrival_rate_rps, target ttft/itl constraints"| PL

    PT -->|"PlacementPlan: prefill_tier, decode_tier, kv_spill_tier"| PL
    KV -->|"feasibility_reason: vram_oom / tier_smaller_than_one_block"| PL
    EV -->|"calibrated eff / measured_transfer_gbps (+ provenance)"| RF
    EV -->|"measured_transfer_gbps (+ provenance)"| KV
    PL -->|"provenance-partitioned dossier"| EV
```

## 5. How the tiers cooperate — one worked path

All numbers below are `[modelled]` (derived, not measured), on `L=32, H_kv=8, d_head=128, kv_bits=16,
block_size_tokens=16` → `kv_bytes_per_token = 131 072 B`, `bytes_per_block = 2 097 152 B =
0.002097152 GB`; a `[modelled]` 24.0 GB GPU with 16.0 GB FP16 weights, `usable_vram_fraction = 0.9` →
`5.6 GB` KV budget → `2 670` blocks; `prefill_tok_s = 40 000` from `simulate/roofline`.

```mermaid
sequenceDiagram
    participant Req as TrafficProfile
    participant RF as simulate/roofline
    participant KV as runtime/kv_cache
    participant RAM as Host RAM tier
    participant NVMe as NVMe tier
    participant PT as simulate/partition

    Req->>RF: arrival #11 (shared prefix 4096 tokens = 256 full blocks) [modelled]
    RF->>KV: prefill_tok_s = 40000, weights_gb = 16.0 [modelled]

    Note over KV: kv_bytes_per_token = 2*32*8*128*2 = 131072 B<br/>bytes_per_block = 2097152 B (16 tokens)<br/>VRAM KV budget = 0.9*24 - 16 = 5.6 GB -> 2670 blocks -> 10 seqs

    KV->>KV: seq #11 needs 256 blocks, 110 free -> VRAM full (spill or recompute)
    KV->>KV: prefill_saved_ms = 256 * 0.400 = 102.40 ms [modelled]

    KV->>RAM: tier_break_even(capacity 64 GB, transfer_gbps 25.0, margin 1.15)
    RAM-->>KV: transfer_ms = 21.47 (margined 24.70) < 102.40 -> worth_spilling [modelled]

    KV->>NVMe: tier_break_even(capacity 1000 GB, transfer_gbps 3.5, margin 1.15)
    NVMe-->>KV: transfer_ms = 153.39 (margined 176.40) > 102.40 -> not_worth_spilling [modelled]

    KV->>PT: admission cap 10 seqs in VRAM; warm prefixes spill to RAM; NVMe disabled (recompute)
    Note over PT: decode reads active VRAM blocks each token; idle prefixes spill to RAM only.<br/>At 64k context, O(S^2) drops prefill_tok_s to 12000 -> break_even_gbps 1.57 -> NVMe flips to worth_spilling.
    PT-->>Req: placement: decode (batch<=10) with VRAM+RAM cache; overflow prefill recomputed or moved [modelled]
```

The point of the worked path is the *crossover*: NVMe is the wrong tier for a 4 k prefix at 40 k tok/s
prefill, and the right tier for a 64 k prefix at 12 k tok/s prefill. The oracle prices both without a
code change — that is what "custom simulation of a given infrastructure setup" means.

## 6. State diagrams

### (a) KV block lifecycle across the memory hierarchy

```mermaid
stateDiagram-v2
    [*] --> free : pool initialised (blocks_per_gpu > 0)

    state "free (VRAM pool)" as free
    state "allocated (active seq)" as allocated
    state "cached (full block, VRAM)" as cached
    state "reused (prefix hit)" as reused
    state "spilled (host RAM)" as spilled_ram
    state "spilled (NVMe)" as spilled_nvme
    state "restored (VRAM)" as restored
    state "evicted (discarded)" as evicted
    state "recomputed (prefill)" as recomputed

    free --> allocated : sequence admitted (free_blocks at least ceil(seq_len / 16))
    allocated --> cached : tokens_in_block == 16 and sequence idle / prefix-pinned
    allocated --> evicted : partial block (under 16 tokens) on sequence end

    cached --> reused : prefix hash match in VRAM (transfer_ms = 0)
    reused --> cached : decode step completes

    cached --> spilled_ram : VRAM pressure and RAM verdict == worth_spilling
    cached --> evicted : VRAM pressure and RAM verdict == not_worth_spilling

    spilled_ram --> restored : prefix hit (transfer_ms_ram below prefill_saved_ms)
    spilled_ram --> spilled_nvme : RAM pressure and NVMe verdict == worth_spilling
    spilled_ram --> evicted : RAM pressure and NVMe verdict == not_worth_spilling

    spilled_nvme --> restored : prefix hit (transfer_ms_nvme below prefill_saved_ms)
    spilled_nvme --> evicted : NVMe LRU overflow or TTL expiry

    restored --> reused : block remapped into the active page table
    evicted --> recomputed : later prefix miss triggers prefill
    evicted --> free : slot reclaimed
    recomputed --> allocated : regenerated KV written to VRAM
```

### (b) Tier break-even decision

```mermaid
stateDiagram-v2
    [*] --> measure : receive ModelArchSpec, Target, Environment

    state "measure (collect specs)" as measure
    state "compute blocks (bytes_per_block, blocks_per_gpu)" as compute_blocks
    state "fits VRAM? (weights + batch*ctx*kv at most 0.9*cap)" as fits_vram
    state "infeasible (vram_oom)" as vram_oom
    state "serve from VRAM (fits_in_vram)" as serve_vram
    state "evaluate tier (capacity and bandwidth)" as eval_tier
    state "reject tier (tier_smaller_than_one_block)" as reject_tier
    state "worth spilling? (transfer_ms * margin below prefill_saved_ms)" as worth_check
    state "spill (worth_spilling)" as spill
    state "recompute (not_worth_spilling)" as recompute

    measure --> compute_blocks : kv_bytes_per_token and prefill_tok_s resolved
    compute_blocks --> fits_vram : usable_vram_gb = 0.9 * vram_capacity_gb

    fits_vram --> vram_oom : weights_gb + active_kv_gb above usable_vram_gb
    fits_vram --> serve_vram : active_kv_blocks at most blocks_per_gpu and no spill needed
    fits_vram --> eval_tier : prefix or overflow blocks exceed the VRAM budget

    eval_tier --> reject_tier : tier_capacity_gb * 1e9 below bytes_per_block
    eval_tier --> worth_check : tier_capacity_blocks at least 1

    worth_check --> spill : transfer_ms * safety_margin below prefill_saved_ms
    worth_check --> recompute : transfer_ms * safety_margin at or above prefill_saved_ms

    spill --> [*] : emit TierBreakEven(worth_spilling)
    recompute --> [*] : emit TierBreakEven(not_worth_spilling)
    reject_tier --> [*] : emit TierBreakEven(tier_smaller_than_one_block)
    serve_vram --> [*] : emit VRAM-resident plan
    vram_oom --> [*] : emit infeasible(vram_oom)
```

### (c) Lowering resolution (`targets/dsl_lowering.py`, S2.3)

```mermaid
stateDiagram-v2
    [*] --> request : (isa_target, runtime_backend, stage_intent)

    state "request (target, backend, intent)" as request
    state "resolve (scan LoweringRegistry)" as resolve
    state "lowered (LoweredPlan emitted)" as lowered
    state "miss (LoweringMissError + candidates)" as miss

    request --> resolve : LoweringRegistry.resolve(target, backend, intent)
    resolve --> lowered : plugin.supports(target, backend) -> plugin.lower(intent)
    resolve --> miss : no plugin supports the pair -> list candidate (target, backend) pairs
    lowered --> [*] : hand LoweredPlan to simulate/roofline
    miss --> [*] : fail fast with a named reason and the candidate list
```

## 7. Inputs, outputs and hyperparameters

### (a) Inputs

| Name | Type | Unit | Source |
|---|---|---|---|
| `num_layers` | `int` | layers | `workload/ModelArchSpec` |
| `num_kv_heads` | `int` | heads | `workload/ModelArchSpec` |
| `head_dim` | `int` | elements | `workload/ModelArchSpec` |
| `kv_bits` | `int` | bits | `workload/ModelArchSpec` |
| `kv_bytes_per_token` | `float` | bytes/token | `ModelArchSpec.kv_bytes_per_token` = `2 * L * H_kv * d_head * (kv_bits/8)` |
| `seq_len` | `int` | tokens | `workload/WorkloadSpec` |
| `batch` | `int` | sequences | `workload/WorkloadSpec` / `simulate/partition` |
| `weights_gb` | `float` | GB (10⁹ B) | `ModelArchSpec` + `targets/QuantId` |
| `vram_capacity_gb` | `float` | GB (10⁹ B) | `ISATarget.mem_capacity_gb` |
| `usable_vram_fraction` | `float` | ratio | `simulate/roofline.VRAM_USABLE_FRACTION` (0.90) |
| `tier_capacity_gb` | `float` | GB (10⁹ B) | `environments/` (`EdgeEnvironment`, `RackEnvironment`, S2.2 `HybridEnvironment`) |
| `transfer_gbps` | `float` | GB/s | `environments/` (`DataNode`, PCIe/DDR/NVMe) or `evidence/` (measured) |
| `prefill_tok_s` | `float` | tokens/s | `simulate/roofline` (or `evidence/` measured override) |
| `provenance` | `str` | trust tier | `evidence/` (`unverified < arch_ready < modelled < vendor_claim < measured`) |

### (b) Outputs

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `bytes_per_block` | `int` | bytes | Exact cost of one full PagedAttention block (`kv_bytes_per_token * block_size`). |
| `gb_per_block` | `float` | GB | Decimal GB per block (`bytes_per_block / 1e9`). |
| `kv_footprint_gb` | `float` | GB | Total KV for `batch` at `seq_len`; block-padded when `paged_block_aligned=True`. |
| `blocks_per_gpu` | `int` | blocks | Max blocks in `usable_vram_fraction * vram_capacity_gb - weights_gb`; `0` on `vram_oom`. |
| `max_concurrent_sequences` | `int` | sequences | `floor(blocks_per_gpu / ceil(seq_len / block_size))`. |
| `tier_capacity_blocks` | `int` | blocks | `floor(tier_capacity_gb * 1e9 / bytes_per_block)`. |
| `transfer_ms_per_block` | `float` | ms | `(gb_per_block / transfer_gbps) * 1000`. |
| `prefill_saved_ms_per_block` | `float` | ms | `(block_size / prefill_tok_s) * 1000`. |
| `net_savings_ms_per_block` | `float` | ms | `prefill_saved_ms_per_block - transfer_ms_per_block`; positive favours spilling. |
| `break_even_gbps` | `float` | GB/s | Minimum tier bandwidth for spill parity: `(kv_bytes_per_token * prefill_tok_s / 1e9) * margin`. |
| `worth_spilling` | `bool` | flag | `tier_capacity_blocks >= 1` **and** `transfer_ms * margin < prefill_saved_ms`. |
| `feasibility_reason` | `str` | enum | `fits_in_vram` · `vram_oom` · `worth_spilling` · `not_worth_spilling` · `tier_smaller_than_one_block`. |

### (c) Hyperparameters

| Name | Default | Range | Effect |
|---|---|---|---|
| `block_size` | `16` | `{8, 16, 32, 64}` | PagedAttention page size. Smaller blocks cut internal fragmentation on short sequences; larger blocks amortise DMA/NVMe IOPS but raise the `tier_smaller_than_one_block` floor. Only full blocks are prefix-cacheable. |
| `kv_bits` | `16` | `{4, 8, 16}` | KV quantisation width. Halving it doubles `blocks_per_gpu` and `max_concurrent_sequences` and halves `break_even_gbps`, often flipping a tier to `worth_spilling` — at a quality cost tracked by `planner/core`. A reused block must have been produced under the same `kv_bits`. |
| `usable_vram_fraction` | `0.90` | `[0.75, 0.95]` | Hard VRAM ceiling reserving headroom for activations, CUDA graphs, and allocator fragmentation. Reused from `simulate/roofline.py`, not re-declared. |
| `vram_transfer_gbps` | target-derived | `[50, 8000]` | Local HBM/LPDDR bandwidth for decode KV reads (LPDDR5X ~50–100 GB/s; HBM3e ~8000 GB/s). |
| `ram_transfer_gbps` | `25.0` | `[8, 900]` | Host spill bandwidth (PCIe Gen3–Gen5 to NVLink-C2C). Sets `transfer_ms_per_block` for host-RAM prefix caching. |
| `nvme_transfer_gbps` | `3.5` | `[0.5, 28]` | Sustained block-read throughput for NVMe / RAID / edge UFS. Governs whether cold long-context prefixes spill or recompute. |
| `prefill_tok_s` | roofline-derived | `[50, 500000]` | Effective prefill rate incl. `O(S²)` attention and weights floor. Faster prefill raises `break_even_gbps` and makes recompute cheaper than I/O. |
| `safety_margin` | `1.15` | `[1.0, 1.5]` | Conservatism applied to `transfer_ms` to absorb DMA jitter, link contention, and page-table lock overhead before declaring a tier worth spilling. |

## 8. How the programming levels modularise

The seam that makes the levels composable is S2.3's ZML-style `targets/dsl_lowering.py`. Every pipeline
operation declares a `StageIntent` (`prefill | decode | preprocess | postprocess | etl`); each execution
strategy registers a `LoweringPlugin` keyed by `(ISATarget, RuntimeBackend)`. `simulate/roofline` never
branches on `if target == "cuda"`; it calls `LoweringRegistry.resolve(target, backend, intent)` and
consumes the returned `LoweredPlan`.

The five stage names are **published, not internal**: `paretoplanner.stage-intent` v1.0.0 (artifact
[`stage-intent.v1.json`](stage-intent.v1.json), additive-only). No installed library names all five stages —
vLLM and FlashAttention cover `prefill`/`decode`, Qualcomm Workbench covers `preprocess`/`postprocess`, the
data plane covers `etl` — so one published vocabulary is cheaper than five vendor enums to reconcile. Vendor
semantics stay inside plugins: `standards/kernel_backends.py` maps each vendor's stage API (FlashInfer,
FlashAttention 2/3/4, Torch SDPA) onto the standard and declares which stages it actually serves.

Backend availability is discovered by **distribution**, never by import name: `flash-attn` and
`flash-attn-4` both import as `flash_attn`, so `importlib.metadata` answers *which wheels are installed*
and `find_spec` answers *whether a submodule exists*. A wheel that is installed but does not expose the
symbol still cannot report `technique_verified`.

- **L0 tile programming (Triton / CUDA / ROCm / Metal / NPU):** FlashAttention and GEMM tiling plugins
  lower `prefill`/`decode` into a `LoweredPlan` carrying:
  `eff_flops` and `eff_bw` (the roofline dials), `tile_bytes` (the SRAM/tile ceiling, read from the
  target's `smem_kb` — hardware data, never a constant), `arithmetic_intensity` (left `None` when a
  plugin cannot state it rather than guessed), `technique` plus `technique_verified` (whether the
  declared library symbol resolved to a real callable in the imported package), `kernel_backend` and
  `kernel_generation`. This is where Spec 01's measured kernels enter as `measured` efficiency rather
  than a default.
- **Verification, not assertion.** A plugin may only report `technique_verified=True` after importing
  the package and binding the symbol. An unverified symbol is reported as such in `notes`, and a
  plugin that prices no stage (a kernel DSL such as Triton) is registered `probe_only`, reachable
  through `LoweringRegistry.probe(...)` rather than posing as a stage implementation.
- **Efficiency precedence (S2.3, `simulate/efficiencies.py`):** `calibrated` (≥3 real rows through
  `simulate/calibrate.py`) > plugin basis > backend basis. A plugin may only *name* the technique whose
  bound it reports; it never manufactures uplift. A lowering miss raises `LoweringMissError` rather than
  falling back to a default efficiency, so an unpriceable stage is a named failure, not a quiet zero.
- **Kernel fusion (L0→L1):** fused-operator plugins (RoPE + KV-quant + PagedAttention write; RMSNorm +
  QKV projection) collapse memory round-trips inside the `LoweredPlan` **without touching the roofline
  equations** — the fusion shows up as a changed efficiency, not a special case.
- **Prefill/decode scheduling and ETL (L1–L3):** chunked-prefill and speculative-decode register as
  kernel plugins; the ETL stage is priced from the data plane instead
  (:mod:`paretoplanner.dataplane`), because no GPU capability answers "how fast can this host ingest a
  corpus". A `DataNode` declares its corpora as `pipelines:` — source kind, sink kind, format, transform
  and write disposition — and a real framework adapter executes them: `dlt` (extract/load), Dagster (the
  asset/DAG surface), `google-cloud-bigquery` (warehouse) or `duckdb` (the no-framework baseline). Adding a
  corpus for a new model, a fine-tuned kernel's calibration set, or a post-training benchmark is a
  declaration change in the environment YAML, never a code change. Adapters are optional and resolve by
  distribution: with none installed the node still prices `etl` from its declaration, labelled `modelled`.
- **ETL engagement, then measurement.** A pipeline run counts only when something actually moved: zero
  rows, zero payload bytes or a missing required column raises `EtlNotEngaged` with the reason named, so an
  empty extract cannot be recorded as a fast one. The plan then carries the measured row rate against the
  declared one (`eff_bw`) and the measured host CPU busy fraction (`eff_flops`).

Adding an Apple Silicon Metal backend, a Qualcomm Hexagon NPU, or an Intel OneAPI kernel is a plugin
registration — zero edits inside `simulate/`. The acceptance test for this property is S2.3's: register
a fake chip and assert the simulation output is unchanged and `simulate/` was not edited.

```mermaid
flowchart LR
    SI["StageIntent: prefill / decode / preprocess / postprocess / etl"] --> REG["LoweringRegistry.resolve(target, backend, intent)"]
    TB["(ISATarget, RuntimeBackend)"] --> REG

    REG -->|"supports() match"| P1["L0 tile plugin: Triton / CUDA / Metal / NPU"]
    REG -->|"supports() match"| P2["Fusion plugin: fused KV-quant / FlashAttention"]
    REG -->|"supports() match"| P3["Scheduling / ETL plugin: vLLM / DataNode"]
    REG -->|"no match"| MISS["LoweringMissError (named candidates)"]

    P1 --> LP["LoweredPlan: eff_flops, eff_bw, tile_bytes"]
    P2 --> LP
    P3 --> LP

    LP --> RF["simulate/roofline"]
    RF -->|"prefill_tok_s"| KV["runtime/kv_cache"]
    KV -->|"blocks_per_gpu, max_concurrent_sequences, TierBreakEven"| PT["simulate/partition"]
```

The same arithmetic then prices both ends of the spectrum:

- **Phone NPU (`EdgeEnvironment`):** one unified memory pool → low `blocks_per_gpu`
  (`max_concurrent_sequences` often 1–2); on-chip SRAM smaller than `bytes_per_block` →
  `tier_smaller_than_one_block`; slow flash → `not_worth_spilling`. The partitioner collocates locally
  or shifts overflow over S2.2's `WanLink` while `wan_rtt_ms` and `usd_per_gb` stay inside SLA.
- **Multi-GPU rack (`RackEnvironment` / `HybridEnvironment`):** large HBM plus high-bandwidth host RAM →
  `worth_spilling` for shared prefixes; `simulate/partition` uses `max_concurrent_sequences` per GPU and
  inter-node transfer times to decide when disaggregated P/D beats collocated replicas under M/D/1
  queueing (`rho < 1`).

## 9. Interface — module contract

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

Provenance = Literal["unverified", "arch_ready", "modelled", "vendor_claim", "measured"]
KVFeasibilityReason = Literal[
    "fits_in_vram", "vram_oom", "worth_spilling", "not_worth_spilling",
    "tier_smaller_than_one_block", "incompatible_kv_geometry",
]


@dataclass(frozen=True)
class KVBlockSpec:
    """PagedAttention KV block geometry. Reuses ModelArchSpec.kv_bytes_per_token arithmetic."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_bits: int = 16
    block_size: int = 16

    @property
    def kv_bytes_per_token(self) -> int:
        """2 * num_layers * num_kv_heads * head_dim * (kv_bits / 8)."""
        ...

    @property
    def bytes_per_block(self) -> int:
        """kv_bytes_per_token * block_size (only full blocks are cacheable/movable)."""
        ...

    @property
    def gb_per_block(self) -> float:
        """bytes_per_block / 1e9 (decimal GB, matching simulate/roofline)."""
        ...


@dataclass(frozen=True)
class TierBreakEven:
    """Break-even verdict for spilling one full KV block into a named memory tier."""

    tier_name: str
    tier_capacity_gb: float
    tier_capacity_blocks: int
    transfer_gbps: float
    prefill_tok_s: float
    transfer_ms_per_block: float
    prefill_saved_ms_per_block: float
    net_savings_ms_per_block: float
    break_even_gbps: float
    safety_margin: float
    worth_spilling: bool
    reason: KVFeasibilityReason
    provenance: Provenance = "modelled"


@dataclass(frozen=True)
class HandoffBreakEven:
    """Break-even verdict for handing the edge SLM's shared-prefix KV to the server reasoning model.

    Prices the **whole prefix**, not one block: ``transfer_ms`` and ``server_prefill_saved_ms`` are
    prefix-level, and ``worth_handoff`` is legal only when the two KV geometries and ``kv_bits``
    match. It is a separate type from ``TierBreakEven`` so no prefix-level latency is mislabelled as a
    per-block one and no ``tier_capacity_gb=0.0`` placeholder can be mistaken for a real capacity.
    """

    prefix_tokens: int
    handoff_state_gb: float
    wan_transfer_gbps: float
    transfer_ms: float
    server_prefill_saved_ms: float
    net_savings_ms: float
    break_even_gbps: float
    safety_margin: float
    worth_handoff: bool
    reason: KVFeasibilityReason
    link_name: str = "wan-edge-to-server"
    provenance: Provenance = "modelled"


def kv_footprint_gb(
    spec: KVBlockSpec, seq_len: int, batch: int, *, paged_block_aligned: bool = True
) -> float:
    """KV footprint in decimal GB; rounds up to whole blocks when paged_block_aligned."""


def blocks_per_gpu(
    spec: KVBlockSpec,
    vram_capacity_gb: float,
    weights_gb: float,
    *,
    usable_vram_fraction: float = 0.9,
) -> tuple[int, KVFeasibilityReason]:
    """Fit blocks inside usable_vram_fraction * vram_capacity_gb - weights_gb; named reason on failure."""


def max_concurrent_sequences(
    available_vram_blocks: int, seq_len: int, *, block_size: int = 16
) -> int:
    """floor(available_vram_blocks / ceil(seq_len / block_size)) using active (reserved) blocks."""


def tier_break_even(
    spec: KVBlockSpec,
    tier_name: str,
    tier_capacity_gb: float,
    transfer_gbps: float,
    prefill_tok_s: float,
    *,
    safety_margin: float = 1.0,
    provenance: Provenance = "modelled",
) -> TierBreakEven:
    """worth_spilling iff the tier holds >= 1 block and transfer_ms * margin < prefill_saved_ms."""


@dataclass(frozen=True)
class KVPlan:
    """The oracle's answer for one (spec, target, workload) tuple."""

    spec: KVBlockSpec
    blocks_per_gpu: int
    feasibility: KVFeasibilityReason
    kv_footprint_gb: float
    max_concurrent_sequences: int
    tiers: tuple[TierBreakEven, ...] = ()
    provenance: Provenance = "modelled"


def plan_kv(
    spec: KVBlockSpec,
    *,
    vram_capacity_gb: float,
    weights_gb: float,
    seq_len: int,
    batch: int = 1,
    tiers: tuple[tuple[str, float, float], ...] = (),
    prefill_tok_s: float | None = None,
    usable_vram_fraction: float = 0.9,
    safety_margin: float = 1.0,
    provenance: Provenance = "modelled",
) -> KVPlan:
    """Assemble the full oracle answer; forwards provenance to every tier verdict."""
```

`paretoplanner.runtime` exports `KVBlockSpec`, `TierBreakEven`, `HandoffBreakEven`, `KVPlan`,
`KVFeasibilityReason`, `Provenance`, `USABLE_VRAM_FRACTION`, `kv_footprint_gb`, `blocks_per_gpu`,
`max_concurrent_sequences`, `tier_break_even`, `handoff_break_even`, and `plan_kv`. It also re-exports
the optional vendor config translators from `runtime/integrations.py` (`lmcache_*`, `kvbm_env`,
`nixl_transport`, `describe_integrations`, `NixlTransport`, and the `*_AVAILABLE` flags); those emit
config surfaces only — no scheduler, no allocation, and no I/O is exported.

```python
def handoff_break_even(
    slm_spec: KVBlockSpec,
    reason_spec: KVBlockSpec,
    prefix_tokens: int,
    wan_transfer_gbps: float,
    server_prefill_tok_s: float,
    *,
    safety_margin: float = 1.0,
    provenance: Provenance = "modelled",
) -> HandoffBreakEven:
    """Price handing the edge SLM's shared-prefix KV to the server reasoning model.

    Legal only when the two KV geometries and kv_bits match; otherwise the reason is
    'incompatible_kv_geometry' and the server must re-prefill. Worth it iff
    transfer_ms * safety_margin < server_prefill_saved_ms. link_name='wan-edge-to-server'.
    """
```

### (a) The S2.3 seam — published vocabulary and the lowering contract

```python
# standards/stage_intent.py — published cross-vendor vocabulary (v1.0.0, additive-only)
StageIntent = Literal["prefill", "decode", "preprocess", "postprocess", "etl"]


# targets/dsl_lowering.py
@dataclass(frozen=True)
class LoweredPlan:
    intent: StageIntent
    eff_flops: float
    eff_bw: float
    tile_bytes: int | None            # from the target's smem_kb, never a constant
    arithmetic_intensity: float | None  # None when the plugin cannot state it
    technique: str | None             # the bound technique, e.g. 'flash_attention_3'
    technique_verified: bool          # True only after importing and binding a real symbol
    kernel_backend: str | None
    kernel_generation: str | None     # 'fa2' | 'fa3' | 'fa4'


class LoweringRegistry:
    def register(self, plugin: LoweringPlugin) -> None: ...
    def resolve(
        self, target: ISATarget, backend: RuntimeBackend, intent: StageIntent
    ) -> LoweredPlan: ...
    def probe(self, target: ISATarget, backend: RuntimeBackend) -> ProbeReport: ...


# simulate/efficiencies.py — calibrated > plugin > backend basis
def stage_efficiencies(plan: LoweredPlan) -> dict[StageIntent, float]: ...
```

`resolve` raises `LoweringMissError` naming the miss reason and the candidate plugins it considered; it
never returns a default. A kernel DSL that serves no stage (Triton) is registered `probe_only` and is
reachable through `probe(...)` only. `supports()` is total — a plugin whose wheel or hardware is absent
returns `False` rather than raising — so an uninstalled backend falls through to
`BackendEfficiencyPlugin` instead of failing the plan.

### (b) The data-plane seam — declared pipelines and the ETL plan

```python
# dataplane/spec.py — the declaration a DataNode carries (``pipelines:`` in the environment YAML)
class PipelineSpec(BaseModel):
    engine: str                      # dlt | dagster | duckdb | bigquery
    source_kind: SourceKind          # iterable | filesystem | rest_api | sql_database | bigquery
    source_ref: str                  # table, URL, glob or SQL
    sink_kind: SinkKind              # duckdb | filesystem | bigquery
    sink_ref: str                    # path, bucket URL, project.dataset.table ("" = read-only)
    table_name: str
    file_format: FileFormat          # insert_values | parquet | jsonl | csv (validated per sink)
    write_disposition: WriteDisposition   # append | replace | merge (merge needs primary_key)
    transform_sql: str | None        # must create a table named ``transformed``
    provenance: Provenance

class CorpusSpec(BaseModel):
    name: str; rows_required: int; tokens_per_row: int; seq_len_tokens: int
    bytes_per_row: int; required_columns: tuple[str, ...]

# dataplane/run.py — the measurement
@dataclass(frozen=True)
class EtlRun:
    rows_loaded: int; bytes_loaded: int
    wall_s: float; cpu_s: float; vcpu_count: int
    rows_per_s: float; mb_per_s: float
    cpu_busy_fraction: float | None      # None = unmeasurable, never 0-as-unknown
    engine_elapsed_s: float | None       # the framework's own load time, when it reports one
    columns: tuple[str, ...]
    provenance: Provenance               # always "measured"

def run_etl(spec, rows, *, workdir, vcpu_count=None, corpus=None,
            adapter=None) -> EtlRun: ...   # raises EtlNotEngaged

# dataplane/lowering.py — the plan and the Amdahl verdict
DATA_PLANE_REGISTRY: LoweringRegistry      # ETL only; the ISA registry holds no ETL plugin
EtlLoweringPlugin                          # key="dataplane-etl", supported_intents=(ETL,)

def etl_lowered_plan(node: DataNode, *, run: EtlRun | None = None) -> LoweredPlan: ...
def etl_feeds_the_accelerator(node, corpus, accelerator_tok_s, *, run=None,
                              margin_fraction=0.10) -> FeedingVerdict: ...

# environments/hybrid.py
class DataNode:
    pipelines: tuple[PipelineSpec, ...] = ()      # the declared corpora
    def etl_lowered_plan(self, *, run=None) -> LoweredPlan: ...
```

Three rules make the numbers defensible:

* **Per run, not per table.** Rows are counted for *this* run's load ids — dlt writes `_dlt_load_id` into
  every row (DuckDB) and prefixes each loaded file with the load id (lake) — so a second `append` run
  reports its own rows rather than the destination's cumulative cardinality.
* **The destination, not the staging area.** `job.file_path` is dlt's staging copy; the reported
  destination is the declared DuckDB file or lake root, and lake bytes are the files that run wrote.
* **Observed or labelled, never in between.** `eff_bw` is the measured row rate against the node's declared
  `throughput_rows_s` (clamped to 1, with the unclamped ratio in the note) and `eff_flops` is the measured
  host CPU busy fraction; a run whose CPU clock could not be read raises `unmeasurable_cpu_time` rather than
  reporting a measured 1.0. With no run at all the plan is `modelled` at `1.0`, meaning *the declaration was
  assumed achieved* — stated in the note, because a fabricated 0.8 is indistinguishable from a measurement.

An adapter only claims what it executes. `dlt` refuses `sql_database` (no driver configuration) and any
declaration carrying a `transform_sql`; `merge` is refused everywhere except `dlt` (a load job or a
`COPY` cannot upsert, and mapping it onto an append would duplicate rows); the filesystem reader is chosen
by suffix (`read_parquet` / `read_jsonl` / `read_csv_duckdb`), so a `*.parquet` source is never fed to a
CSV parser. `etl_feeds_the_accelerator` converts the accelerator's
token rate into the row rate the corpus implies and returns `etl_bound | balanced | accelerator_bound`; it
flips only when the data-plane rate changes.

## 10. Data contracts

- **Units in names.** Every numeric field carries its unit: `_ms`, `_gb`, `_blocks`, `_gbps`,
  `_tok_s`, `_bytes`, `_bits`, `_tokens`. A reviewer may reject any field that does not.
- **Reuse, do not re-declare.** `kv_bytes_per_token` and `usable_vram_fraction` come from
  `workload/ModelArchSpec` and `simulate/roofline.py`. A second copy is a drift bug.
- **Provenance on every number.** Tier bandwidths and `prefill_tok_s` default to `modelled`; a
  `measured` value is only admissible from `evidence/` and must carry its `source`.
- **SI gigabytes.** `1 GB = 1e9 B`, matching `simulate/roofline.py`. GiB is never mixed in.
- **Fail closed with a reason.** Every rejection returns a `feasibility_reason` string, never a bare
  `None` or a zero that a caller could mistake for a real value.

## 11. Acceptance gates

| Gate | Threshold |
|---|---|
| **G-kv-arithmetic** | Hand-arithmetic test: `L=32, H_kv=8, d_head=128, kv_bits=16, block=16` → `kv_bytes_per_token == 131_072` and `bytes_per_block == 2_097_152` (exact integers); `kv_footprint_gb` agrees with `ModelArchSpec.kv_bytes_per_token`; no value asserted without an independent hand calc |
| **G-kv-feasibility** | `weights_gb + kv_footprint_gb > 0.9 * vram_capacity_gb` → `vram_oom`; `tier_capacity_gb * 1e9 < bytes_per_block` → `tier_smaller_than_one_block`; `blocks_per_gpu` and `max_concurrent_sequences` match the hand calc (2670 blocks → 10 sequences at 4 k) |
| **G-kv-break-even** | A tier with `transfer_ms * safety_margin >= prefill_saved_ms` returns `worth_spilling is False` and `reason == "not_worth_spilling"`; a fast tier flips to `worth_spilling`; the flip is asserted by changing only `transfer_gbps` |
| **G-kv-units** | 100 % of numeric fields carry unit suffixes; `uv run pytest -q` green (incl. `tests/test_runtime.py`, `tests/test_hybrid_env.py`); `uv run ruff check src tests tools` clean |
| **G-kv-handoff** | Cross-model handoff: mismatched geometry or `kv_bits` returns `reason == "incompatible_kv_geometry"`; a matching pair with a slow WAN returns `not_worth_spilling`; a fast WAN returns `worth_spilling`; the verdict changes only by varying `wan_transfer_gbps` or `server_prefill_tok_s` |
| **G-lower-standard** | `Spec 13 §9 (a)` vocabulary is published: `tests/standards/test_stage_intent_standard.py` pins the five members and their order, asserts the checked-in `stage-intent.v1.json` matches the code, and fails closed on an unpublished intent |
| **G-lower-open** | Adding a plugin requires **no edit inside `simulate/`**: a fake-chip plugin registers, the run succeeds, and the simulation output is byte-identical (`test_registering_a_plugin_needs_no_edit_to_simulate`) |
| **G-lower-miss** | An unsupported `(target, backend, intent)` raises `LoweringMissError` naming the reason and the candidates; `tile_bytes` derives from the target's `smem_kb` and an out-of-range efficiency is rejected (`test_miss_errors_name_the_reason_and_the_candidates`, `test_lowered_plan_carries_the_tile_ceiling_and_optional_intensity`) |
| **G-lower-verify** | `technique_verified` is `True` only after the package imports and the symbol binds; an unverified symbol is reported as unverified, and FlashAttention-4 refuses on hardware below its envelope before any import (`test_technique_is_verified_or_reported_as_unverified`, `test_hardware_envelope_gates_flash_attention_4_before_any_import`) |
| **G-lower-distribution** | Kernel packages are identified by distribution, not import name: a `flash-attn` install does not satisfy `flash-attn-4`, and hardware rank follows the compute-capability envelope (`test_flash_attn_4_is_not_satisfied_by_a_flash_attn_install`, `test_backend_ranking_follows_the_hardware_envelope`) |
| **G-lower-precedence** | `stage_efficiencies` resolves `calibrated` > plugin > backend basis and a miss propagates instead of defaulting; a plugin never reports uplift it did not measure (`tests/simulate/test_simulate_efficiencies.py`) |
| **G-kv-engine** | The block arithmetic agrees with a real engine's allocator: concurrency reproduces vLLM's `kv_cache_max_concurrency` **exactly**, the block count lands within 2 % of `num_gpu_blocks` at the engine-implied non-KV footprint, and the naive weight estimate is *asserted* to over-predict by 20–35 % (`tests/runtime/test_s2_4_engine_cross_check.py`, plus a live re-check behind the `vllm-endpoint` gate) |
| **G-etl-declaration** | A `DataNode` coerces its `pipelines:` either into `PipelineSpec` objects at load and rejects duplicate destination tables and impossible sink/format pairs (`tests/dataplane/test_dataplane_declaration.py`) |
| **G-etl-engagement** | A pipeline run that loads zero rows, zero bytes or misses a `CorpusSpec.required_columns` entry raises `EtlNotEngaged` with a named reason; only a run that moved data becomes `EtlRun(provenance="measured")` (`tests/dataplane/test_dataplane_dlt.py`, `test_dataplane_contract.py`) |
| **G-etl-adapters** | Every adapter is optional and resolves by distribution: an absent distribution yields `available() == False`, `resolve_adapter` raises `not_installed` with the candidate list, and a probe never opens a network connection (`test_dataplane_contract.py`) |
| **G-etl-plan** | `DataNode.etl_lowered_plan()` returns a plan with `intent=ETL`; `eff_bw` and `eff_flops` come from the measurement when a run is supplied, `1.0`/`modelled` when not, and the feeding verdict flips only when the data-plane rate changes (`tests/dataplane/test_dataplane_lowering.py`) |

## 12. Consumers

- **`simulate/roofline.py`:** replaces the abstract `batch`/`concurrency` with a physically admissible
  `max_concurrent_sequences`, and reads the KV budget as blocks rather than a byte total.
- **`simulate/partition.py`:** uses per-tier `TierBreakEven` verdicts to decide collocated vs
  disaggregated prefill/decode and whether a prefix is spilled or recomputed.
- **`planner/core.py`:** carries `feasibility_reason` and the spill verdict into the dossier so an
  infeasible point is a named reason, not a missing row.
- **`environments/hybrid.py` (S2.2):** supplies the RAM/NVMe/WAN tier data the oracle prices.
- **`targets/dsl_lowering.py` (S2.3):** supplies the `LoweredPlan` efficiencies the roofline consumes.
- **Meghdoot / Sarthi:** the tier break-even is the number that decides whether a long system prefix is
  kept warm on host RAM or recomputed — the same decision their serving images make at runtime.

## 13. Review — `gemini-4-neon`, 2026-12-05

The architecture, the four Mermaid diagrams, the input/output/hyperparameter tables, and the module
contract in §2–§9 were authored by `gemini-4-neon` (AI Studio transport, `GEMINI_API_KEY`) from the
ticket, the sibling S2 tickets, and the framework contract. The model's worked path was then verified
against the repository formula by hand (§5 numbers reproduce exactly: `131 072 B/token`,
`2 097 152 B/block`, `2670` blocks, `10` sequences, `102.40 / 21.47 / 153.39 ms`). Full triage in
[`DECISIONS.md`](DECISIONS.md).

## 14. Open questions

1. **Where do RAM/NVMe tier bandwidths live?** Proposed: on S2.2's `DataNode`/`WanLink`, with the oracle
   taking them as arguments. Resolve before S2.1 lands so the oracle has no environment import.
2. **Is `block_size` a workload knob or a target default?** Proposed: workload `config`, default 16, so
   the same model can be priced at 8 and 32 blocks in one sweep.
3. **Does `simulate/roofline` keep its own `0.9` literal or import it?** Proposed: the oracle exposes
   `usable_vram_fraction` and the roofline imports it, so the two cannot drift.

## 15. References — papers behind the design

Every parameter default, benchmark shape, and algorithm in this spec is anchored to a paper in
[`REFERENCES.md`](REFERENCES.md), found with the `alphaxiv` skill on 2026-12-05. The headline anchors:

- **S2.1** — `block_size=16` and swap-beats-recompute: PagedAttention (arXiv:2309.06180); sink-pinned
eviction: StreamingLLM (2309.17453); differential K/V quantisation and temporal tiers: TTKV
(2604.19769); effective (fragmentation-aware) transfer bandwidth: PulseInfer (2609.34555); a CXL
tier that computes: 2511.00321; the negative result that eviction *scoring* is low-signal: Random
Attention (2609.03430); agentic reuse is structural, not LRU: PBKV (2605.06472).
- **S2.2** — the edge-draft/cloud-target cascade and scalar-only handoff: AceSpec (2609.02514);
dynamic split point: DySCo (2610.08268); prefill/decode format split with the KV cache as the
boundary: Disaggregated Quantization (2609.26333); dynamic P/D ratio: FluidPD (2610.06917);
distributed position-independent caching: Nebula (2611.09474).
- **S2.3** — multi-level lowering with layout encoding: ML-Triton (2503.14985); distributed kernels
and comm overlap: Triton-distributed (2504.19442); `linalg.generic` mega-kernel fusion for the NPU
plugin: Hexagon-MLIR (2602.19762); AI lowering as a registered backend: AI-as-Compiler (2609.36800).
- **Cross-cutting** — retrieval as a first-class stage: RAGO (2503.14649); geo-distributed RAG:
GRaSP (2610.26938); the small-orchestrator delegation economics: ToolOrchestra (2511.21689).

**Provenance.** All quoted figures are `vendor_claim` and never enter a `measured` frontier; they set
defaults, choose benchmark shapes, and sanity-band our own measurements.

## 16. Hardware-agnostic integration — the seam map

S2.3's `LoweringRegistry` is one of **eight portable seams** the ecosystem has already converged on.
Wrapping the seams (not the vendors) is what lets the same programming pattern run across every
hardware configuration without a vendor branch in `simulate/`. The full library map, the eight seams,
the adapter contract, the gap analysis against `targets/gpu_adapters.py`, and the build plan are in
[`docs/research/hardware-agnostic-integration.md`](../../docs/research/hardware-agnostic-integration.md).

| # | Seam | Portable contract | Adapters to add (S2.3-adjacent) |
|---|---|---|---|
| 1 | Graph / IR | StableHLO + PJRT/IFRT | `xla-pjrt`, `zml`, `iree`, `max-graph`, `pallas` |
| 2 | Kernel / DSL | Triton (+ Gluon), HF `kernels` | `triton-gluon`, `cutlass`, `ck-tile`, `mojo`, `hf-kernels` |
| 3 | Attention backend | pluggable `Backend` | `flashinfer`, `aiter`, `zml-attn` |
| 4 | KV transfer / offload | connectors + block manager | `lmcache`, `kvbm`, `hicache` |
| 5 | Serving / API | OpenAI-compatible | `openai-http`, `tensorrtllm`, `max-serve` |
| 6 | Transport / fabric | NIXL / RDMA / EFA / NVLink | `nixl` (first-class) |
| 7 | Routing | EPP / InferencePool | `epp-router` |
| 8 | Verification | roofline / parity gates | `sol-execbench`, `kernelguard` |

**Two archivals that change the map:** IPEX-LLM (archived 2026-01-28) is not a target — Intel routes
through llama.cpp-SYCL / OpenVINO / ZML-oneAPI; JetStream (archived 2026-02-01) is replaced by
`tpu-inference`. The adapter contract (`SeamAdapter`) extends `GpuAdapterSpec` with a `seam` field and
an optional `lower()` hook, so a new vendor is one adapter, not a simulator edit.
