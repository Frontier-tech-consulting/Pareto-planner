# Spec 16 — Pipeline IR: the typed topology of an end-to-end inference pipeline

**Layer:** L1–L2 (topology between data plane and simulator) · **Wave:** W1
**Status:** IN PROGRESS · 7 gates, all pending — the contract exists before the code, which is the point
**Home:** `src/paretoplanner/pipeline/` (new package: `ir.py`, `builder.py`)
**Ticket:** #7 (S3.1)
**Neighbours:** Spec 15 (ISA/backend vocabulary), Spec 13 (KV, lowering seam), Spec 02 (benchmark matrix),
Spec 14 (e2e scenarios), `dataplane/` (ETL execution)

> **Why this spec exists.** The planner prices a *stage* and then a *node*; it has never held a description of the
> pipeline those stages form. So a bottleneck upstream of the GPU — ingestion, tokenisation, host post-processing —
> is invisible, and so is the case this spec was extended for: **one inference stage executed by several federated
> domains at once** (an edge datacentre running AMD *and* NVIDIA, arbitrating between them).

---

## 1. Problem

Three symptoms:

1. `WorkloadSpec.stages` is not a pipeline. Its `kind` is a **port** kind (`serving|runtime|kernel|cluster|edge`),
   so nothing records that tokenisation precedes prefill or that post-processing follows decode.
2. There is no place to say "this stage runs on two vendors at once". `simulate/partition.py` splits *prefill from
   decode*; it cannot express one stage replicated or arbitrated across an AMD and an NVIDIA domain.
3. The dossier reports an aggregate latency, so a reviewer cannot see **which stage** dominates.

## 2. What this spec owns

| Owns | Not owned |
|---|---|
| The **topology**: typed nodes, explicit edges, topological order | **Stage placement** — which device runs a node (Spec 13, `simulate/partition.py`) |
| The **port contract** between nodes (`PortKind`) | **Costing** — a node's price (Spec 13 roofline) |
| **Declared** per-node latency and its provenance | **Measurement** — where a latency came from (Spec 14 probes) |
| The **federation** of one stage across several execution domains, and its arbitration | The **ETL declaration** and its execution (`dataplane/spec.py`) |

**Vocabulary is borrowed, never re-declared.** `intent` is the published `StageIntent` v1
(`prefill|decode|preprocess|postprocess|etl` — so *ingest* is `etl`); `bound` is the published `StageBound`
(`compute|memory_bandwidth|host_throughput`); `provenance` is the published `Provenance`. Only `PortKind` is new.

## 3. Data contracts

```python
class PortKind(StrEnum):            # new: nothing in the repo names what crosses an edge
    BYTES = "bytes"; TENSOR = "tensor"; TOKEN_IDS = "token_ids"
    KV_CACHE = "kv_cache"; STRUCTURED = "structured"
    ANY = "any"                     # declared wildcard: a multi-input stage (decode reads KV + tokens)

class Arbitration(StrEnum):         # how federated members decide who serves a token / a request
    STATIC_SPLIT = "static_split"   # declared shares; latency = max(member), throughput summed
    LATENCY = "latency"             # the fastest member serves; latency = min(member)
    FAILOVER = "failover"           # the primary serves; a peer only on failure
    COLLABORATE = "collaborate"     # members split one request's work (prefill here, decode there)

class FederationMember(BaseModel):  # frozen
    domain_id: str                  # "edge-amd", "cloud-nvidia"
    target_key: str                 # a key of targets.TARGETS — validated, never invented
    share_pct: float                # 0 < share <= 100
    expected_ms: float | None
    provenance: Provenance

class FederationSpec(BaseModel):    # frozen — attached to ONE stage
    arbitration: Arbitration
    members: tuple[FederationMember, ...]   # >= 2 for a federation
    aggregation: Literal["max", "min", "primary", "sum"]  # named, so a reader knows how derived_ms was made
    derived_ms: float | None

class PipelineStageIR(BaseModel):   # frozen
    id: str
    intent: StageIntent
    bound: StageBound
    input_kind: PortKind
    output_kind: PortKind
    expected_ms: float | None       # None = not recorded; a number requires a provenance
    provenance: Provenance
    upstream_ids: tuple[str, ...] = ()
    federation: FederationSpec | None = None
```

**Errors are a hierarchy, and it inherits the real vendor classes.** `pipeline/errors.py` defines
`PipelineIRError` (carrying a named `reason`) with a family per failure kind — `TopologyError`,
`PortContractError`, `ProvenanceError`, `FederationError`. `pipeline/vendor_errors.py` **imports the exception
classes from torch, vLLM and Triton themselves** (never re-declaring their names) and `PipelineIRError` inherits
the ones installed here, ordered so Python's C3 linearization accepts them. The classes are also used in the
other direction: `classify(exc)` maps a real vendor failure to the pipeline reason it corresponds to, and
`owner_of(reason)` says which spec handles it. See `DECISIONS.md` for the failure register.

**The federation is the `infer` node.** It is not sugar for `prefill + decode`: it is *one* stage executed by
several domains, and it carries the members, the arbitration policy and the aggregation. Two consequences, both
deliberate:

- **Pipeline-splitting across vendors is not a federation.** "Prefill on AMD, decode on NVIDIA" is two ordinary
  nodes with an edge (`prefill → decode`); the IR already expresses it, and a federation node would hide the two
  different physics. A `COLLABORATE` federation exists for the case where *one* stage's work is divided.
- **A federation is not a second graph.** Members live inside the node, so cycle detection and topological order
  stay a property of nodes only. A federation cannot contain a stage that depends on it.

**Derived latency is labelled, never silently aggregated.** `aggregation` names how `derived_ms` was produced
(`max` for a static split, `min` for latency arbitration, `primary` for failover, `sum` for collaborate), and the
node's `provenance` is the **weakest** member provenance (`evidence.min_trust`) — one unmeasured member makes the
whole federation unmeasured.

## 4. Behaviour

- `compile_workload(workload: WorkloadSpec) -> tuple[PipelineStageIR, ...]` — synthesises the canonical chain for a
  serving workload (`etl? → preprocess → prefill → decode → postprocess`), wires the sequential edges, and sets
  `expected_ms=None` with `provenance="modelled"` throughout. **It never invents a latency**; the AC's "preserve
  latency figures" applies to nodes a caller supplied.
- `PipelineBuilder` — `.data(...).preprocess(...).prefill(...).decode(...).postprocess(...)` wire sequentially;
  `.infer(members=[...], arbitration=...)` adds the federation node; `.depends_on(id, [...])` overrides an edge for
  a branching DAG; `.build()` returns the topological tuple; `.to_workload_spec()` exports a `WorkloadSpec`.
- Validation, each with a **named** reason: `duplicate_stage_id`, `dangling_edge` (naming both ids),
  `cycle_detected` (printing `a -> b -> a`), `port_kind_mismatch` (an edge whose payload the downstream stage
  does not accept; `PortKind.ANY` on either end is the declared escape hatch), `unlabelled_latency`
  (`expected_ms` with `provenance="unverified"`), `federation_needs_members` (< 2), `federation_share_total`
  (static split not ≠ 100 ± 0.5), `unknown_federation_target` (a `target_key` not in `TARGETS`).

## 5. Acceptance gates

Eight gates. The contract precedes the implementation, so the ladder says `IN PROGRESS`.

| Gate | Threshold | Status |
|---|---|---|
| **G-ir-model** | `PipelineStageIR` is frozen, `intent`/`bound`/`provenance` are the published enums, and a numeric `expected_ms` without a provenance raises `unlabelled_latency` rather than defaulting | ⛔ pending |
| **G-ir-edges** | Duplicate id, dangling edge and cycle each raise with the offending names (`cycle_detected` prints the full path); an edge whose payload the downstream does not accept raises `port_kind_mismatch`; a valid branching DAG returns a topological order where every `upstream_id` precedes its dependent | ⛔ pending |
| **G-ir-roundtrip** | `model_dump_json()` → `model_validate_json()` yields an identical structure, including the federation, with no type loss (pinned as a golden digest) | ⛔ pending |
| **G-ir-compile** | `compile_workload` on a shipped example produces the canonical chain with **every** `expected_ms is None` and `provenance="modelled"` — asserted, so nobody later "helpfully" fills in a number | ⛔ pending |
| **G-ir-federation** | A federation with two members from different vendors resolves; `derived_ms` matches the named aggregation; the node's `provenance` equals `min_trust(*member_provenances)`; a static split whose shares do not sum to 100 raises `federation_share_total` | ⛔ pending |
| **G-ir-dossier** | The dossier document carries `pipeline_ir` (nodes, edges, port kinds, provenance) plus a stage breakdown of host vs accelerator milliseconds; a dossier built from a defective IR refuses with the same named error | ⛔ pending |
| **G-ir-vendor-errors** | `pipeline/vendor_errors.py` imports each vendor exception class from the package that defines it (no re-declared names); the dotted paths load in an environment where the package is installed; `PipelineIRError`'s bases are a C3-consistent linearization of the installed vendor classes; `classify()` maps a real vendor failure to a pipeline reason. Exercised on Linux by `tools/probe_ir_vendors_modal.py` (torch 2.10, vllm 0.19.1, triton 3.6 — 16/16 loaded) | ⛔ pending |
| **G-ir-boundaries** | `pipeline/` contains no vendor branch (`check_no_vendor_branches.py` covers it) and no placement logic — `simulate/partition.py` is unchanged by this ticket | ⛔ pending |

## 6. Non-goals

- **Placement.** Which device executes a node is Spec 13's partitioner; this spec only says what the nodes are.
- **Execution.** The federation is priced, not run: no scheduler, no cross-vendor transport. A `COLLABORATE`
  federation records that work is split; whether the split is *feasible* is Spec 13's KV/hand-off arithmetic.
- **Latency discovery.** Every number here is declared and labelled; measurement is Spec 14's.
- **A second vocabulary.** `intent`, `bound` and `provenance` are reused from Spec 15/13, not re-declared.

## 7. Boundary with the neighbours

| Concern | Owner |
|---|---|
| Node/edge topology, `PortKind`, declared latency + provenance, federation + arbitration | **this spec** |
| Stage vocabulary (`StageIntent` v1) and its artifact | Spec 15 / Spec 13 |
| Which device runs a node; prefill/decode split; KV hand-off | Spec 13 (`simulate/partition.py`, `runtime/kv_cache.py`) |
| ETL declaration and its measured rows/s | `dataplane/` |
| What a stage costs | Spec 13 roofline |
| What a stage measures on real hardware | Spec 14 |
