# Spec 16 — Pipeline IR: the typed topology of an end-to-end inference pipeline

**Layer:** L1–L2 (topology between data plane and simulator) · **Wave:** W1
**Status:** IN PROGRESS · 10/10 gates green — awaiting human review on PR #58
**Home:** `src/paretoplanner/pipeline/` (`ir.py`, `builder.py`, `dialect.py`, `lowering.py`)
**Ticket:** #7 (S3.1)
**Neighbours:** Spec 15 (ISA/backend vocabulary), Spec 13 (KV, lowering seam), Spec 02 (benchmark matrix),
Spec 14 (e2e scenarios), `dataplane/` (ETL execution)

> **Why this spec exists.** The planner prices a *stage* and then a *node*; it has never held a standard description of the pipeline those stages form. So a bottleneck upstream of the GPU — ingestion, tokenisation, host post-processing — is invisible, and so is the case this spec was extended for: **one inference stage executed by several federated domains at once** (an edge datacentre running AMD *and* NVIDIA, arbitrating between them). The interoperability layer is **torch.export IR** for graph/value alignment and **MLIR** for dialect/conversion/legalization discipline.

---

## 1. Problem

Four symptoms:

1. `WorkloadSpec.stages` is not a pipeline. Its `kind` is a **port** kind (`serving|runtime|kernel|cluster|edge`), so nothing records that tokenisation precedes prefill or that post-processing follows decode.
2. There is no place to say “this stage runs on two vendors at once”. `simulate/partition.py` splits *prefill from decode*; it cannot express one stage replicated or arbitrated across an AMD and an NVIDIA domain.
3. The dossier reports an aggregate latency, so a reviewer cannot see **which stage** dominates.
4. There is no standard interop contract: the pipeline cannot be described once as a typed graph and lowered progressively across model architectures and vendors.

## 2. What this spec owns

| Owns | Not owned |
|---|---|
| The **MLIR `pipeline` dialect**: namespace, operations, types, attributes | MLIR core implementation; target dialect semantics |
| The **topology**: typed operations, explicit operand edges, topological order | **Stage placement** — which device runs a node (Spec 13, `simulate/partition.py`) |
| The **port contract** between operations (`PortKind` as dialect types) | **Costing** — a node’s price (Spec 13 roofline) |
| **Declared** per-operation latency and its mandatory provenance attribute | **Measurement** — where a latency came from (Spec 14 probes) |
| **torch.export Node-like alignment**: op identity, typed operands/result, guaranteed meta, `FakeTensor`-style value metadata, `SymInt`, `range_constraints`, Pytree mapping | `ExportedProgram` graph, lifted weights, `graph_signature`, tensor operator semantics |
| The **federation** of one stage across several execution domains, and its `arbitration` attribute | The **ETL declaration** and its execution (`dataplane/spec.py`) |
| **Progressive lowering seam**: `pipeline` → per-target dialect, explicit conversion target, legalization, named failure | Vendor/ISA branches inside `simulate/`, `planner/`, or `pipeline/`; vendor semantics live at adapter boundaries |

**Vocabulary is borrowed, never re-declared.** `intent` is the published `StageIntent` v1
(`prefill|decode|preprocess|postprocess|etl` — so *ingest* is `etl`); `bound` is the published `StageBound`
(`compute|memory_bandwidth|host_throughput`); `provenance` is the published `Provenance`. `PortKind` is the dialect type set; `Arbitration` is a dialect attribute enum. Neither re-declares stage vocabulary.

## 3. Data contracts

### 3.1 MLIR dialect framing

| MLIR concept | `pipeline` realization | Contract |
|---|---|---|
| Dialect | `pipeline` | Unique namespace for operations, types, attributes |
| Operation | `pipeline.module`, `pipeline.stage`, `pipeline.infer` | `pipeline.stage` / `pipeline.infer`: operands are upstream results; one result; attributes; **zero regions** |
| Block | Top-level sequential operation list | `topological_order()` is the block order; edges remain operand references |
| Region | `pipeline.module` may contain one region/block | Stage/infer operations contain no regions; federation is not a nested graph |
| Type | `!pipeline.bytes`, `!pipeline.tensor`, `!pipeline.token_ids`, `!pipeline.kv_cache`, `!pipeline.structured`, `!pipeline.any` | `PortKind` is the type set |
| Attribute | `intent`, `bound`, `expected_ms`, `provenance`, `arbitration`, `federation`, `range_constraints`, `source_ref`, `meta` | `expected_ms` / `provenance` / `arbitration` are attributes, not inferred fields |
| Conversion | `pipeline` → target dialect | Inter/intra-dialect transformation inside MLIR-style IR |
| Translation | MLIR-style IR ↔ JSON / `WorkloadSpec` / dossier | External representation; not legalization |
| Conversion target | `ConversionTarget` | Declares legal ops, types, required attributes for a target dialect |
| Legalization | Rewrite or fail | An operation that cannot satisfy the target fails with a named reason; never silently dropped |
| Progressive lowering | `pipeline` → per-target dialect | Each level more concrete; target adapters inject targets at boundaries |

### 3.2 torch.export IR alignment

| torch.export IR | `pipeline` alignment |
|---|---|
| `ExportedProgram` = graph + lifted weights + `graph_signature` | **Peer graph dialect** at the model-stage boundary, referenced by `source_ref`; weights/signature are not copied into pipeline topology |
| `Graph` = DAG of `Node`s | Pipeline operations form a DAG; operand edges replace implicit Python args |
| `Node.op` / `target` | Namespaced `op`: `pipeline.stage` or `pipeline.infer` |
| `Node` operands / results | Typed operands (`PipelineOperand`) and one output-port result (`PipelineValueMeta`) |
| `Node.meta` guaranteed schema | `PipelineNodeMeta` guarantees `stack_trace`, `val`, `nn_module_stack`, `provenance`, `expected_ms`, `source_ref` |
| `stack_trace` | Declaration site of the pipeline operation (builder call or compiler synthesis site) |
| `val` | Result value metadata; `FakeTensor`-style for tensors, `SymInt` for symbolic scalars, tuple/list forms where declared |
| `nn_module_stack` | Source module stack when supplied by a peer graph adapter; otherwise explicit `None` |
| `FakeTensor` (`size: List[SymInt]`, `dtype`, `device`) | `PipelineValueMeta.size` / `dtype` / `device` |
| `SymInt` | `int | str` symbol; symbols must appear in `range_constraints` |
| `range_constraints` | Mapping from symbolic shape symbol to labelled bounds |
| Pytree-able types | Compatibility mapping to `PortKind`; `token_ids` and `kv_cache` are explicit refinements, not inferred classifications |

**ExportedProgram ladder decision.** `ExportedProgram` is a **peer** graph dialect, not a source dialect that `pipeline` lowers from. Justification: `pipeline` models host/ETL/postprocess/federation topology and declared evidence that a single `ExportedProgram` does not own; `ExportedProgram` models tensor computation, lifted weights, and graph signature inside model stages. Adapters may translate between them at the boundary, but `pipeline` legalization targets per-target dialects, not `torch.export`.

### 3.3 Pytree-able type mapping to `PortKind`

| Pytree category | Pytree types | Default `pipeline` type | Explicit refinements |
|---|---|---|---|
| Leaf | `Tensor` | `!pipeline.tensor` | `!pipeline.token_ids`, `!pipeline.kv_cache` only when declared |
| Leaf | `Scalar`, `int`, `float`, `bool`, `str`, `ScalarType`, `Layout`, `MemoryFormat`, `Device` | `!pipeline.structured` | None |
| Container | `Tuple`, `List`, `Dict`, `NamedTuple`, `Dataclass` | `!pipeline.structured` | `!pipeline.token_ids` if declared and all leaves are `Tensor` / `int`; `!pipeline.kv_cache` if declared and all leaves are `Tensor` |
| External byte stream | No Pytree leaf mapping | `!pipeline.bytes` | Declared only; never inferred from `str` |
| Wildcard | No Pytree mapping | `!pipeline.any` | Declared escape hatch for multi-input stages |

The mapping is a **type compatibility table**, not a payload classifier. `token_ids` and `kv_cache` require an explicit `PortKind` declaration; dtype, device, shape, or vendor never infer them.

### 3.4 Frozen Python models

```python
# Borrowed, never re-declared here: StageIntent, StageBound, Provenance.

class PortKind(StrEnum):            # dialect type set
    BYTES = "bytes"; TENSOR = "tensor"; TOKEN_IDS = "token_ids"
    KV_CACHE = "kv_cache"; STRUCTURED = "structured"
    ANY = "any"                     # declared wildcard: a multi-input stage (decode reads KV + tokens)

class Arbitration(StrEnum):         # operation attribute on pipeline.infer
    STATIC_SPLIT = "static_split"   # declared shares; latency = max(member)
    LATENCY = "latency"             # fastest member serves; latency = min(member)
    FAILOVER = "failover"           # members[0] is primary; peer only on failure
    COLLABORATE = "collaborate"     # members split one stage's work; latency = sum(member)

SymInt = int | str                  # str is a symbolic symbol named in range_constraints

class RangeConstraint(BaseModel):   # frozen
    lower: int
    upper: int | None
    provenance: Provenance          # labels numeric bounds; mandatory

class PipelineValueMeta(BaseModel): # frozen; FakeTensor idea
    size: tuple[SymInt, ...] | None
    dtype: str | None
    device: str | None
    port_kind: PortKind

class PortArity(StrEnum):            # ONNX FormalParameterOption / MLIR Optional & Variadic
    SINGLE = "single"
    OPTIONAL = "optional"
    VARIADIC = "variadic"

class PortConstraint(BaseModel):    # frozen; MLIR AnyTypeOf + ONNX FormalParameter slot
    name: str
    allowed_kinds: frozenset[PortKind]   # non-empty; PortKind.ANY forbidden inside constraints
    arity: PortArity = PortArity.SINGLE

class PipelineOperand(BaseModel):   # frozen; typed upstream result
    producer_id: str
    kind: PortKind
    port_name: str | None = None    # optional slot name binding to PipelineStageIR.input_ports
    val: PipelineValueMeta | None = None

class PipelineNodeMeta(BaseModel):  # frozen; guaranteed schema
    stack_trace: str                # declaration site
    val: PipelineValueMeta | tuple[PipelineValueMeta | SymInt, ...] | None
    nn_module_stack: tuple[str, ...] | None
    provenance: Provenance          # mirrors operation attribute
    expected_ms: float | None       # mirrors operation attribute; None = not recorded
    source_ref: str | None          # peer ExportedProgram reference, if any

class FederationMember(BaseModel):  # frozen
    domain_id: str                  # "edge-amd", "cloud-nvidia"
    target_key: str                 # key of targets.TARGETS; validated, never invented
    share_pct: float                # 0 < share <= 100; labelled by provenance
    expected_ms: float | None
    provenance: Provenance          # labels share_pct and expected_ms
    notes: str | None = None        # evidence summary; must name something re-derivable

class FederationSpec(BaseModel):    # frozen; attribute of ONE operation
    members: tuple[FederationMember, ...]   # >= 2
    aggregation: Literal["max", "min", "primary", "sum"]
    derived_ms: float | None

class PipelineStageIR(BaseModel):   # frozen; one MLIR operation
    id: str
    op: Literal["pipeline.stage", "pipeline.infer"]
    intent: StageIntent
    bound: StageBound
    input_kind: PortKind
    accepted_input_kinds: frozenset[PortKind] | None = None  # MLIR AnyTypeOf<[...]> union narrowing ANY
    input_ports: tuple[PortConstraint, ...] = ()             # per-slot signature (positional or named)
    output_kind: PortKind
    expected_ms: float | None       # attribute; None = not recorded
    provenance: Provenance          # attribute; mandatory, never inferred
    arbitration: Arbitration | None # attribute; required iff op == pipeline.infer
    operands: tuple[PipelineOperand, ...] = ()
    result: PipelineValueMeta       # single output port
    meta: PipelineNodeMeta          # guaranteed schema; mirrors attributes
    federation: FederationSpec | None = None
    range_constraints: dict[str, RangeConstraint] = {}

    @property
    def upstream_ids(self) -> tuple[str, ...]:
        return tuple(operand.producer_id for operand in self.operands)

class ConversionTarget(BaseModel):  # frozen; injected by target adapter
    dialect: str
    legal_ops: frozenset[str]
    legal_types: frozenset[PortKind]
    required_attrs: frozenset[str]
    provenance: Provenance
```

**Attribute/meta rule.** `expected_ms`, `provenance`, and `arbitration` are operation attributes. `meta.expected_ms` and `meta.provenance` are guaranteed projections of those attributes, not a second source of truth; divergence raises `meta_attribute_mismatch`. `meta.source_ref` must equal `source_ref` when present.

**Errors are a hierarchy.** `pipeline/errors.py` defines `PipelineIRError` (carrying a named `reason`) with families: `TopologyError`, `PortContractError`, `ProvenanceError`, `FederationError`, `DialectError`, `ExportAlignmentError`, `LoweringError`. Per `DECISIONS.md` (2026-12-09), `PipelineIRError` inherits installed vendor exception classes via `pipeline/vendor_errors.py` for cross-stack `except` interoperability; vendor failure routing (`classify()`) remains at adapter boundaries and `pipeline/` contains no vendor/ISA branches.

### 3.5 Federation contract

The federation is the `pipeline.infer` operation. It is not sugar for `prefill + decode`: it is *one* stage executed by several domains, and it carries members, `arbitration`, aggregation, and derived latency as attributes.

| Rule | Contract |
|---|---|
| One operation | `pipeline.infer` has one result and zero regions; members are attribute data, not operands |
| Intent | `intent` is `prefill` or `decode`; otherwise `federation_intent_not_infer` |
| Arbitration | `arbitration` is mandatory for `pipeline.infer`; absent for `pipeline.stage` |
| Aggregation | `static_split → max`, `latency → min`, `failover → primary`, `collaborate → sum`; mismatch raises `federation_aggregation_mismatch` |
| Derived latency | `derived_ms` equals the named aggregation of member `expected_ms`; if any required member latency is `None`, `derived_ms is None`; mismatch raises `federation_derived_mismatch` |
| Node latency | `expected_ms == derived_ms` for `pipeline.infer` |
| Provenance | Operation provenance is `evidence.min_trust(*member_provenances)`; declared by the federation rule, not inferred from target or measurement |
| Shares | `static_split` shares sum to 100 ± 0.5; otherwise `federation_share_total` |
| Targets | Every `target_key` exists in `TARGETS`; otherwise `unknown_federation_target` |
| Notes | `notes` is optional free text, but it carries the **evidence** for the member: the device, the delegate breakdown, and the job id a reviewer can open. A member whose model differs from its peers must say so here — a number that is not comparable must not look comparable |
| No nested graph | A federation cannot contain a stage that depends on it; cycle detection remains operation-only |

**Pipeline-splitting across vendors is not a federation.** “Prefill on AMD, decode on NVIDIA” is two ordinary operations with an edge (`prefill → decode`); the IR already expresses it, and a federation operation would hide the two different physics and the KV hand-off Spec 13 prices. A `COLLABORATE` federation exists only where *one* stage’s work is divided.

## 4. Behaviour

| Behaviour | Contract |
|---|---|
| `compile_workload(workload: WorkloadSpec) -> tuple[PipelineStageIR, ...]` | Synthesises canonical chain `etl? → preprocess → prefill → decode → postprocess`; wires sequential edges; sets **`expected_ms=None` throughout**; declares synthetic topology provenance; records declaration-site `stack_trace`. It never invents a latency. |
| `PipelineBuilder` | `.data(...).preprocess(...).prefill(...).decode(...).postprocess(...)` wire sequentially (with `.decode()` auto-wiring `kv` + `tokens` via `PortConstraint` `input_ports`); `.infer(intent=…, members=…, arbitration=…, aggregation=…, derived_ms=…)` adds one `pipeline.infer`; `.depends_on(id, [...])` overrides edges (`"producer"` or `("producer", "port_name")`); `.build()` returns topological tuple; `.to_workload_spec()` exports `WorkloadSpec`. Inherits `xdsl.builder.Builder` when `[mlir]` is installed, and exports `torch.fx.Graph` / `max.graph.Graph` when `[ir-vendors]` / `[graph-max]` are installed, degrading cleanly on bare installs. |
| Topological order | `topological_order()` returns a block order where every operand producer precedes its consumer. DAG edges are operand references, not a second region. |
| Port contract | An operand is legal when producer `output_kind` matches consumer `input_kind`, or either end is `PortKind.ANY`. `PortKind.ANY` is the low-level dialect wildcard (`!pipeline.any`); multi-input operations such as `decode` narrow it with `accepted_input_kinds` (MLIR `AnyTypeOf`) or `input_ports` (`PortConstraint` per-slot signatures, positional or named via `port_name`), so unaccepted payloads still fail with `port_kind_mismatch`. |
| Value metadata | Tensor-like results carry `size` / `dtype` / `device`; symbolic dimensions are `SymInt` symbols and must have labelled `range_constraints`. |
| Lowering | `pipeline` → per-target dialect by progressive conversion. `ConversionTarget` declares legal ops/types/required attrs. Legalization rewrites or fails with a named reason. Target adapters inject targets; `pipeline/` contains no vendor/ISA branch. |
| ExportedProgram peer | Model-stage operations may carry `source_ref` to a peer `ExportedProgram`. If a conversion target requires a source graph and none is declared, fail `missing_source_graph`. |
| Dossier | `planner/cmd_plan.py::build_document` emits `pipeline_ir` plus host-vs-accelerator millisecond breakdown. A defective IR refuses emission with the same named error. |

### Named failures

| Reason | Condition | Family |
|---|---|---|
| `duplicate_stage_id` | Two operations share an id | `TopologyError` |
| `dangling_edge` | Operand names a missing producer; message names both ids | `TopologyError` |
| `cycle_detected` | Cycle exists; message prints full path (`a -> b -> a`) | `TopologyError` |
| `port_kind_mismatch` | Edge payload not accepted by downstream port | `PortContractError` |
| `operand_mismatch` | Operand kind/value does not match producer result | `PortContractError` |
| `missing_provenance` | Mandatory provenance attribute absent | `ProvenanceError` |
| `unlabelled_latency` | Numeric `expected_ms` with `provenance="unverified"` | `ProvenanceError` |
| `unlabelled_number` | Numeric attribute lacks a `Provenance` label | `ProvenanceError` |
| `missing_meta_field` | Guaranteed meta key absent | `ExportAlignmentError` |
| `meta_attribute_mismatch` | Meta projection diverges from operation attribute | `ExportAlignmentError` |
| `unknown_symint` | Symbolic dimension absent from `range_constraints` | `ExportAlignmentError` |
| `invalid_range_constraint` | Bounds malformed or lower > upper | `ExportAlignmentError` |
| `unverified_range_constraint` | Numeric range bound labelled `unverified` | `ProvenanceError` |
| `federation_needs_members` | Federation has fewer than two members | `FederationError` |
| `federation_share_total` | Static split shares not 100 ± 0.5 | `FederationError` |
| `unknown_federation_target` | Member `target_key` not in `TARGETS` | `FederationError` |
| `federation_aggregation_mismatch` | Aggregation does not match arbitration policy | `FederationError` |
| `federation_derived_mismatch` | `derived_ms` / node `expected_ms` not reproducible from members | `FederationError` |
| `federation_intent_not_infer` | `pipeline.infer` intent is not `prefill` or `decode` | `FederationError` |
| `illegal_federation_region` | Federation attempted as region/nested graph | `DialectError` |
| `illegal_stage_for_target` | Operation cannot legalize for conversion target; message names stage, op, target, reason | `LoweringError` |
| `unsupported_port_kind` | Target dialect does not legalise a required port type | `LoweringError` |
| `missing_source_graph` | Target requires peer `ExportedProgram` but `source_ref` is absent | `LoweringError` |

## 5. Acceptance gates

Ten gates — all 10/10 passing (`IN PROGRESS` pending human sign-off on PR #58).

| Gate | Threshold | Test | Status |
|---|---|---|---|
| **G-ir-model** | `PipelineStageIR` is frozen; `intent` / `bound` / `provenance` are published enums; numeric `expected_ms` without a valid provenance raises `unlabelled_latency` / `missing_provenance` rather than defaulting | `tests/pipeline/test_ir_model.py::test_frozen_attrs_and_unlabelled_latency` | ✅ |
| **G-ir-dialect** | `pipeline` namespace exposes `PortKind` as types and `expected_ms` / `provenance` / `arbitration` as attributes; `pipeline.stage` / `pipeline.infer` have one result and zero regions; federation is an attribute, not a region | `tests/pipeline/test_dialect.py::test_pipeline_namespace_types_attrs_one_result_zero_regions` | ✅ |
| **G-ir-export** | Guaranteed meta keys exist; `stack_trace` is declaration site; `FakeTensor`-style `size` / `dtype` / `device` and `SymInt` / `range_constraints` are enforced; Pytree leaf/container mapping is enforced; unknown symbols fail | `tests/pipeline/test_export_alignment.py::test_node_meta_fake_tensor_symint_pytree_mapping` | ✅ |
| **G-ir-edges** | Duplicate id, dangling edge, cycle, and port mismatch each raise with offending names; cycle prints full path; valid branching DAG returns topological order where every operand producer precedes its consumer | `tests/pipeline/test_topology.py::test_duplicate_dangling_cycle_port_mismatch` | ✅ |
| **G-ir-roundtrip** | `model_dump_json()` → `model_validate_json()` yields identical structure, including dialect attributes, guaranteed meta, federation, and `range_constraints`, pinned as a golden digest | `tests/pipeline/test_roundtrip.py::test_json_digest_lossless` | ✅ |
| **G-ir-compile** | `compile_workload` on a shipped example produces the canonical chain with **every** `expected_ms is None`; no invented latency; declaration-site meta present | `tests/pipeline/test_compile.py::test_canonical_chain_no_invented_latency` | ✅ |
| **G-ir-federation** | Two-member federation from different vendors resolves; `derived_ms` matches named aggregation; operation provenance equals `min_trust(*member_provenances)`; static split shares not totalling 100 raise `federation_share_total`; operation remains one result / zero regions | `tests/pipeline/test_federation.py::test_two_vendor_arbitration_aggregation_min_trust` | ✅ |
| **G-ir-lowering** | Explicit `ConversionTarget` legalizes a supported stage into a target dialect; an unsupported stage fails with a named reason naming stage/op/target; no silent drop; target injection occurs at adapter boundary | `tests/pipeline/test_lowering.py::test_conversion_target_legalization_named_failure` | ✅ |
| **G-ir-dossier** | Dossier carries `pipeline_ir` (dialect, ops, types, attributes, meta, nodes, edges, port kinds, provenance, `range_constraints`) plus host-vs-accelerator millisecond breakdown; defective IR refuses with the same named error | `tests/planner/test_dossier_pipeline_ir.py::test_dossier_ir_and_breakdown_refuses_defective` | ✅ |
| **G-ir-boundaries** | `pipeline/` contains no vendor branch and no placement logic; `check_no_vendor_branches.py` covers it; `simulate/partition.py` unchanged; `simulate/` and `planner/` remain vendor-branch-free | `tests/pipeline/test_boundaries.py::test_no_vendor_branch_or_placement` | ✅ |

## 6. Non-goals

- **Placement.** Which device executes an operation is Spec 13’s partitioner; this spec only says what the operations are.
- **Execution.** The federation is priced, not run: no scheduler, no cross-vendor transport. A `COLLABORATE` federation records that work is split; whether the split is *feasible* is Spec 13’s KV/hand-off arithmetic.
- **Latency discovery.** Every number here is declared and labelled; measurement is Spec 14’s.
- **A second vocabulary.** `intent`, `bound`, and `provenance` are reused from Spec 15/13, not re-declared.
- **Tensor graph semantics.** Lifted weights, `graph_signature`, tensor operators, and control-flow regions belong to the peer `ExportedProgram` graph dialect, not pipeline topology.
- **Benchmark matrix.** Runtime/serving/profiling support rows are Spec 02’s.
- **Vendor exception routing.** `pipeline/errors.py` inherits installed vendor exception bases via `pipeline/vendor_errors.py` (`DECISIONS.md` 2026-12-09), while vendor failure classification (`classify()`) and vendor/ISA branches remain outside `pipeline/` at adapter boundaries.

## 7. Boundary with the neighbours

| Concern | Owner |
|---|---|
| `pipeline` MLIR dialect; operation/edge topology; `PortKind` types; declared latency + provenance attributes; federation + arbitration; Node-like meta/value alignment; conversion target/legalization seam | **this spec** |
| Stage vocabulary (`StageIntent` v1) and its artifact | Spec 15 / Spec 13 |
| Which device runs an operation; prefill/decode split; KV hand-off | Spec 13 (`simulate/partition.py`, `runtime/kv_cache.py`) |
| ETL declaration and its measured rows/s | `dataplane/` |
| What a stage costs | Spec 13 roofline |
| What a stage measures on real hardware | Spec 14 |
| Benchmark matrix: runtimes, serving paths, attention backends, allocation planes, profiling hooks | Spec 02 |
| Reference graph IR: `ExportedProgram`, `Node`, `FakeTensor`, `SymInt`, Pytree-able types | PyTorch `torch.export` / `torch.compiler`; peer graph dialect |
| Meta-IR standard: dialects, operations, attributes, types, regions, blocks, conversion, legalization | MLIR; `pipeline` is a dialect under this standard |
| Vendor/ISA semantics and target-specific legalization patterns | Adapter boundaries; never `simulate/`, `planner/`, or `pipeline/` branches |
