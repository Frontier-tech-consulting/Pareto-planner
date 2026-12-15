# Developer Guide: The `pipeline` MLIR Dialect

Welcome to ParetoPlanner's end-to-end inference pipeline IR. This guide introduces the
`pipeline` dialect implemented in `src/paretoplanner/pipeline/dialect.py` and
`src/paretoplanner/pipeline/ir.py`, and shows how it connects to the repository's
specifications.

> **Source of truth:** [`specs/16-pipeline-ir/SPEC.md`](../specs/16-pipeline-ir/SPEC.md) owns
> the dialect contract and acceptance gates. [`specs/02-zml-llmd-benchmark/SPEC.md`](../specs/02-zml-llmd-benchmark/SPEC.md)
> (§1.5, §6) owns the benchmark matrix that lowers from it. Neither spec re-declares the other's
> vocabulary.

---

## Why a `pipeline` dialect?

Optimizing GPU kernels in isolation misses the rest of the serving path: data ingestion (`etl`),
tokenization (`preprocess`), KV hand-off between `prefill` and `decode`, and host
`postprocess`. It also misses **federated inference**, where a single stage is served across
multiple heterogeneous domains at once (for example, an Apple M4 edge node paired with an
NVIDIA L4 cloud pool, or an AMD + NVIDIA datacentre).

Following [MLIR](https://mlir.llvm.org/) conventions, `pipeline` gives ParetoPlanner one
typed namespace for:

- **Operations** — what runs (`pipeline.module`, `pipeline.stage`, `pipeline.infer`).
- **Types** — what crosses an edge (`!pipeline.*`, backed 1:1 by `PortKind`).
- **Attributes** — declared metadata (`provenance`, `expected_ms`, `arbitration`, etc.).

And following [PyTorch `torch.export` IR](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/ir_spec.html),
each operation carries typed operands, a single result (`PipelineValueMeta`, the `FakeTensor`
idea), symbolic dimensions (`SymInt` + `RangeConstraint`), and a guaranteed `PipelineNodeMeta`
projection.

---

## API Overview: Imports, Classes & Functions

Before running the workflow example below, here are the building blocks exported by
`paretoplanner.pipeline.dialect` (and re-exported from `paretoplanner.pipeline`):

```python
from paretoplanner.pipeline.dialect import (
    DIALECT_NAMESPACE,     # "pipeline"
    MLIR_SDK_AVAILABLE,    # True when optional [mlir] extra (xdsl) is installed
    PIPELINE_DIALECT,      # Canonical immutable PipelineDialect singleton
    AttrSpec,              # Metadata for one dialect attribute
    OpSpec,                # Metadata for one dialect operation (results, regions, attrs)
    PipelineDialect,       # Immutable registry holding ops, types, and attributes
    TypeSpec,              # Metadata mapping !pipeline.<kind> <-> PortKind
    format_mlir_op,        # Single-line MLIR-style formatter (works without xdsl)
    mlir_type,             # PortKind -> "!pipeline.<kind>"
    port_kind_for,         # "!pipeline.<kind>" -> PortKind (raises DialectError on unknown)
    print_mlir_module,     # Verified MLIR textual IR via xdsl.printer.Printer
    to_mlir_module,        # Sequence[PipelineStageIR] -> verified xdsl PipelineModuleOp
    verify_operation,      # Validates a PipelineStageIR against PIPELINE_DIALECT
)
```

### Core Registry Classes

| Class | Role (from pydocs) |
|---|---|
| `OpSpec` | Frozen Pydantic model specifying one operation's `name`, `num_results`, `num_regions`, `required_attrs`, `optional_attrs`, and `forbidden_attrs`. |
| `TypeSpec` | Frozen Pydantic model pairing an MLIR type string (`!pipeline.*`) with its `PortKind` enum member and payload summary. |
| `AttrSpec` | Frozen Pydantic model describing one dialect attribute (`name`, `value_type`, `required_on`, `summary`). |
| `PipelineDialect` | Immutable registry (`MappingProxyType`-backed) exposing `get_op()`, `mlir_type()`, `port_kind_for()`, and `verify_operation()`. |

### Optional MLIR SDK Classes (`paretoplanner[mlir]` / `xdsl`)

When `MLIR_SDK_AVAILABLE` is `True`, `dialect.py` also defines and registers real `xdsl`
MLIR classes on `XDSL_PIPELINE_DIALECT`:

| Class | Inherits from | MLIR name |
|---|---|---|
| `PipelineModuleOp` | `xdsl.irdl.IRDLOperation` (`NoTerminator`) | `pipeline.module` (0 results, 1 region) |
| `PipelineStageOp` | `xdsl.irdl.IRDLOperation` | `pipeline.stage` (1 result, 0 regions) |
| `PipelineInferOp` | `xdsl.irdl.IRDLOperation` | `pipeline.infer` (1 result, 0 regions) |
| `PipelineBytesType` … `PipelineAnyType` | `ParametrizedAttribute`, `TypeAttribute` | `!pipeline.bytes` … `!pipeline.any` |

### Key Functions

| Function | Signature | What it does |
|---|---|---|
| `mlir_type` | `(port_kind: PortKind) -> str` | Converts a `PortKind` enum member to its `!pipeline.*` type name. |
| `port_kind_for` | `(type_name: str) -> PortKind` | Resolves `!pipeline.*` back to `PortKind`; raises `DialectError("port_kind_mismatch")` if unknown. |
| `verify_operation` | `(stage: PipelineStageIR, *, regions: int = 0) -> None` | Enforces namespace membership, region count (`0` for stage/infer), and registered result type. |
| `to_mlir_module` | `(stages: Sequence[PipelineStageIR]) -> PipelineModuleOp` | Runs `topological_order()`, instantiates real `xdsl` ops/types, wraps them in `PipelineModuleOp`, and runs `module.verify()`. |
| `print_mlir_module` | `(stages: Sequence[PipelineStageIR]) -> str` | Lowers via `to_mlir_module()` and renders verified MLIR text via `xdsl.printer.Printer`. |
| `format_mlir_op` | `(stage: PipelineStageIR) -> str` | Lightweight single-op MLIR formatter that works on bare installs without `xdsl`. |

---

## Quickstart

Now that the classes and functions are introduced, here is an end-to-end workflow that builds
a federated `pipeline.infer` operation, verifies it against `PIPELINE_DIALECT`, and prints
its MLIR representation:

```python
from paretoplanner.evidence import EvidenceStatus
from paretoplanner.pipeline import (
    PIPELINE_DIALECT,
    Arbitration,
    FederationMember,
    FederationSpec,
    PipelineNodeMeta,
    PipelineOperand,
    PipelineStageIR,
    PipelineValueMeta,
    PortKind,
    format_mlir_op,
    mlir_type,
    verify_operation,
)
from paretoplanner.standards import StageBound, StageIntent

# 1. Inspect the dialect namespace
assert PIPELINE_DIALECT.namespace == "pipeline"
assert mlir_type(PortKind.KV_CACHE) == "!pipeline.kv_cache"

# 2. Define a federated prefill operation (one result, zero regions)
fed = FederationSpec(
    members=(
        FederationMember(
            domain_id="m4-metal",
            target_key="apple/m4-pro",
            share_pct=60.0,
            expected_ms=0.402,
            provenance=EvidenceStatus.MEASURED,
        ),
        FederationMember(
            domain_id="l4-cloud",
            target_key="nvidia/ada-l4",
            share_pct=40.0,
            expected_ms=0.057,
            provenance=EvidenceStatus.MEASURED,
        ),
    ),
    aggregation="max",
    derived_ms=0.402,
)

prefill = PipelineStageIR(
    id="prefill",
    op="pipeline.infer",
    intent=StageIntent.PREFILL,
    bound=StageBound.COMPUTE,
    input_kind=PortKind.TOKEN_IDS,
    output_kind=PortKind.KV_CACHE,
    provenance=EvidenceStatus.MEASURED,
    expected_ms=0.402,
    arbitration=Arbitration.STATIC_SPLIT,
    operands=(PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS),),
    result=PipelineValueMeta(port_kind=PortKind.KV_CACHE, dtype="fp16"),
    meta=PipelineNodeMeta(
        stack_trace="quickstart:prefill",
        provenance=EvidenceStatus.MEASURED,
        expected_ms=0.402,
    ),
    federation=fed,
)

# 3. Verify against the dialect contract and print MLIR-style text
verify_operation(prefill, regions=0)
print(format_mlir_op(prefill))
# %prefill = pipeline.infer(%preprocess : !pipeline.token_ids) {intent = "prefill", bound = "compute", provenance = "measured", expected_ms = 0.402, arbitration = "static_split", members = 2} -> !pipeline.kv_cache
```

---

## Dialect reference (Spec 16 §3.1)

### Operations

| Operation | Results | Regions | Role |
|---|---|---|---|
| `pipeline.module` | 0 | 1 | Top-level container holding the topologically ordered block |
| `pipeline.stage` | 1 | 0 | Single-domain stage (`etl`, `preprocess`, `prefill`, `decode`, `postprocess`) |
| `pipeline.infer` | 1 | 0 | Federated `prefill` or `decode` stage across `>= 2` domains |

**Why zero regions on `pipeline.infer`?** Federation members live in the `federation` attribute,
not as a nested graph. That keeps cycle detection (`topological_order()`) a single-graph
property and prevents a member from depending on its own stage.

> **Note:** Splitting *prefill* on AMD and *decode* on NVIDIA is **two `pipeline.stage`
> operations with an edge**, not a `pipeline.infer` federation — they have different physics
> (compute vs. memory bandwidth) and a KV hand-off priced by Spec 13.

### Cross-Package Workflow (State Transition)

```mermaid
stateDiagram-v2
    [*] --> DeclaredIR: Build PipelineStageIR (pipeline/ir.py)
    DeclaredIR --> ValidatedDAG: topological_order() [dup/dangling/cycle/operand]
    ValidatedDAG --> DialectVerified: verify_operation(regions=0) [pipeline/dialect.py]
    DialectVerified --> MLIRModule: to_mlir_module() [xdsl IRDLOperation + TypeAttribute]
    MLIRModule --> VerifiedMLIR: module.verify() [SSA + region + attr checks]
    VerifiedMLIR --> PrintedIR: print_mlir_module()
    VerifiedMLIR --> Downstream: simulate/ (Spec 13) & planner/ dossier
    DeclaredIR --> Rejected: ValidationError / TopologyError / DialectError
    ValidatedDAG --> Rejected
    DialectVerified --> Rejected
```

### Cross-Package Entity Relationships (ER Diagram)

```mermaid
erDiagram
    PipelineDialect ||--o{ OpSpec : "registers ops"
    PipelineDialect ||--o{ TypeSpec : "registers !pipeline.* types"
    PipelineDialect ||--o{ AttrSpec : "registers attributes"
    PipelineStageIR }o--|| StageIntent : "borrows (standards/)"
    PipelineStageIR }o--|| StageBound : "borrows (standards/)"
    PipelineStageIR }o--|| EvidenceStatus : "borrows (evidence/)"
    PipelineStageIR ||--o{ PipelineOperand : "consumes edges"
    PipelineStageIR ||--|| PipelineValueMeta : "produces 1 result"
    PipelineStageIR ||--|| PipelineNodeMeta : "projects guaranteed meta"
    PipelineStageIR |o--o| FederationSpec : "attaches on pipeline.infer"
    FederationSpec ||--|{ FederationMember : "lists >=2 domains"
    FederationMember }o--|| ISATarget : "validates target_key (targets/)"
    TypeSpec ||--|| PortKind : "maps 1:1"
```

### Types (`!pipeline.*`)

Every type maps 1:1 to `paretoplanner.pipeline.ir.PortKind`:

| MLIR Type | `PortKind` | Typical edge |
|---|---|---|
| `!pipeline.bytes` | `BYTES` | Object storage / parquet → `etl` |
| `!pipeline.tensor` | `TENSOR` | `etl` → `preprocess` |
| `!pipeline.token_ids` | `TOKEN_IDS` | `preprocess` → `prefill`, `decode` → `postprocess` |
| `!pipeline.kv_cache` | `KV_CACHE` | `prefill` → `decode` |
| `!pipeline.structured` | `STRUCTURED` | `postprocess` → caller (JSON, tool calls) |
| `!pipeline.any` | `ANY` | Explicit wildcard for multi-input stages (e.g., `decode` reading KV + tokens) |

### Attributes

| Attribute | Type | Required on |
|---|---|---|
| `intent` | `StageIntent` (Spec 15 / 13) | `pipeline.stage`, `pipeline.infer` |
| `bound` | `StageBound` (Spec 13) | `pipeline.stage`, `pipeline.infer` |
| `provenance` | `EvidenceStatus` (Spec 15) | `pipeline.module`, `pipeline.stage`, `pipeline.infer` |
| `expected_ms` | `float \| None` | optional (`None` = not recorded; never invented) |
| `arbitration` | `Arbitration \| None` | `pipeline.infer` (forbidden on `pipeline.stage`) |
| `federation` | `FederationSpec \| None` | `pipeline.infer` (forbidden on `pipeline.stage`) |
| `range_constraints` | `Mapping[str, RangeConstraint]` | optional (required whenever a `SymInt` appears) |
| `source_ref` | `str \| None` | optional (peer `torch.export.ExportedProgram` ref) |
| `meta` | `PipelineNodeMeta` | `pipeline.stage`, `pipeline.infer` |

---

## Verifying the gate (`G-ir-dialect`)

```bash
uv run pytest -q tests/pipeline/test_dialect.py
uv run ruff check src/paretoplanner/pipeline tests/pipeline
```

All dialect contract failures raise `DialectError` with a stable, machine-readable `reason`
(`illegal_operation`, `operation_has_regions`, `port_kind_mismatch`) — never silent defaults.
