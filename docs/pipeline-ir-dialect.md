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

## Quickstart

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
