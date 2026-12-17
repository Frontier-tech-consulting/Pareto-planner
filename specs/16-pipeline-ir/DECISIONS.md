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

## 2026-12-09 — the vendor failure register: real classes imported, not names re-declared

**Decision.** `pipeline/vendor_errors.py` imports the exception classes from torch, vLLM and Triton *from
the packages that define them*. `PipelineIRError` inherits the ones installed in this environment;
`classify(exc)` maps a real vendor failure to a pipeline reason; `owner_of(reason)` names the spec that
handles it. Exercised on Linux (torch 2.10, vLLM 0.19.1, triton 3.6) by
`tools/probe_ir_vendors_modal.py`: **16 of 16 dotted paths loaded**, every subclass check true.

| Vendor failure | Real class | Topology? | Pipeline reason / owner |
|---|---|---|---|
| wrong payload type across an edge | vLLM `VLLMValidationError`; torch `UserError` | **yes** | `port_kind_mismatch` (Spec 16) |
| shape/dim contract violated | torch `ConstraintViolationError`, `GuardOnDataDependentSymNode` | **yes** | `port_shape_constraint` (Spec 16) |
| unsupported construct | torch `Unsupported`; triton `UnsupportedLanguageConstruct` | no — lowering | `unsupported_construct` (Spec 13) |
| graph malformed / unlowerable | torch `LoweringException`, `CppCompileError`, `BackendCompilerFailed`; triton `CompilationError`, `PTXASError` | partly | `cycle_detected`/`dangling_edge` (topology); else lowering |
| missing / unknown referent | vLLM `VLLMNotFoundError`, `LoRAAdapterNotFoundError` | no — serving | `not_found` (Spec 13) |
| out of memory | torch `OutOfMemoryError`; triton `OutOfResources` | no — capacity | Spec 13 |
| device down / backend unavailable | torch `DistBackendError` | no — placement | Spec 13 |
| invalid request | vLLM `VLLMValidationError` | no — serving | Spec 13 |
| timeout / retry, deployment, memory status, compute availability, **duplicate identity** | torch `DistBackendError`; Slurm `OutOfMemory`/`Resources`/`NodeDown`; vLLM `RetryableRequestError` (absent in 0.19.1) | duplicate identity is topology | Spec 14 (runtime); `duplicate_stage_id` (Spec 16) |

**Why the bases are ordered, not listed.** The first attempt was `class PipelineIRError(ValueError,
*all_vendor_classes)`. On Linux it raised `Cannot create a consistent method resolution order (MRO) for
bases ValueError, …, VLLMValidationError` — because `VLLMValidationError` *is* a `ValueError`, so `ValueError`
cannot precede it. `available_bases()` now linearizes most-derived-first and **verifies** the result by
building a throwaway class, dropping vendor classes (never `ValueError`) until C3 accepts it. Gate
`G-ir-vendor-errors` holds this.

**Two findings the probe produced rather than assumed:** vLLM 0.19.1's `vllm.exceptions` exposes only three
classes — the wider hierarchy (`VLLMError`, `QueueOverflowError`, `MaxQueuedTokensError`, `EngineDeadError`,
`RetryableRequestError`) that vLLM's error RFC describes is absent, so the registry lists what exists; and
triton's `PTXASError` lives in `triton.runtime.errors`, not `triton.compiler.errors`.

**A third finding, from `uv lock`:** vLLM cannot be a project extra. It pins
`flashinfer-python==0.5.2`, which conflicts with this project's own `kernel-cuda` extra
(`flashinfer-python>=0.7`) and makes the whole lock unsatisfiable. vLLM's exception classes are therefore
exercised in the Modal image, where nothing else needs flashinfer; `ir-vendors` carries torch and triton
only.

**The trade-off, stated.** Inheriting real vendor classes makes a topology error readable as a *vendor*
error to any `except VLLMValidationError` upstream, and makes the base tuple depend on what is installed.
The mitigation is the other direction — `classify()` — plus `G-ir-vendor-errors` asserting the base set
against `vendor_errors.imported()`, never a hard-coded list.

## 2026-12-09 — PyTorch is added to Spec 02 §6, where it was missing

The reference graph IR and its compiler ecosystem were absent from the library table. Added at L0–L1:
`torch.fx` / `torch.export` are the prior art for `PipelineStageIR` (nodes; edges as `args` references), and
`torch._dynamo.exc` / `torch._inductor.exc` carry the most complete lowering/constraint taxonomy in the
ecosystem. `UserError`'s `UserErrorType` enum is prior art for a named-reason vocabulary.

## 2026-12-16 — Narrow `PortKind.ANY` with `accepted_input_kinds` (`AnyTypeOf`) and `input_ports` (`PortConstraint`)

**Context.** `PipelineStageIR` previously carried only a scalar `input_kind: PortKind`. A multi-input
operation such as `decode` (consuming both `!pipeline.kv_cache` from `prefill` and
`!pipeline.token_ids` from `preprocess`) had to set `input_kind = PortKind.ANY`, which skipped
downstream operand type-checking altogether and let unrelated types (e.g. `bytes`) pass.

**Cross-framework comparison.**
- **MLIR ODS (`CommonTypeConstraints.td`, IREE `HALOps.td`)**: separates concrete SSA value types
  (`!pipeline.*`) from operand `TypeConstraint`s (`AnyTypeOf<[T1, T2]>`, `Optional<T>`,
  `Variadic<T>`), and requires disambiguation when an op has multiple variable-arity inputs.
- **ONNX `OpSchema` (`FormalParameter` + `TypeConstraintParam`)**: binds each named input slot to
  an allowed type set and `Single | Optional | Variadic` arity.
- **PyTorch (`torch.library.custom_op`)**: rejects untyped `Any` in inferred schemas, requiring
  explicit `Union` / `Optional` / typed sequences.

**Decision.** Keep `PortKind.ANY` (`!pipeline.any`) in the dialect type enum for backward
compatibility and external escape hatches, and add two composable, non-wildcard constraints on
`PipelineStageIR`:
1. `accepted_input_kinds: frozenset[PortKind] | None` — MLIR `AnyTypeOf<[...]>`, narrowing
   `input_kind` (especially `ANY`) to an explicit union of concrete `PortKind`s.
2. `input_ports: tuple[PortConstraint, ...]` (with `PortArity` = `single | optional | variadic` and
   optional `PipelineOperand.port_name`) — ONNX-style per-slot signature supporting both
   unambiguous positional binding and explicit `port_name` binding. `PortKind.ANY` is forbidden
   inside `PortConstraint.allowed_kinds` and `accepted_input_kinds` so a declared constraint can
   never silently decay back into a blanket wildcard.

**Alternatives rejected.**
- *Delete `PortKind.ANY` outright*: breaks the 6-type dialect registry (`!pipeline.any`) and
  existing single-field `PipelineStageIR` callers.
- *Encode hardware/vendor layouts in `PortKind` (e.g. `mlx_kv` vs `rocm_kv`)*: violates
  `G-ir-boundaries` (no vendor types in `pipeline/`) and breaks cross-vendor composition; hardware
  belongs in `targets/` and `FederationMember.target_key`.

## 2026-12-16 — `PipelineBuilder` inherits `xdsl.builder.Builder` and exports `torch.fx.Graph` & `max.graph.Graph`

**Context.** `PipelineBuilder` constructs typed `pipeline` IR DAGs across heterogeneous
execution domains (`apple/m4-pro`, `amd/cdna4-mi355x`, `nvidia/ada-l4`, `qualcomm/*`). Per
ParetoPlanner's "delegate, never re-implement" principle, the builder should inherit and emit
real compiler IR objects from installed graph libraries rather than inventing parallel graph
stubs, while keeping bare installs (`pydantic + pyyaml`) dependency-free.

**SDK & ecosystem verification.**
- **`xdsl` (`[mlir]` extra, installed):** `PipelineBuilder` inherits `xdsl.builder.Builder` when
  available (`isinstance(builder, xdsl.builder.Builder)` is `True`), inserting real
  `PipelineStageOp` / `PipelineInferOp` ops via `to_mlir_module()`.
- **`torch.fx` (`[ir-vendors]` extra, installed):** `PipelineFxGraph` subclasses `torch.fx.Graph`
  and populates `Node.meta` with the guaranteed `PipelineNodeMeta` keys, verified by `graph.lint()`.
- **`max.graph` (`[graph-max]` extra, `max>=26.7,<27`):** `PipelineMaxGraph` subclasses
  `max.graph.Graph` (`TensorType`, `DeviceRef.CPU()` / `DeviceRef.GPU()`, `max.dtype.DType`) with
  symbolic `Dim` shapes matching `RangeConstraint`.
- **HAMi & vLLM/TRT-LLM:** HAMi has no PyPI SDK (Kubernetes scheduler + C `libvgpu`), and `vllm`
  pins `flashinfer-python==0.5.2` which conflicts with `[kernel-cuda]` (`flashinfer-python>=0.7`).
  Their disaggregated prefill-decode / heterogeneous GPU-sharing semantics are captured cleanly by
  `PipelineStageIR`, `PortConstraint` (`kv` + `tokens`), and `FederationSpec` / `Arbitration` without
  pulling conflicting runtime packages into `pyproject.toml`.

## Review register

| # | Date | Reviewer | Scope | Findings | Disposition | Human sign-off |
|---|---|---|---|---|---|---|
| — | — | — | not yet reviewed — the spec precedes the code | — | — | ☐ |

Reviews are recorded here, in one table, as they happen. A review is not closed until the owner signs it.
