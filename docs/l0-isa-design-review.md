# L0/ISA design review — what we adopt from llama.cpp and ZML, and what we refuse

Deliverable of ticket #16; the document gate (`G-isa-review-documented`) of
[Spec 15](../specs/15-l0-isa/SPEC.md).

**Status:** delivered (#16, PR #51); the gates that keep it honest are Spec 15's `G-isa-review-documented`.

**How to read this.** Every row is one mechanism from llama.cpp or ZML, our decision, the **file that implements it**, and the aspects we will be refusing. Three row kinds, marked explicitly so a reader knows what they are holding:
   - **a path** — the mechanism is implemented at that file;
   - **`seam only`** — we define the interface and do not fill it; the row names what would;
   - **`not built`** — we deliberately do not implement it, and the reason says what would change our mind.

Every *path* is checked by a test (`G-isa-review-documented`), so a row cannot point at a file that has moved.

Upstreams read for this review: `github.com/ggml-org/llama.cpp` (backend registry, GGUF, quantisation),the
`zml/zml` README, <https://docs.zml.ai/learn/concepts>, <https://zml.ai/posts/zml-v2>, <https://zml.ai/posts/llmd>
(cross-checked 2026-12-09). **Nothing here is adopted as one of our numbers**; where an upstream
publishes a figure it is named as theirs, never folded into our model.

## 1. From llama.cpp (6 rows)

| Mechanism in llama.cpp | Our decision | Where it lives | Rejected because |
|---|---|---|---|
| **GGUF as the model container** (weights + metadata + quant type in one file) | **Adopted, adapted**: we key on `QuantId` as a vocabulary member and never read a container ourselves; a GGUF file is named by its quant id (`gguf-q4_k_m`, `gguf-q8_0`) | `src/paretoplanner/targets/backends.py` (`QuantId`) | *Reading a GGUF container ourselves* — a second parser is a second source of truth for quantisation, and the format is the engine's, not the planner's |

| `src/paretoplanner/targets/backends.py` (`QuantId`) | *Reading a GGUF container ourselves* — a second parser is a second source of truth for quantisation, and the format is the engine's, not the planner's |
| **Per-architecture graph builders** (`src/models/*.cpp` in current llama.cpp; formerly `src/llama-*.cpp`) | **Rejected**: we do not build graphs. A model is a `ModelArchSpec` (params, layers, heads, head_dim, kv_bits) and is priced by the roofline | `workload/__init__.py` (`ModelArchSpec`), `src/paretoplanner/simulate/roofline.py` | *Porting 30 architecture builders* — that is a whole engine team; and it would put vendor mathematics inside `simulate/`, which Spec 13 forbids |
| **Backend registry** (CPU/CUDA/Metal/Vulkan/SYCL/ROCm selected at runtime) | **Adopted, adapted**: `RuntimeBackend` is a declarative record (`isa`, `quant` support, efficiency, status) and `resolve()` returns a *named verdict* instead of a dispatch handle — **adopted** | `src/paretoplanner/targets/backends.py` | *Copying the dispatch model* — our planner never executes a kernel, so a dispatch handle would be dead weight; what we need is "can this triple exist", which a verdict answers |
| **K-quant / mixed-precision strategy** | **Adopted as vocabulary, not as arithmetic**: `QuantId` carries the format and its quality retention; the byte width comes from the format, never from a constant in the simulator | `src/paretoplanner/targets/backends.py`, `src/paretoplanner/simulate/quant.py` | *Reimplementing K-quant packing* — we never pack a weight; we price one |
| **KV cache shifting / slot reuse** | **Rejected for L0**: our equivalent is the paged-block oracle, which is Spec 13's — **not built** | `src/paretoplanner/runtime/kv_cache.py` (Spec 13) | *Adopting `llama_kv_cache_seq_*` semantics* — a slot-shift is an engine-internal optimisation with no plan-level counterpart; Spec 13 already prices the same decision as `worth_spilling` |
| **`llama-server` slot-based continuous batching** | **Not built**: we price and benchmark engines (Specs 02/14); the scheduler is theirs | `not built` | *Writing a scheduler* — it is the single largest piece of an inference server and it is not what a planner does |

## 2. From ZML (6 rows)

| Mechanism in ZML | Our decision | Where it lives | Rejected because |
|---|---|---|---|
| **`zml.Platform`** — one abstraction over accelerators, runtimes, IO | **Adopted in shape, narrowed**: our equivalent is `ISATarget` + `RuntimeBackend`, deliberately *two* records because silicon and engine change independently (an L4 can run vLLM or TRT-LLM) | `targets/isa.py`, `src/paretoplanner/targets/backends.py` | *One fused "platform" object* — it would force a new object per (chip × engine) pair and make the matrix quadratic |
| **AOT compile to one hermetic artifact** (flat latencies, no JIT in the hot path) | **Adopted as a requirement on measurements, not as a capability**: a record's `software` block pins versions, and `deterministic_id` keys identical configurations to the same id, so a rerun diffs cleanly — **seam only** | `src/paretoplanner/evidence/__init__.py`, `tools/probe_vllm_endpoint.py` | *Building a compiler* — out of scope; we consume engines that do this (Spec 02 registers `zml-native`) |
| **`dsl/` plugin lowering** | **Adopted, adapted**: a `LoweringPlugin` keyed by `(target, backend, intent)` returns a `LoweredPlan`; a plugin may *name* the technique it binds but only calibration may move an efficiency dial | `targets/dsl_lowering.py`, `src/paretoplanner/simulate/efficiencies.py` | *Letting a plugin report a speedup* — a plugin that could raise `eff_flops` would let a claim outrun its evidence; that is exactly the failure Spec 13's precedence order prevents |
| **Paged attention + prefix caching in `llmd`** | **Adopted as a *priced* effect**: prefix reuse enters the plan as a KV-tier verdict, not as a runtime feature flag | `src/paretoplanner/runtime/kv_cache.py` (Spec 13) | *Treating a cache hit as free* — a hit has a capacity cost; the oracle prices it |
| **DFlash speculative decoding** ("up to 10× tok/s/user", their claim) | **Not adopted**: `vendor_claim`, recorded in `docs/research/inference-services-comparison.md`; it may enter a frontier only as a labelled point after a measurement | `docs/research/inference-services-comparison.md` | *Folding their multiplier into our model* — it is their hardware, their workload, their measurement; adopting the number would be the provenance upgrade this repository forbids |
| **One codebase → CUDA / ROCm / TPU / Trainium / oneAPI / Metal** | **Adopted as a shape**: `ISA` has 10 members and the target matrix covers them; we do not compile for them — **seam only** | `targets/isa.py`, `targets/presets.py` | *Claiming we run on all of them* — we *price* configurations; only `measured` targets carry a measurement, and today none do |

## 3. What we deliberately do not build (2 rows)

| Not built | Decision | Where the boundary is recorded | Why, and what would change our mind |
|---|---|---|---|
| **Hand-written per-architecture kernels** | `not built` | Spec 01 owns kernel authoring in its own repo | The planner prices kernels it did not write. *Change our mind:* a kernel whose parity/IR gates live here rather than in `kernel-engineering/` |
| **A serving scheduler** (continuous batching, routing, KV-aware placement) | `not built` | Specs 02 and 08/13 route at the plan level | Engines do this (vLLM, SGLang, LLMD). *Change our mind:* a deployment target with no capable engine, where the plan would have to own batching |

## 4. The honest gaps

1. **`docs/l0-isa-design-review.md` did not exist before this draft.** `specs/00-core/DECISIONS.md` row 5
   reclassified it as post-hoc documentation — this document is the post-hoc documentation, written after the
   code, which is precisely why every row cites a path instead of an intention.
2. **No row claims a measurement.** The `measured` tier has **zero** targets today (16 presets: 12
   `vendor_claim`, 4 `arch_ready`); a reader must not infer that the matrix is validated.
3. **`src/paretoplanner/targets/gpu_adapters.py` (23 adapters) is declared-only.** Open question 3 on Spec 15: it may belong to Spec 02's
   benchmark surface rather than here.