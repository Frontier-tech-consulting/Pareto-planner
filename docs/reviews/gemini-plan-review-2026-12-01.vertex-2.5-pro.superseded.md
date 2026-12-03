# Gemini plan review

- **Generated:** 2026-12-01T15:06:59Z
- **Plan:** `/Users/renu_malik/.commandcode/plans/paretoplanner-v1-isa-simulation.md`
- **Project / region:** `ultimate3dreconstructionstack` / `us-central1`
- **Requested model:** `gemini-4-neon`
- **Model used:** `gemini-2.5-pro`
- **Prompt tokens (est.):** ~9,378
- **Usage:** `{"candidatesTokenCount": 2779, "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 2779}], "promptTokenCount": 9476, "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 9476}], "thoughtsTokenCount": 4635, "totalTokenCount": 16890, "trafficType": "ON_DEMAND"}`

> **Model substitution.** `gemini-4-neon` is not served by this
> Vertex project, so the review ran on `gemini-2.5-pro` instead. Reason given by the API:
> Publisher model `projects/ultimate3dreconstructionstack/locations/us-central1/publishers/google/models/gemini-4-neon` was not found or your project does not have access to it. Ensure you are using a valid model name and that the model is available in the specified region. For more information, see: 
>
> `gemini-4-neon` is a Command Code catalog id (`google/gemini-4-neon`), not a
> Vertex publisher model id. Reviewing through Command Code itself is the way to
> use that specific model.

### Model availability probes

| Model | Status | Note |
|---|---|---|
| `gemini-4-neon` | 404 | Publisher model `projects/ultimate3dreconstructionstack/locations/us-central1/publishers/google/models/gemini-4-neon` was not found or your project does not hav |
| `gemini-2.5-pro` | 200 | usable |
| `gemini-2.5-flash` | 200 | usable |
| `gemini-2.0-flash` | 404 | Publisher model `projects/ultimate3dreconstructionstack/locations/us-central1/publishers/google/models/gemini-2.0-flash` was not found or your project does not  |

---

## Verdict
READY-WITH-FIXES. The plan is exceptionally well-structured and detailed, demonstrating a deep understanding of the problem domain. However, its single biggest flaw is a critical dependency inversion: the simulation framework (Phase 2) is built and used before the kernel measurements required to accurately calibrate it (Phase 4) are taken. This undermines the core "honesty" premise of the simulation. Furthermore, the scope is too large for a single engineer's v1, bundling several distinct, large projects into one monolithic plan. The plan is salvageable but requires re-ordering and significant de-scoping to be executable.

## Findings

| # | Severity | Persona | Section | Finding | Concrete fix | Falsified by |
|---|---|---|---|---|---|---|
| 1 | BLOCKER | Structural Validator | 6.4, 6.5, 8 | There is a dependency cycle. The simulator (built in P4/P5) requires calibrated `backend.efficiency` values to be accurate. These values are derived from measured evidence. The primary new measured evidence (Spec 01) is not generated until P6/P7. This forces the simulator to rely on uncalibrated defaults for most of its development and initial use. | Re-order the plan. Implement Spec 01 (Item C) and the calibration mechanism *before* or *alongside* the main simulation engine. The simulator should be developed against real efficiency numbers from the start. | A demonstration that the default `efficiency` values are already accurate enough (<5% error) to make all planning decisions correctly without calibration. |
| 2 | MAJOR | Tech Lead | 1. Scope lock | The scope is too large for a "v1 slice" to be executed by a single engineer. It combines a data-modeling layer, a complex physics simulator, a kernel-optimization task, a plotting/rendering engine, and a CLI application. This is several quarters of work. | De-scope v1 to be only the `targets/`, `environments/`, and `evidence/` schema (Items A & B), plus the Spec 01 kernel work (Item C). Defer the full `simulate` engine and `planner` features to v2, delivering a robust data collection and schema foundation first. | A portfolio of prior work showing one engineer delivering projects of this scale and complexity in a single v1 cycle (e.g., under 3 months). |
| 3 | MAJOR | Numerics Reviewer | 6.2 `simulate/roofline.py` | The formula for `kv_bytes_tok` calculates the total KV cache size, not the bytes moved per decode step. This makes the memory-bound roofline calculation incorrect, as it assumes the entire cache is read for every new token. | Change the formula to reflect bytes moved per token. A correct formulation is `kv_bytes_per_token = 2 * layers * kv_heads * head_dim * kv_bits / 8`. Then, `decode_bytes` should be `weights_bytes + (batch_size * kv_bytes_per_token)`. | A citation from a reputable performance modeling paper showing that for a roofline model, approximating per-token memory access with the total cache size is a standard and accurate technique. |
| 4 | MAJOR | Structural Validator | 6.3 `simulate/partition.py` | The plan states `partition.py` assigns "stage ops" to devices, but no preceding step in the architecture diagram or text describes how a `WorkloadSpec` is decomposed into these "ops". The input for the partitioner is undefined. | Add a new module or step, `planner/decompose.py`, that takes a `WorkloadSpec` and produces a DAG of primitive ops (e.g., GEMM, AllReduce, RMSNorm) with their properties (FLOPs, memory access). This output then becomes the input to `partition.py`. | The `WorkloadSpec` Pydantic model already contains a list of `Stage` objects, and each `Stage` is a primitive op that `partition.py` can directly use. |
| 5 | MAJOR | Tech Lead | 6.4 Calibration — the honest way to get efficiencies | The calibration mechanism can poison the entire simulation engine. Fitting efficiency parameters from "fewer than 3 measured points" is statistically unsound and will amplify any noise or error from those few runs into all subsequent modelled results. | Increase the minimum number of data points required for calibration to a more statistically stable number (e.g., 10). The `calibrate.py` script must also report the goodness-of-fit (R-squared) and refuse to update if the fit is poor. | A study showing that for this specific roofline model, the efficiency parameter converges accurately with only 3 data points. |
| 6 | MINOR | Design Critic | 5.1 `targets/isa.py` | The `ISATarget.key` is a string like "nvidia/blackwell-b200" with an implicit `vendor/family-model` structure. The design relies on convention and lacks a mechanism to enforce this structure, risking inconsistent keys and lookup failures. | Decompose the `key` field into explicit `vendor: str`, `family: str`, `model: str` fields. The `key` can then be a derived property for display purposes, ensuring structural consistency. | The `presets.py` module is the *only* place `ISATarget` objects are ever constructed, and it is linted to enforce the key format, making a structural change redundant. |
| 7 | MINOR | Numerics Reviewer | 6.2 `simulate/roofline.py` | The description of batching's effect ("amortises `weights_bytes`") is not reflected in the `decode_bytes` formula. The formula as written implies `weights_bytes` are read once per token, not once per batch step. | The `decode_bytes` formula should be `(weights_bytes + batch_size * kv_bytes_per_token)`. The per-token time is then `step_time_s / batch_size`. The current `tok_s_per_device` formula is also ambiguous. | The text "Batching amortises `weights_bytes`" is a simplification. The actual implementation will divide `weights_bytes` by `batch_size` within the `decode_time_s` calculation, even if the formula shown is simplified. |
| 8 | MINOR | Design Critic | 7.1 `evidence/__init__.py` | The schema migration logic that infers `provenance="modelled"` from the presence of `"mock"` in `software.versions` is a brittle heuristic that could misclassify historical data. | Change the migration logic to be safer. Default all legacy records to `provenance="measured"` but add a new field `migration_flags: list[str]` containing `"inferred_provenance"`. Log a warning for each migrated record, requiring a manual review pass. | An audit of all existing `evidence.jsonl` files shows a perfect correlation: the string `"mock"` appears if and only if the run was not a real measurement. |
| 9 | MINOR | Tech Lead | 4. Phase 0 — Gemini review gate | The Gemini review step introduces a dependency on a specific, non-free, third-party API (`gemini-4-neon`) and a complex auth chain (gcloud ADC). This adds fragility and potential cost to a process that should be a self-contained part of the project's quality control. | Replace the `gemini_review.py` tool with a structured self-review checklist (`REVIEW_CHECKLIST.md`) that the engineer must complete. The checklist should contain the same persona-based questions. This removes the external dependency entirely. | The cost of the API call is negligible (<$0.10), and the `google-auth` library is already a standard, reliable dependency for the team. |
| 10 | NIT | Numerics Reviewer | 5.2 `targets/presets.py` | The plan cites "61.4K agents/MW" from a deck as a source for the `nvidia/blackwell-gb300-nvl72` preset but provides no formula for converting this system-level metric into the required `ISATarget` fields (`peak_flops`, `power_w`). This makes the data entry un-reproducible. | Add a `notes` field to the preset entry explaining exactly how "61.4K agents/MW" was translated into the specific values, or mark the values as `ARCH_READY` and cite the lack of a direct translation formula. | The governing `paretoPlanner-quickscale-v4.pptx` deck contains the explicit formula on slide 37. |

## Arithmetic audit

| Claim | My recomputation | Agrees? |
|---|---|---|
| `prefill_flops = 2 * P_active * prompt_tokens` | Standard approximation for FLOPs in a matrix-matrix multiply (2 for multiply-add). Assumes prefill is 100% GEMM. | Yes (as approximation) |
| `kv_bytes_tok = 2 * layers * kv_heads * head_dim * ctx * kv_bits / 8` | This is total KV cache size for context `ctx`. Bytes per *new* token is `2 * layers * kv_heads * head_dim * kv_bits / 8`. The formula is incorrect for per-step decode. | **No** |
| `decode_bytes = weights_bytes + kv_bytes_tok` | This implies the entire KV cache is re-read every step. With the corrected `kv_bytes_tok`, this should be `weights_bytes + (batch_size * kv_bytes_per_token)`. | **No** |
| `step_time_s = max(decode_time_s, decode_compute_s)` | This is the correct definition of a roofline model: performance is limited by the maximum of compute time and memory time. | Yes |
| `tok_s_per_device = batch / step_time_s` | Assuming `batch` is `batch_size`, this gives tokens per second. The units are correct, but the formula is more accurately `batch_size / step_time_s`. | Yes (with assumptions) |
| `sovereign_capex` cost model | `capex_usd / amortization_months` gives $/month. Needs to be `(capex_usd / (amortization_months * 30 * 24)) + (power_kw * pue * cost_per_kwh)`. The plan omits the full formula. | Cannot check |
| Amdahl ceiling: 11.2% case | `Speedup = 1 / ((1 - P) + P/S)` where P is the fraction of the task that is accelerated and S is the speedup. Cannot verify without knowing P and S. | Cannot check |
| ohlala import: 2.92x / 1.28x / 1.06x | These are specific results from a previous run. Cannot be verified without access to the source data. | Cannot check |

## Missing from the plan
*   **Error Propagation Model:** The plan models performance but not the uncertainty in those models. There is no mechanism to represent or propagate error bars from `efficiency` or `quality_delta` estimates into the final Pareto frontier, making it impossible to judge the confidence of a given point.
*   **Definition of "Quality":** The plan includes `quality_delta` and a `QualityScoreGate`, making quality a primary axis of the 3D frontier. However, it never defines what "quality" is. Is it perplexity, a task-specific metric like MMLU score, or something else? This fundamental concept is left unspecified.
*   **State Management for Calibration:** The plan describes `calibrate.py` but not how its outputs are managed. How are calibrated `efficiency` values versioned, stored, and tied back to the specific `EvidenceRecord`s that produced them? Without this, calibration is an untraceable, stateful modification.
*   **Multi-stage Workload Simulation:** The plan claims to be "DAG-ready" and mentions partitioning "stage ops," but the `roofline.py` model only describes a monolithic prefill/decode loop. The plan is missing the design for how a multi-stage workload (e.g., retrieval -> filtering -> generation) would be simulated, including inter-stage data transfer costs and dependencies.
*   **Kernel Compilation/Build System:** The plan mentions standardizing on Triton but omits any detail on how Triton kernels are compiled, cached, and deployed. This is a non-trivial part of using Triton, especially across different hardware and driver versions.
