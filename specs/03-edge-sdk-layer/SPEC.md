# Spec 03 — Edge & Mobile SDK Layer (LiteRT-LM, Qualcomm QAIRT/QNN)

**Layer:** L4 (edge/local) + evidence schema · **Wave:** W1
**Status:** IMPLEMENTED (core) — see `## 8. What is already built`
**SDKs:** `litert-lm-api` 0.20.0, `qai-hub` 0.59.0 (both installed and probed)
**Research:** `docs/research/edge-sdk-notes.md` (every fact below was fetched or probed)

---

## 1. Problem

The evidence schema could name an edge vendor but not identify an edge
*measurement*. `DeviceInfo(vendor="qualcomm", name="snapdragon-8gen3")` does not
say whether the number came from a QAIRT/QNN graph on the Hexagon HTP, a LiteRT
GPU delegate, or an ONNX Runtime CPU fallback — three different systems on one
chip, with different latencies by an order of magnitude.

That gap has three concrete consequences:

1. **Numbers are not reproducible.** Without the SDK path and the numeric format,
   a record cannot be re-run by anyone else.
2. **Capability is assumed.** Platform gating is real: `litert_lm.Backend.NPU()`
   **raises at construction** on darwin ("NPU is supported only for Intel
   OpenVINO on Windows"). Any declared capability table is wrong on most hosts.
3. **Vendor metrics are mis-mapped.** Qualcomm's `execution_summary` reports
   *microseconds*, and its `estimated_inference_time` is a steady-state decode
   step, not a time-to-first-token. Both mistakes produce plausible wrong numbers.

## 2. Non-goals

- **No custom kernels at L4.** This spec wires existing SDKs; it does not write
  delegates or QNN ops.
- **No on-device deployment.** We measure; shipping an app is Spec 11.
- **No claim about hardware we cannot probe.** A Qualcomm target stays
  `arch_ready` until a device is actually reachable.
- **No second measurement client.** LiteRT-LM ships an OpenAI-compatible server,
  so the existing client drives it — a parallel harness would diverge.

## 3. Interface

### 3.1 Delegation rule (the design principle this spec establishes)

**The installed packages are the source of truth.** Where a dependency already
defines a concept, we import it rather than restate it:

| Concept | Authoritative source | Why not local |
|---|---|---|
| LiteRT backends | `litert_lm.Backend` (class hierarchy) + `Backend.get_name()` | A local enum drifts; `get_name()` is the SDK's own answer |
| Qualcomm compute units | `qai_hub.client.api_pb.ComputeUnit` protobuf descriptor | Reading the descriptor stays correct if a unit is added |
| Job kinds | `qai_hub.JobType` | Same |
| Package versions | `importlib.metadata` | Recorded per record, not hardcoded |

Only two enums remain local, because **no package names them**:

- `EdgeRuntime` — which SDK produced the number (`litert-lm`, `qai-hub`, `qnn`, …).
- `DeviceKind` — AI Hub's general/family/similar/proxy distinction, which is
  documentation-level rather than an exported enum.

### 3.2 Python surface

```python
from paretoplanner.edge import probe_host, metrics_from_qai_hub
from paretoplanner.evidence import RuntimeStack
from paretoplanner.evidence.stack import DeviceKind

host = probe_host()                 # probes the real SDK, records the reason
host.supports("gpu")                # -> bool
host.probe("npu").reason            # -> "platform-unsupported" | "ok" | ...

stack = RuntimeStack(
    runtime="qai-hub",
    device_kind=DeviceKind.FAMILY,
    compute_unit="npu",
    quant="qnn_w8a8",
    dtype="fp16",
)
stack.identity                      # "qai-hub|npu|fp16|qnn_w8a8"
stack.is_target_measurement         # False for proxy/similar
```

### 3.3 Capability probing contract — three layers

Construction is a **preflight, not a hardware check**: `GPU()` is a plain
dataclass and constructs on a headless machine with no Metal/Vulkan/OpenCL
driver. Reporting that as "GPU available" would let a record claim a GPU
measurement that never ran on a GPU. So capability is reported at an explicit
`ProbeLayer`:

| Layer | Function | Proves |
|---|---|---|
| `sdk_constructible` | `probe_sdk_constructible()` | The SDK accepted the arguments; nothing about hardware |
| `target_executed` | `probe_target_device()` | A 1-op matmul ran, so a driver/delegate initialised |
| execution audit | `ExecutionAudit` | Which unit actually did the work |

`HostProfile.supports()` means constructible; `HostProfile.verified()` means
executed. `probe_target_device()` currently returns "not verified" with a reason,
because it needs an engine and a model — that lands with S6. Until then no record
may claim verified hardware.

Outcomes, all recorded rather than raised: `ok`, `platform-unsupported`,
`not-installed`, `delegate-init-failed`, `unsupported-op`, `compile-failed`,
`oom`, `runtime-error`, `unknown-backend`.

**Partial delegation is the primary edge bug.** Mobile NPU/GPU runtimes rarely
hard-fail on an unsupported op: they delegate a subset and fall the rest back to
CPU with buffer copies and re-quantisation. `ExecutionAudit.is_pure(unit)` fails
closed without audit data, so a run cannot claim purity by default.

## 4. Data contracts

### 4.1 `RuntimeStack` (new, required on measured L4 records)

| Field | Source | Note |
|---|---|---|
| `runtime` | our `EdgeRuntime` | Which SDK |
| `litert_backend` | `Backend.get_name()` | `cpu`/`gpu`/`npu`, validated against the SDK set |
| `backend_config` | `dataclasses.asdict(backend)` | `thread_count`, `gpu_decode_steps_per_sync` — same name, different latency |
| `vision_backend`, `audio_backend` | caller | Separate backends change multimodal latency |
| `litert_lm_version` | `importlib.metadata` | 0.20.0 verified |
| `qai_hub_version` | `importlib.metadata` | 0.59.0 verified |
| `qnn_runtime` | compile options | e.g. `qnn_dlc` |
| `device_kind` | AI Hub device name | proxy/similar are **not** target measurements |
| `is_exact_target` | caller | True only for an exact SKU; `family` is not |
| `compute_unit` | `ComputeUnit` enum | validated against the package descriptor |
| `qai_hub_job_id`, `compile_job_id` | Workbench | reproducibility of a cloud run |
| `numerics` | caller | `NumericsSpec` — two recipes are two systems |
| `spec_decode_draft`, `spec_decode_length` | caller | A bool is not enough: gain depends on draft and lookahead |

**Why `backend_config` and not just the name.** `CPU(thread_count=1)` and
`CPU(thread_count=4)` share a backend name and differ in latency by multiples.
Storing only the name made those indistinguishable. The identity string uses a
full `NumericsSpec.digest()` rather than a hand-picked subset, so a field added
later cannot be silently omitted.

**Why `is_exact_target` and not just `device_kind`.** A `family` device may be a
different OEM SKU with different cooling, RAM and OS build. The original model
treated `family` as the target and was wrong.

### 4.2 `NumericsSpec` (new)

`weight_dtype`, `weight_granularity`, `weight_block_size`, `weight_symmetric`,
`activation_dtype` (explicit `int8`|`int16`|`fp16`|`bf16`|`fp32` — never
"16-bit"), `accumulator_dtype`, `kv_cache_dtype`, `embed_dtype`,
`lm_head_dtype`, `norm_dtype`, `quant_method`, `calibration_set_id`.

`comparable_to()` gates a cross-unit speedup: W4A16 on a Hexagon NPU means int16
affine activations, while on Adreno it means fp16. Those are different functions,
so a ratio between them compares a degraded model against an accurate one.

### 4.3 `Metrics` additions (schema 0.3)

| Group | Fields | Why separate |
|---|---|---|
| streaming | `ttft_*`, `itl_*` | End-to-end, includes sampling |
| static graph | `graph_exec_ms`, `graph_parts` | One compiled graph; not an ITL |
| throughput | `tok_s_per_gpu`, `prefill_tok_s_per_gpu` | Different physics |
| startup | `compile_ms`, `first_load_ms`, `warm_load_ms`, `cold_start_ms` | Four distinct costs |
| memory | `peak_ram_mb`, `ram_increase_low/high_mb`, `artifact_size_mb` | Peak RAM ≠ bytes on disk |
| validity | `n_samples`, `kv_len_start` | A quantile without these is uninterpretable |
| power | `avg_power_mw`, `energy_per_token_mj`, `power_source` | A 3 W NPU ≠ a 9 W GPU |

All optional; `None` means *not measured*, never zero.

### 4.4 Metric mapping, with the traps named

| Vendor key | Unit | Our field | Trap |
|---|---|---|---|
| `estimated_inference_time` | **µs** | `graph_exec_ms` | Not TTFT, and **not an ITL**: one static graph, excludes sampling and host KV |
| `first_load_time` | **µs** | `first_load_ms` | Deserialisation, not end-to-end start |
| `warm_load_time` | **µs** | `warm_load_ms` | Steady-state model swap |
| `compile_time` | **µs** | `compile_ms` | Converter/quantiser cost |
| `estimated_inference_peak_memory` | bytes | `peak_ram_mb` | Runtime peak, **not** artifact size |
| `*_memory_increase_range` | bytes | `ram_increase_low/high_mb` | Both bounds kept: it is a range for a reason |
| `BenchmarkInfo.time_to_first_token_in_second` | s | `ttft_p50_ms` | Native C++, preferred over client timing |
| published `TTFT (s)` | s | `ttft_p50_ms` | ×1000, `vendor_claim` provenance |

Never emitted: any `itl_*` derived from a Qualcomm profile, and any value the
source did not provide.

**`graph_role` is a required argument** on `metrics_from_qai_hub`, because one
number means different things for a decode graph, a prefill chunk, an encoder,
and a full model. Defaulting it would mislabel every non-decode job.

## 5. Implementation plan

- **S1 — Research** ✅ Done. `docs/research/edge-sdk-notes.md`, fetched from the
  LiteRT-LM docs/repo and the AI Hub docs, plus live API probing.
- **S2 — Targets** ✅ `targets/isa.py` + `presets.py`: 15 targets across NVIDIA,
  AMD, Intel, Apple, Qualcomm and CPU, each with an `EvidenceStatus` and a source.
- **S3 — Capability probing** ✅ `edge/capabilities.py`: SDK-derived names,
  platform-gate recording, documented matrix + disagreements.
- **S4 — Metric adapters** ✅ `edge/metrics.py`: µs→ms, range→peak, quantiles from
  samples, TTFT deliberately absent for Qualcomm.
- **S5 — Environments** ✅ `environments/`: edge + rack, validated at load.
- **S6 — LiteRT-LM session runner** ✅ `edge/session.py`: drives `Engine`/`Conversation`
  with `enable_benchmark=True` (preferring native C++ `BenchmarkInfo`, falling back to
  streaming clocks), captures `EnvironmentState` (OS/RAM/power), verifies Layer 2
  `TARGET_EXECUTED` via `verify_target_backend`, and emits validated measured L4
  `EvidenceRecord`s. Tested offline via injectable `engine_factory` + live hook via
  `LITERT_LM_MODEL_PATH`.
- **S7 — AI Hub job submit** ⏳ Next: `submit-profile-job` → `download_profile` →
  `metrics_from_qai_hub`. Needs a Qualcomm API token.

## 6. Acceptance gates

| Gate | Threshold | Status |
|---|---|---|
| **G-sdk-delegation** | No local re-declaration of any concept an installed package defines | ✅ asserted by tests |
| **G-capability-probe** | Backend availability is probed; a declared-but-unavailable backend is rejected | ✅ |
| **G-units** | µs→ms exact and tested; `None` never becomes `0` | ✅ hand-arithmetic test |
| **G-metric-kind** | Qualcomm graph time never populates `ttft_*` **or** `itl_*` | ✅ asserted as an absence |
| **G-graph-role** | `graph_role` is required, so a prefill job cannot be labelled decode | ✅ `TypeError` without it |
| **G-memory-kind** | `peak_ram_mb` never populates `artifact_size_mb`; both range bounds kept | ✅ |
| **G-quantile-honesty** | No p95 below `MIN_SAMPLES_FOR_P95` (40); `n_samples` recorded | ✅ one outlier is not a p95 |
| **G-numerics** | A cross-unit speedup requires `NumericsSpec.comparable_to()` | ✅ int16 vs fp16 refuses |
| **G-identity-complete** | Identity digests every numeric field, not a hand-picked subset | ✅ |
| **G-preflight** | Construction is reported as `sdk_constructible`, never verified hardware | ✅ |
| **G-delegation-audit** | `ExecutionAudit.is_pure()` fails closed without data | ✅ |
| **G-proxy** | Proxy/similar devices are not target measurements | ✅ |
| **G-edge-identity** | A measured L4 record without `runtime_stack` is rejected | ✅ validator + test |
| **G-naming** | Backend names identical with and without the SDK installed | ✅ |
| **G-session** | A real LiteRT-LM session emits a measured L4 record | ✅ `test_edge_session.py` |

## 7. Consumers

- **QuickScale:** the edge tier of the sovereign story — what runs when the cloud
  API is unavailable, priced under `sovereign_capex`.
- **Meghdoot:** the Call Companion's on-device fallback; the `RuntimeStack`
  identity is what makes two devices' numbers comparable in one dashboard.
- **Sarthi:** TTFT-critical voice, so the LiteRT-LM published table and our own
  session measurement are the inputs to its edge-fallback budget.

## 8. What is already built

```
src/paretoplanner/targets/       isa.py, presets.py (15 targets)
src/paretoplanner/edge/          capabilities.py, metrics.py, session.py
src/paretoplanner/environments/  EdgeDevice, EdgeEnvironment, RackEnvironment, loader
src/paretoplanner/evidence/      metrics.py (leaf), stack.py (RuntimeStack)
examples/                        edge-mac-lite.yaml, edge-snapdragon-qnn.yaml
tests/                           test_targets.py (18), test_edge.py (48), test_environments.py (15)
```

Verified on this host: `cpu` and `gpu` construct; `npu` refuses with
`platform-unsupported`; `litert-lm-api==0.20.0`, `qai-hub==0.59.0`.

## 8a. Corrections from the Gemini-4-Neon edge review

The layer was committed once, reviewed, and three mappings were found to be
measurement-semantics errors that would have passed every unit test. All are now
fixed and each has a test:

| # | Defect | Fix |
|---|---|---|
| 1 | `estimated_inference_time` → `itl_p50_ms` | → `graph_exec_ms`, with a required `graph_role`. A static graph is not an inter-token interval |
| 2 | `estimated_inference_peak_memory` → `artifact_mb` | → `peak_ram_mb`; `artifact_size_mb` is separate; range bounds preserved |
| 3 | `first_load_time` → `cold_start_ms`, `warm_load_time` dropped | → `first_load_ms` / `warm_load_ms`; `cold_start_ms` reserved for end-to-end start |
| 4 | `litert_backend` name discarded the backend's config | `backend_config` stores the dataclass fields; identity includes them |
| 5 | `family` treated as an exact target | `is_exact_target` explicit, False for family/similar/proxy |
| 6 | Flat `dtype`/`quant` hid a numerical difference | `NumericsSpec` + `comparable_to()` gate |
| 7 | p95 over 5 samples reported as a tail | `MIN_SAMPLES_FOR_P95 = 40`; `n_samples` and `kv_len_start` recorded |
| 8 | Construction reported as hardware availability | `ProbeLayer`; `verified()` separate from `supports()` |
| 9 | `BenchmarkInfo` (native TTFT) unused | `metrics_from_litert_benchmark_info()` |
| 10 | No partial-delegation model | `ExecutionAudit.is_pure()` |
| 11 | Nearest-rank used `round()` (banker's rounding) | `ceil(q*n)`, the standard definition |
| 12 | No power/energy dimension | `avg_power_mw`, `energy_per_token_mj`, `power_source` |

Deferred, with reasons: a `MeasurementSource` enum forcing an opt-in before
mixing `vendor_published` rows with measured ones (belongs with the planner query
layer, spec 00-core); thermal/DVFS `EnvironmentState` (belongs with S6, which has
the device in hand); and golden contract tests against real captured
`download_profile()` payloads (needs a Qualcomm Workbench token).

## 9. Open questions

1. Which `.litertlm` bundle is the canonical benchmark model? The published table
   uses Gemma-4-E2B (2.58 GB), which is a 2.5 GB download per machine.
2. Does AI Hub's `download_profile` need a paid Workbench tier for repeated runs?
3. NPU numerics: does an NPU profile pass our parity gate at 1e-2, or does
   quantisation force a separate tolerance? Must be measured, not assumed.
