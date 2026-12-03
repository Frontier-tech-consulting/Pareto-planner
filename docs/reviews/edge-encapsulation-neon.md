# Edge encapsulation review — gemini-4-neon

Usage: `{"candidatesTokenCount": 4937, "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 4937}], "promptTokenCount": 1584, "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1584}], "serviceTier": "standard", "thoughtsTokenCount": 10029, "totalTokenCount": 16550}`

---

### Direct Answers to (a)–(f)

#### (a) `RuntimeStack` decomposition
- **Defect:** `RuntimeStack` conflates five orthogonal axes with different lifecycles and causal roles: (1) compiled artifact identity (`dtype`, `quant`), (2) workload/decoding algorithm (`spec_decode`, which is not even a boolean—it depends on draft model, draft length $k$, and acceptance rate), (3) host client SDK (`qai_hub_version` is the submitting laptop's wheel, not the phone's runtime), (4) target hardware/runtime (`device_kind`, `qnn_runtime`, OS/driver), and (5) requested vs. actual execution placement (`compute_unit`, `litert_backend`). Additionally, `is_target_measurement` only excludes `proxy`/`similar`, silently treating `family` (which dispatches across different OEM SKUs with different cooling/RAM/OS builds) as an exact target.
- **Concrete fix:** Split into four immutable records attached to every measurement:
  1. `ArtifactSpec` (`model_id`, `artifact_sha256`, `format`, structured `NumericsSpec`).
  2. `TargetDevice` (`device_name`, `soc`, `os_build`, `driver_version`, `device_kind`, `is_exact_target` = True *only* for exact SKU match).
  3. `ExecutionRuntime` (`edge_runtime`, `on_device_runtime_version`, `client_sdk_version`, full typed `backend_config`, `requested_compute_unit`).
  4. `WorkloadConfig` (`prompt_tokens`, `gen_tokens`, `kv_len_start`, `batch_size`, structured `decoding_config`).
- **Falsification observation:** If two runs with identical current `RuntimeStack` values never diverge by >2% when varying `qai_hub` remote QNN/driver versions, `thread_count`, `gpu_decode_steps_per_sync`, OEM SKU within a `family`, or speculative draft model—and no analysis ever needs to group independently by artifact vs. runtime—then a flat `RuntimeStack` causes no semantic error.

#### (b) Mapping Qualcomm `estimated_inference_time` to `itl_p50_ms`
- **Defect:** `estimated_inference_time` is **neither** decode ITL **nor** end-to-end single-token latency with prefill. It is the steady-state microbenchmark time of *one invocation of whatever static graph was submitted*. Mapping it to `itl_p50_ms` introduces three errors:
  1. **Graph-role conflation:** QNN LLMs are normally split into separate static graphs (e.g., `AR-1` decode, `AR-128` prefill, often sharded across multiple context-binary parts due to buffer limits). One job may be a prefill chunk, a vision encoder, or 1/4 of a sharded decode step.
  2. **Boundary omission:** Even for an unsharded `AR-1` decode graph, repeated static execution omits tokenization/detokenization, sampling, host KV-cache pointer/ring updates, and inter-part synchronization—making it a lower bound, not real ITL.
  3. **Fabricated quantile:** `estimated_inference_time` is a profiler summary estimate, not guaranteed nearest-rank `p50`, and hides tail variance.
- **Concrete fix:** Map `estimated_inference_time` to `graph_exec_time_ms` (unlabelled as `p50`). Require a mandatory `GraphRole` tag on every QAI Hub job (`decode_step(ar_len, kv_len, part_idx, num_parts)`, `prefill_chunk(...)`, `encoder`, `full_model`). Only derive `decode_graph_lower_bound_ms` by summing all parts of an `AR-1` decode graph, flagged `excludes_host_overhead=True`, and never place it in the same `itl_p50_ms` column as end-to-end streaming measurements.
- **Falsification observation:** Compare on-device end-to-end QNN Genie LLM decode `itl_p50_ms` against a single `qai_hub` `InferenceJob`'s `estimated_inference_time` at identical KV-cache length across single-part, multi-part, and prefill jobs. If they agree within <3% without part summation or host overhead accounting, direct mapping to `itl_p50_ms` is valid.

#### (c) LiteRT-LM TTFT/ITL via Python API vs. OpenAI server vs. `enable_benchmark=True`
- **Defect:** Treating `Conversation.send_message_async(str)` inter-chunk deltas as "real per-token step samples" is broken, and falling back to the OpenAI HTTP server makes timing *worse*:
  1. **Chunk $\neq$ token:** Detokenizer buffering (multi-byte UTF-8, SentencePiece whitespace) means `num_chunks != num_tokens`. Worse, with `GPU(gpu_decode_steps_per_sync=K)` ($K > 1$), the engine syncs every $K$ steps, producing bursts ($K-1$ near-zero intervals + 1 long interval); nearest-rank `p50` then reads near 0 ms while `p95` reads the sync batch latency.
  2. **HTTP server adds noise:** Loopback TCP, SSE framing, JSON serialization, and server event-loop jitter corrupt sub-10 ms mobile decode measurements; only use it when explicitly benchmarking HTTP serving.
  3. **Ignoring native instrumentation:** `enable_benchmark=True` activates C++ `BenchmarkInfo` inside LiteRT-LM (capturing native init time, prefill token count/rate, decode token count/rate, and C++-side TTFT free of Python GIL and detokenizer chunking). Leaving it `False` throws away the cleanest measurement path.
- **Concrete fix:** Enable `enable_benchmark=True` and extract native `BenchmarkInfo` fields from the `litert_lm` 0.20.0 session/response as `engine_reported_*` metrics. If you also time `send_message_async`, store those separately as `client_stream_ttft_ms` and `client_inter_chunk_ms`, log `num_chunks` alongside `num_tokens` (via `Engine.tokenize`), and invalidate per-token quantile reporting whenever `num_chunks != num_tokens` or `gpu_decode_steps_per_sync > 1`. If true per-token `p50`/`p95` is required and `litert_lm` 0.20.0 only exposes aggregate rates in `BenchmarkInfo`, invoke the native C++ benchmark CLI rather than the HTTP server.
- **Falsification observation:** Run `litert_lm` with `enable_benchmark=True` under `GPU(gpu_decode_steps_per_sync=4)` vs `=1` on a 64-token generation containing multi-byte UTF-8 characters. If `num_chunks == num_tokens` always, `send_message_async` inter-chunk p50/p95 matches C++ step timing within <2%, and `enable_benchmark=True` adds no distinct metrics, then async chunk timing is sufficient.

#### (d) Probing-by-construction vs. observed failure/delegation surface
- **Defect:** Probing-by-construction fails on three fronts:
  1. **Dataclass init proves nothing about hardware:** `CPU()` and `GPU()` are plain dataclasses; `GPU()` succeeds on a headless machine with no Vulkan/Metal/OpenCL driver, and `NPU()` only checks `sys.platform` without verifying an actual NPU, OpenVINO/QNN driver, or valid libraries in `litert_dispatch_lib_dir`.
  2. **Host $\neq$ target:** Probing the Python host says nothing about an ADB-attached phone or remote QAI Hub device.
  3. **Silent partial delegation is the primary edge bug:** Mobile NPU/GPU runtimes rarely hard-fail on unsupported ops; they delegate a subset and silently fall back remaining ops to CPU with expensive buffer copies/re-quantization. Labeling a run `compute_unit=NPU` when 35% of wall time ran on CPU invalidates hardware comparisons.
- **Concrete fix:** Implement a three-layer model:
  1. Rename host construction probe to `sdk_constructible` (preflight only, never `hardware_available`).
  2. Add a target-device sentinel probe (compile + run a 1-op MatMul on the target backend) to verify driver/delegate initialization.
  3. Attach an `ExecutionAudit` to every measurement and failure: structured failure reason (`compile_failed`, `unsupported_op(op, dtype, shape)`, `oom`, `delegate_init_failed`), plus **actual delegation breakdown** parsed from QAI Hub `layer_details` / LiteRT partition logs (`ops_by_unit`, `time_fraction_by_unit`, `num_partitions`), flagging `partial_delegation=True` whenever fallback occurs.
- **Falsification observation:** If across your model suite and target devices, `Backend()` construction always yields 100% op delegation with zero delegate init failures and zero CPU fallback ops (verified by per-layer profiler traces), then construction-only probing suffices.

#### (e) Numerics/quantisation facts required to compare NPU vs. GPU
- **Defect:** Flat `dtype` and `quant` strings hide the fact that mobile NPU and GPU runs usually execute **different numerical functions**. "W4A16" on a Hexagon NPU typically means 4-bit weights with **integer INT16 affine activations** and LUT-approximated Softmax/RMSNorm, whereas on a mobile GPU it means 4-bit weights dequantized to **FP16 activations/accumulators**. Without weight block granularity, exception layers (`embed`/`lm_head`), KV-cache precision, calibration method, and an output-quality anchor, an NPU latency number may represent a degraded model compared against an accurate GPU model.
- **Concrete fix:** Replace `dtype`/`quant` with a structured `NumericsSpec`:
  - `weight_dtype`, `weight_granularity` (`per_tensor`|`per_channel`|`block`), `weight_block_size`, `weight_symmetric`, `scale_dtype`
  - `activation_dtype` (explicitly `int8`|`int16`|`fp16`|`bf16`—never ambiguous "16-bit")
  - `kv_cache_dtype`, `accumulator_dtype`
  - `layer_exceptions` (`embed_dtype`, `lm_head_dtype`, `norm_dtype`)
  - `quant_method` (`rtn`|`gptq`|`awq`|`spinquant`|`qat`) and `calibration_set_id`
  
  Attach a mandatory `QualityAnchor` per artifact (reference corpus perplexity and/or top-1 logit agreement vs. FP16 baseline). Forbid direct "speedup" ratios between NPU and GPU unless `NumericsSpec` matches; otherwise compare only on an **iso-quality Pareto frontier** (latency/memory vs. $\Delta\text{PPL}$).
- **Falsification observation:** Evaluate perplexity and latency on an NPU `W4A16(int16)` artifact vs. a GPU `W4A16(fp16)` artifact of the same LLM while varying `weight_block_size` (32 vs. per-channel) and `lm_head` precision (`W4` vs. `W8`). If perplexity stays within <0.1 and latency within <5% across these variants, flat `dtype`/`quant` strings are sufficient.

#### (f) What makes measurements non-reproducible across machines or same-model devices
- **Defect:** The design records zero **thermal/DVFS, power/scheduler, firmware/SoC-variant, cache, or cloud-provenance** state. Two identical-SKU phones routinely differ by 20–60% due to:
  1. **Thermal/DVFS throttling:** Cold burst runs vs. thermally throttled steady-state runs (no pre/post SoC/skin temperature, thermal status, warmup count, or cooldown duration).
  2. **Power & scheduling state:** Charging vs. battery (charging raises thermal baseline), battery %, screen-on compositor contention, CPU big.LITTLE affinity, and QNN HTP performance profile (`burst` vs. `sustained_high_performance` vs. `balanced`).
  3. **Hidden hardware/firmware drift:** Same marketing phone name shipping different SoCs (e.g., Snapdragon vs. Exynos), different Android OS builds, Hexagon/Adreno driver versions, or silent QAI Hub server-side compiler upgrades.
  4. **Cache & session state:** Cold vs. warm filesystem/shader cache (`cache_dir`), background RAM pressure/zRAM swap, and `Conversation` KV-cache accumulation across turns.
  5. **Cloud farm opacity:** Missing `qai_hub` `job_id`, `compile_job_id`, timestamp, and multi-run replication across queue slots.
- **Concrete fix:** Capture an `EnvironmentState` pre/post-run (`soc_id`, `os_build_fingerprint`, `driver_version`, `htp_perf_profile`, `cpu_affinity`, `temp_start_c`, `temp_end_c`, `thermal_status`, `battery_pct`, `is_charging`, `screen_on`, `avail_ram_mb`, `cache_state`, `warmup_runs`, `cooldown_sec`, `qai_hub_job_id`, `compile_job_id`, `artifact_sha256`). Add a thermal stability gate tagging runs as `burst` vs. `sustained` and flagging `thermally_throttled=True` if temperature rises past threshold or per-iteration latency drifts >5% monotonically.
- **Falsification observation:** Execute 20 consecutive runs of the same binary on two identical retail phones (one cooled/unplugged/screen-off, one pre-heated/charging/screen-on) across two OS patch levels. If median and p95 latency stay within <3% across all conditions, omitting `EnvironmentState` does not break reproducibility.

---

### Additional Defects Not Asked About

1. **Mapping `estimated_inference_peak_memory` to `artifact_mb` (Item 4)**
   - **Defect:** `estimated_inference_peak_memory` is **runtime peak RAM** (activations + buffers + runtime overhead + loaded weights), not model artifact size on disk (`artifact_mb`). Worse, Qualcomm added `inference_memory_increase_range -> (lower, upper)` specifically because `estimated_inference_peak_memory` includes noisy baseline process RSS and is deprecated/missing on newer profiles. The byte-to-MB base (`1024**2` vs. `1000**2`) is also unspecified, and single-shard peak RAM does not equal full multi-shard LLM peak RAM.
   - **Concrete fix:** Separate `artifact_size_mib` (computed directly from compiled file bytes / `1024**2`) from `peak_ram_mib` and `ram_increase_range_mib: tuple[float, float]`, preserving QAI Hub's `(lower, upper)` bounds instead of dropping them.
   - **Falsification observation:** Compare compiled QNN `.bin` file size on disk against `estimated_inference_peak_memory` across models with varying KV-cache lengths. If they always match within <5%, conflating them is harmless.

2. **Discarding `litert_lm.Backend` configuration fields via `Backend.get_name()` (Item 1)**
   - **Defect:** Storing `litert_backend` as `'cpu'|'gpu'|'npu'` discards `CPU.thread_count`, `GPU.gpu_decode_steps_per_sync`, `NPU.litert_dispatch_lib_dir`, and `Engine`'s separate `vision_backend`/`audio_backend`. These parameters change latency and tail distribution by multiples while producing identical `litert_backend` strings.
   - **Concrete fix:** Persist the serialized `Backend` dataclass (all resolved fields) plus `vision_backend` and `audio_backend` inside `ExecutionRuntime.backend_config`.
   - **Falsification observation:** Benchmark `CPU(thread_count=1)` vs. `CPU(thread_count=4)` and `GPU(gpu_decode_steps_per_sync=1)` vs. `GPU(gpu_decode_steps_per_sync=4)`. If TTFT and ITL p50/p95 vary by <3%, discarding fields is lossless.

3. **Unconditioned nearest-rank `p50`/`p95` over non-stationary autoregressive decode steps (Item 4)**
   - **Defect:** Mobile LLM decode is KV-cache memory-bandwidth bound; per-token latency increases monotonically with context length and across turns of a stateful `Conversation`. Aggregating a non-stationary series into a single nearest-rank `p50`/`p95` conflates sequence-length growth with runtime jitter, and nearest-rank `p95` on short generations ($n < 20$) degenerates to the single max sample.
   - **Concrete fix:** Enforce a fresh `Conversation` per isolated trial (or log `turn_idx`), record `prompt_tokens`, `gen_tokens`, `kv_len_start`, `kv_len_end`, and `n_samples` on every record, and refuse/flag `p95` when `n_samples < 40`. For long contexts, report `ms_per_kv_token` slope alongside fixed-window quantiles.
   - **Falsification observation:** Measure per-token step latency at `kv_len=128` vs. `kv_len=4096` and compute `p95` at $n=10$ vs. $n=200$. If latency has zero slope with `kv_len` and `p95` is stable at small $n$, unconditioned nearest-rank quantiles are valid.

4. **Mixing vendor-published tables into the measured `Metrics` pipeline (Item 4)**
   - **Defect:** `metrics_from_litert_published` outputs the same `Metrics` type as live measurements, while `is_target_measurement` only filters `proxy`/`similar` devices. Vendor tables omit thermal regime, cache state, prompt/gen length, and quantile definitions, so silently joining them with measured rows corrupts co-design trade-offs.
   - **Concrete fix:** Add a mandatory `MeasurementSource` enum (`measured_local_device`, `measured_cloud_target`, `measured_cloud_proxy`, `vendor_published`) and require an explicit opt-in flag before any query/plot combines `vendor_published` with measured records.
   - **Falsification observation:** Reproduce a published LiteRT-LM table row on the identical retail phone using your framework. If your measured TTFT, ITL, and memory match the published table within <5% without undisclosed tuning, treating them as equivalent is safe.

5. **Conflating `first_load_time` with `cold_start_ms` and dropping `warm_load_time` (Item 4)**
   - **Defect:** Mapping `first_load_time -> cold_start_ms` and discarding `warm_load_time` conflates runtime model deserialization/init with end-to-end app/engine cold start (which may include compilation or I/O) and loses steady-state model-swap latency (critical when mobile apps evict and reload models under memory pressure).
   - **Concrete fix:** Map `first_load_time -> first_load_ms` and `warm_load_time -> warm_load_ms` explicitly, keep `compile_time -> compile_ms` separate, and reserve `cold_start_ms` strictly for end-to-end engine creation through ready state.
   - **Falsification observation:** Inspect `first_load_time` vs. `warm_load_time` across QAI Hub jobs. If they are equal within <5% and match full engine cold-start latency, dropping `warm_load_time` is harmless.

6. **Offline-only unit tests hide pre-1.0 SDK schema drift (Item 5)**
   - **Defect:** Both `litert-lm-api` (`0.20.0`) and `qai-hub` (`0.59.0`) are pre-1.0. Pure offline mock tests stay green when Qualcomm removes/renames `execution_summary` keys (causing `us_to_ms(None) -> None` silent data loss) or when `litert_lm` alters `send_message_async` chunk dicts or `NPU()` error messages.
   - **Concrete fix:** Keep the fast unit tests, add golden contract tests backed by real captured `download_profile()` payloads (legacy, range-based, sharded, and CPU-fallback profiles) and real `litert_lm` `enable_benchmark=True` outputs, and fail loudly on missing expected schema keys instead of silently coercing to `None`.
   - **Falsification observation:** Upgrade `qai-hub` and `litert-lm-api` across 3+ minor versions against live outputs; if zero keys, types, or exception strings change, offline mocks alone are adequate.

7. **Missing energy/power dimension in an edge co-design framework**
   - **Defect:** On battery-powered SoCs, an NPU at 3 W and a GPU at 9 W with identical burst ITL are radically different operating points (3x battery drain and completely different sustained thermal limits). Measuring only latency and memory optimizes for burst speed at the expense of deployability.
   - **Concrete fix:** Add optional, method-tagged power/energy fields (`avg_power_mw`, `energy_per_token_mj`, `power_source`: `external_meter`|`pmic_sysfs`|`battery_stats`|`unavailable`) so real power measurements integrate cleanly without guessed proxies.
   - **Falsification observation:** If your co-design target is exclusively wall-powered, actively cooled edge hardware with no thermal throttling or power cap, omitting power/energy does not distort co-design decisions.

