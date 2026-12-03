# Edge SDK research notes — verified 2026-12-02

Authoritative facts gathered from live docs and installed packages. These are the
source for `targets/`, `edge/`, and `evidence.RuntimeStack`. Nothing here is
recalled from memory; every row was fetched or probed.

---

## 1. LiteRT-LM (Google AI Edge)

- Repo: `github.com/google-ai-edge/LiteRT-LM` (Apache-2.0, 7.0k★, 3,289 commits)
- Docs: `ai.google.dev/edge/litert-lm` (redirects to `developers.google.com/edge/litert-lm`)
- PyPI package: **`litert-lm-api`** — installed and verified at **0.20.0**
- Import name: **`litert_lm`**
- Python ≥ 3.11 (3.10 support ended in 0.20.0; Python 3.10 is deprecated with a
  `FutureWarning` and `cp310` wheels stop at 0.21.0)
- Platforms: Linux, macOS, Windows, Android (aarch64 + x86_64)

### Verified API surface (probed from the installed wheel)

```python
litert_lm.Engine(
    model_path: str,
    backend: Backend = CPU(thread_count=None),
    max_num_tokens: int | None = None,
    max_num_images: int | None = None,
    cache_dir: str | None = None,
    vision_backend: Backend | None = None,
    audio_backend: Backend | None = None,
    lora_rank_config: ... = None,
    activation_data_type: ... = None,
    enable_benchmark: bool = False,
    use_ringbuffers_local_attention: bool | None = None,
    enable_ynnpack: bool | None = None,
    max_vision_tokens_per_image: int | None = None,
    selected_signatures: Sequence[str] | None = None,
    enable_debugger: bool | None = None,
    **kwargs,
)
```

`Engine` methods: `create_conversation`, `create_session`, `tokenize`,
`detokenize`, `close`, `activation_data_type`, `audio_backend`, `vision_backend`,
`bos_token_id`, `eos_token_ids`, `cache_dir`, `enable_debugger`,
`enable_speculative_decoding`, `speculative_decoding_config`, `enable_ynnpack`,
`lora_rank_config`, `max_num_images`, `max_num_tokens`,
`max_vision_tokens_per_image`, `selected_signatures`,
`use_ringbuffers_local_attention`.

`Backend`: `CPU`, `GPU`, `NPU`, plus `get_name()`. Verified behaviour:

| Expression | Result on this machine (darwin, arm64) |
|---|---|
| `Backend.CPU()` | `CPU(thread_count=None)`, name `cpu` |
| `Backend.GPU()` | `GPU(gpu_decode_steps_per_sync=None)`, name `gpu` |
| `Backend.NPU()` | **raises `RuntimeError`**: "NPU is supported only for Intel OpenVINO on Windows. Current platform is 'darwin'." |

**This is the single most important fact for the edge layer:** backend
availability is *platform-gated at construction time*, so it must be probed, not
assumed. A capability matrix that assumes NPU because the datasheet says NPU is
wrong on every non-Windows host.

`LogSeverity`: `DEBUG`, `INFO`, `ERROR`, `FATAL`, `SILENT`.

### Linux/macOS/Android NPU note

The CLI overview's backend matrix is explicit:

| Acceleration | Android | iOS | macOS | Windows | Linux | IoT |
|---|---|---|---|---|---|---|
| CPU | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| GPU | ✅ | ✅ | ✅ | ✅ | ✅ | - |
| NPU | ✅ | - | - | 🚀 (Intel OpenVINO) | - | - |

So "NPU" means **Android mobile NPU** or **Windows Intel OpenVINO**. On macOS
there is no LiteRT-LM NPU path at all — Apple Silicon acceleration is GPU/Metal.

### Other LiteRT-LM facts that affect benchmarking

- **CLI ships an OpenAI-compatible server** (`developers.google.com/edge/litert-lm/cli/openai_server`).
  This means one measurement client can drive LiteRT-LM exactly like `llmd`/vLLM.
- **MTP (multi-token prediction)** is enabled via
  `enable_speculative_decoding=True`; docs say MTP is "universally recommended
  for all tasks on GPU backends".
- **`enable_benchmark`** is a real Engine flag — the built-in benchmark path.
- **`ThinkingConfig(enable_thinking, thinking_token_budget)`** with `-1` =
  unlimited, `0` = disabled; reasoning tokens arrive on a separate `thought`
  channel, so they must not be counted as output tokens silently.
- v0.20.0 note: benchmark init time no longer double-counts engine creation.
  This matters — the same bug would have inflated `cold_start_ms`.

### Published metrics worth citing as `vendor_claim`

The overview publishes, per platform+backend: **Prefill (tk/s)**, **Decode
(tk/s)**, **Time to First Token (s)**, **Peak CPU Memory (MB)**. Examples
(Gemma-4-E2B, 2.58 GB): Samsung S26 Ultra CPU 557/47 prefill/decode, TTFT 1.8 s,
1733 MB; M4 Max GPU 7835/160, TTFT 0.1 s, 1623 MB.

These map almost exactly onto our `Metrics` model (`ttft_*`, `itl_*`,
`tok_s_per_gpu`) plus a memory field we do not yet have.

---

## 2. Qualcomm — QAIRT / QNN / AI Hub Workbench

The URL supplied (`docs.qualcomm.com/doc/80-70033-15B/topic/ai-ml-developer-workflow.html`)
is JS-rendered and returned an empty body. The same material was reached through
the AI Hub docs, which are the authoritative written source for the workflow:

- QAIRT (Qualcomm AI Runtime) is the **overall SDK**, and it *overarches* QNN.
  AI Hub Workbench "references QAIRT for the overall SDK and versioning, and QNN
  for the runtime APIs and tools used on device today" (`dev.aihub.qualcomm.com/docs/`).
- QAIRT targets **Kryo CPU**, **Adreno GPU**, **Hexagon NPU**, and Sensing Hub,
  on Snapdragon and Dragonwing.
- SDK tools produce artifacts that QAIRT consumes at run time: converters and
  quantizers.
- Deployment runtimes available from AI Hub: **QAIRT (QNN)**, **TensorFlow Lite
  (LiteRT)**, **ONNX Runtime**.

### AI Hub device model (verified)

`qai_hub.Device(name, os, attributes)`; `Client.get_devices(...)`; CLI
`qai-hub list-devices`. Four device *kinds*:

| Kind | Meaning | Benchmark consequence |
|---|---|---|
| General | Runs on exactly the named device | The only kind admissible as `measured` for that device |
| **Family** (name ends `(Family)`) | Runs on any variant of that family | Acceptable, but the exact variant must be recorded |
| Similar | Substitute compilation target for a device not hosted | Compatibility only — **not** a measurement of the target |
| **Proxy** (name ends `(Proxy)`) | Substitute device standing in for a non-hosted device | "metrics, performance, and accuracy on the actual device will vary". Proxy metrics are **always run on the NPU** |

⇒ `G-proxy` gate: a Proxy record may never be labelled as the real device. It is
a `vendor_claim`-class datum about a *different* device.

Device attributes are filterable: `format:phone|tablet`,
`framework:tflite|qnn|onnx`, `vendor:google|samsung|xiaomi|oneplus`,
`os:android`, `chipset:qualcomm-snapdragon-<n>` (429, 670, 678, 730, 730g, 765g,
778g, 845, 855, 865+, 888, 8gen1, 8gen2, …).

### `execution_summary` keys (read from `qai_hub.client` source)

Base set (profile major_version 1):

| Key | Type | Units |
|---|---|---|
| `estimated_inference_time` | int | **microseconds** |
| `estimated_inference_peak_memory` | int | bytes |
| `first_load_time` | int | **microseconds** (cold load) |
| `first_load_peak_memory` | int | bytes |
| `warm_load_time` | int | **microseconds** |
| `warm_load_peak_memory` | int | bytes |
| `compile_time` | int | microseconds |
| `compile_peak_memory` | int | bytes |

Minor version ≥ 1 adds per-stage ranges, each a `(lower, upper)` byte pair:
`compile_memory_increase_range`, `first_load_memory_increase_range`,
`warm_load_memory_increase_range`, `inference_memory_increase_range`.

**Unit trap:** these are *microseconds*, while every `_ms` field in our
`Metrics` is milliseconds. A 1000× error here would understate latency by three
orders of magnitude. Conversion is mandatory and tested.

**`estimated_inference_time` is a single-token microbenchmark**, not a serving
latency: the docs describe a "tight loop" of repeated inference to reach steady
state. It is therefore closest to our `itl_p50_ms` (decode step time), **not**
`ttft_p95_ms`. Mapping it to TTFT would be a category error.

### Compute units (protobuf enum, verified)

`COMPUTE_UNIT_UNSPECIFIED`, `COMPUTE_UNIT_CPU`, `COMPUTE_UNIT_GPU`,
`COMPUTE_UNIT_NPU` — the layer-detail `compute_unit` string has the
`COMPUTE_UNIT_` prefix stripped.

### Job kinds and CLI

`qai-hub upload-model`, `submit-compile-job`, `submit-profile-job`,
`submit-compile-and-profile-jobs`, `list-devices`, `list-frameworks`; `--clone`,
`--wait`, `--compile_options`, `--profile_options`. Verified installable:
**`qai-hub==0.59.0`**.

Compile options carry real runtime knobs, e.g.
`--target_runtime qnn_dlc --qnn_options default_graph_htp_precision=FLOAT16;default_graph_htp_optimizations=O=3`,
and profile options e.g. `--tflite_options number_of_threads=4;qnn_htp_precision=kHtpQuantized`.

⇒ The **runtime choice is part of the measurement identity**: a QNN/HTP FP16
number and a TFLite GPU-delegate number on the same Snapdragon are different
systems.

### Memory reporting caveat

On Android/Linux, memory is reported as a **range** (best case = full reuse of
malloc pages, worst case = none). `NpuMemory` in the process is not HTP memory —
HTP memory requires profiling and appears in the QNN HTP Analysis report. So a
"memory" figure without naming which of these it is, is not comparable.

---

## 3. Consequences for the codebase

1. `DeviceInfo` alone is insufficient. A number is produced by **silicon + SDK +
   backend + compute unit**, and any of those changing makes it a different
   system. Add `RuntimeStack` to the evidence record.
2. Backend availability must be **probed**, not declared — `Backend.NPU()` raises
   on darwin, so a declared capability matrix would be wrong.
3. Edge benchmarking is only testable without hardware if the capability layer is
   separable from the execution layer. That is the virtualization requirement.
4. Unit conversion (µs→ms) and metric-kind mapping (decode-step ≠ TTFT) are the
   two places this integration can silently lie, so both get explicit tests.
5. LiteRT-LM's OpenAI-compatible server means **one measurement client** can
   drive edge and datacenter engines — no second harness.

---

## Correction log — Gemini-4-Neon review, 2026-12-02

The review (`docs/reviews/edge-encapsulation-neon.md`, 21 findings) was run
against the *committed* first version of the layer. Twelve findings were real
defects in it; several would have silently corrupted measurements. What the
review changed, verified against the installed packages where it mattered:

**Verified against `litert_lm` 0.20.0 during this pass:**

- `BenchmarkInfo` is a real dataclass with exactly these fields, read from the
  installed package: `init_time_in_second`, `time_to_first_token_in_second`,
  `last_prefill_token_count`, `last_prefill_tokens_per_second`,
  `last_decode_token_count`, `last_decode_tokens_per_second`.
  `Conversation.get_benchmark_info()` returns it. The review was right that
  `enable_benchmark=True` gives native C++ timing and we were discarding it.
- `Backend.CPU` fields are `['thread_count']`, `Backend.GPU` is
  `['gpu_decode_steps_per_sync']`, `Backend.NPU` is
  `['litert_dispatch_lib_dir']`. Confirms that storing only `get_name()` threw
  away latency-relevant configuration.
- `Backend.NPU()` still raises `RuntimeError` on darwin, quoting
  "NPU is supported only for Intel OpenVINO on Windows. Current platform is
  'darwin'." Unchanged.

**Two review points I checked and rejected as stated:**

- The review claimed `NPU()` "only checks `sys.platform` without verifying an
  actual NPU". The observed message is a platform check, but the constructor also
  accepts `litert_dispatch_lib_dir`, so the SDK's own gate is not the whole
  availability story. The conclusion (do not treat construction as proof) stands
  and is implemented via `ProbeLayer`; the characterisation of the SDK internals
  is not something this repo can assert.
- The review proposed `itl_p50_ms` be replaced by a
  `decode_graph_lower_bound_ms` from summing graph parts. Summing shards assumes
  no inter-part synchronisation cost, which is itself an unmeasured assumption.
  We instead record `graph_exec_ms` + `graph_parts` and refuse to place it in the
  ITL column; a lower bound is only meaningful once the synchronisation overhead
  is measured.
