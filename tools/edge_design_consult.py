#!/usr/bin/env python3
"""Focused gemini-4-neon consultation on edge-device method encapsulation.

This is an *advisory* ask, not a spec review: it puts a concrete design in front
of the frontier model and asks what is wrong with it. Used to sanity-check the
edge layer design before more code is written on top of it.
"""

from __future__ import annotations

import json
import os
import sys

import requests

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

DESIGN = r"""
# Design under review: how to encapsulate edge-device (mobile phone / SoC)
# measurement methods in a Python inference co-design framework.

## What the edge SDKs actually provide (verified against installed packages)

### Google LiteRT-LM (`litert-lm-api` 0.20.0, import `litert_lm`)

`litert_lm.Backend` is NOT a string enum. It is an ABC hierarchy:

    class Backend(ABC): ...
    @dataclass class CPU(Backend):  thread_count: int | None = None
    @dataclass class GPU(Backend):  gpu_decode_steps_per_sync: int | None = None
    @dataclass class NPU(Backend):  litert_dispatch_lib_dir: str | None = None

    Backend.get_name(instance) -> type(instance).__name__.lower()   # 'cpu'|'gpu'|'npu'

Critical: `NPU()` raises RuntimeError at *construction* on non-Windows/macOS:
    "NPU is supported only for Intel OpenVINO on Windows. Current platform is 'darwin'."

So availability must be probed by attempting construction.

Engine API:
    litert_lm.Engine(model_path, backend=CPU(), max_num_tokens=..., cache_dir=...,
                     vision_backend=..., audio_backend=..., enable_benchmark=False,
                     enable_speculative_decoding=..., **kwargs)
    Engine.create_conversation(...) -> Conversation
    Conversation.send_message(str) -> dict
    Conversation.send_message_async(str) -> iterator of chunks
    Engine.tokenize / detokenize / close

LiteRT-LM CLI also ships an OpenAI-compatible HTTP server.

### Qualcomm AI Hub Workbench (`qai-hub` 0.59.0)

    qai_hub.Device(name, os, attributes)
    qai_hub.Client().get_devices(...)
    InferenceJob.download_profile() -> dict with 'execution_summary'

`execution_summary` keys (all times in MICROSECONDS):
    estimated_inference_time, first_load_time, warm_load_time, compile_time
    estimated_inference_peak_memory, first_load_peak_memory, warm_load_peak_memory,
    compile_peak_memory
plus, on newer profiles, per-stage byte RANGES:
    compile|first_load|warm_load|inference_memory_increase_range -> (lower, upper)

ComputeUnit comes from the protobuf descriptor:
    COMPUTE_UNIT_UNSPECIFIED | CPU | GPU | NPU

Device kinds: general, family, similar, proxy. Qualcomm states proxy metrics
"will vary from what is published" and that proxy is ALWAYS profiled on the NPU.

`estimated_inference_time` is a repeated-inference microbenchmark => it is a
steady-state decode step, NOT time-to-first-token.

## The design I implemented

1. **Delegation rule.** Where an installed package defines a concept, import it
   rather than restate it. So `litert_backend` is a validated `str` taken from
   `Backend.get_name()`, and `compute_unit` is validated against the qai_hub
   protobuf enum. Only two enums are local, because no package names them:
   `EdgeRuntime` (which SDK: litert-lm | qai-hub | qnn | mlx | llamacpp | ...)
   and `DeviceKind`.

2. **Capability probing.** `probe_host()` attempts construction of each backend
   the SDK advertises and records `(backend, available, reason, detail)` with
   reason in {ok, platform-unsupported, not-installed, runtime-error}. A
   `CapabilityMatrix` pairs probes with the published platform table and reports
   disagreements. Backend names are lowercased so they are identical with and
   without the SDK installed.

3. **RuntimeStack** recorded on every measured edge record:
   runtime, litert_backend, litert_lm_version, qai_hub_version, qnn_runtime,
   device_kind, compute_unit, dtype, quant, spec_decode.
   `is_target_measurement` is False for proxy/similar devices.

4. **Metric adapters**, pure functions, hardware-free:
   - us_to_ms (exact /1000), None stays None
   - metrics_from_qai_hub: estimated_inference_time -> itl_p50_ms (NOT ttft),
     first_load_time -> cold_start_ms, compile_time -> compile_ms,
     estimated_inference_peak_memory -> artifact_mb (peak, not increase)
   - metrics_from_litert_published: the vendor table columns -> Metrics
   - metrics_from_litert_session: computes p50/p95 by nearest-rank over real
     per-token step samples rather than assuming a distribution

5. **Virtualization for testability.** Capability probing and metric mapping are
   pure and need no model, no device, no network. All 62 edge tests run offline
   in ~4 s. No LiteRT model file is required to test the environment model.

## What I am unsure about — please attack these specifically

a) Is `RuntimeStack` the right decomposition, or is it conflating things that
   should be separate records (e.g. should `quant` live in `config`, not in the
   measurement identity)?
b) Is treating Qualcomm's `estimated_inference_time` as `itl` (decode interval)
   correct, or is it closer to end-to-end single-token latency including prefill?
c) For LiteRT-LM, is there a measurable path to TTFT/ITL through the Python API,
   or must we always go through the OpenAI-compatible server to get token-level
   timing? What does `enable_benchmark=True` actually give us?
d) Is probing-by-construction the right capability model, or should we also
   record the *observed* failure surface (e.g. NPU available but a specific op
   unsupported)?
e) For mobile NPU specifically: what numerics/quantisation facts must the
   framework record so an NPU number is comparable to a GPU number, if they are
   ever comparable at all?
f) What am I missing that would make these edge measurements non-reproducible on
   a second machine or a second device of the same model?
"""

PROMPT = (
    "You are a senior edge-AI systems engineer reviewing a design for how a "
    "benchmarking framework should encapsulate mobile/edge device measurement "
    "methods. Be adversarial and specific. For each issue: state the defect, the "
    "concrete fix, and what observation would falsify your claim. "
    "Prioritise correctness of measurement semantics over API aesthetics.\n\n"
    + DESIGN
    + "\n\nAnswer the six questions (a)-(f) directly, then list additional "
    "defects I have not asked about. Be concise; no praise."
)


def main() -> int:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        print("error: GEMINI_API_KEY not set", file=sys.stderr)
        return 1

    model = sys.argv[1] if len(sys.argv) > 1 else "gemini-4-neon"
    body = {
        "contents": [{"role": "user", "parts": [{"text": PROMPT}]}],
        "generationConfig": {"maxOutputTokens": 32768, "temperature": 0.3, "topP": 0.95},
    }
    response = requests.post(
        ENDPOINT.format(model=model),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json=body,
        timeout=900,
    )
    if response.status_code != 200:
        print(f"{model} -> {response.status_code}: {response.text[:400]}", file=sys.stderr)
        return 1

    payload = response.json()
    candidates = payload.get("candidates") or []
    if not candidates:
        print(f"no candidates; payload keys: {sorted(payload)}", file=sys.stderr)
        return 1
    text = "".join(
        part.get("text", "")
        for part in (candidates[0].get("content") or {}).get("parts", [])
    )
    if not text.strip():
        print(f"empty text; finishReason={candidates[0].get('finishReason')}", file=sys.stderr)
        return 1

    usage = payload.get("usageMetadata", {})
    out = f"# Edge encapsulation review — {model}\n\n"
    out += f"Usage: `{json.dumps(usage, sort_keys=True)}`\n\n---\n\n{text}\n"
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
