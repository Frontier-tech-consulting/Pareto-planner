# Spec 14 — End-to-end inference benchmark for a heterogeneous AI factory

**Layer:** L1–L4 (cross-tier) · **Wave:** W1
**Status:** IN PROGRESS
**Home:** `tools/` (probe extensions) · `paretoplanner.standards.stage_intent` (record key) ·
`paretoplanner.runtime.kv_cache` (capacity and hand-off proofs) · `tests/_helpers/live.py` (budget gates)
**Tickets:** TBD (one per rollout phase)
**Decision log:** [`DECISIONS.md`](DECISIONS.md)
**Gating review:** `gemini-4-neon`, 2026-12-07 (flex tier) — plan drafted by the model from the MLPerf
Inference v6.1, Modular MAX, llm-d and Qualcomm AI Hub/geniex-bench methodologies

> **Why this spec exists.** Spec 13 prices a configuration; this spec *measures* one. It defines how the
> repository turns neocloud GPUs, host CPUs, WAN links and Android phones into one comparable benchmark
> matrix — and the gates a run must satisfy before any of its numbers may enter a dossier.

---

## 1. Purpose and the one question it answers

This specification defines an end-to-end inference benchmark plan to decide which deployment configuration across neocloud GPUs, CPUs, WAN links, and edge Android phones meets a latency, throughput, and cost target for a given workload. It must never be used to publish cross-tier marketing leaderboards, compare Datacenter and Edge bars directly, or score runs whose target optimisation mechanisms were not provably engaged.

## 2. What we borrow from each vendor, and what we deliberately do differently

| Reference | What we adopt | Why we diverge |
| :--- | :--- | :--- |
| **MLPerf Inference v6.1** | Separate Datacenter (10 benchmarks, `vendor_claim`) and Edge (6 benchmarks, `vendor_claim`) categories whose bars are never compared; Closed vs Open division discipline; scenario taxonomy (Offline, Server, Interactive, SingleStream, MultiStream); End-to-End RAG and Agentic Edge Inference (20 trajectories, `vendor_claim`) framing. | We do not require Closed-division reference retraining equivalence or submit official audit logs. MLPerf v6.1 reports single-tier peak figures (e.g. GPT-OSS-120B on 4× Blackwell Ultra at 58,195 tok/s Server / 65,511 tok/s Offline, `vendor_claim`; Qwen3-VL-235B on HGX B200 at 69.41 q/s Server / 101.56 q/s Offline, `vendor_claim`), whereas ParetoPlanner evaluates cross-tier cost-normalised topologies spanning WAN and edge. |
| **Modular MAX** | Explicit separation of asynchronous all-at-once bursts (500 prompts, `vendor_claim`) for throughput from rate-controlled runs for latency, recognising that latency under burst load becomes an obfuscated throughput metric; reporting QPS alongside GPU utilisation % to expose scheduler concurrency caps (e.g. 248 vs 512 concurrent requests, `vendor_claim`). | We do not restrict evaluation to single-node GPU serving or ShareGPTv3/Sonnet datasets alone. Every run must also bind to stage-intent accounting and cloud cost from `vendor/skypilot-catalog`. |
| **llm-d** | `inference-perf` JSON export structure and per-stage metric set (TTFT, TPOT, end-to-end latency, throughput, queue depth, KV utilisation, prefix-cache hit rate); Workload A/B split; P2P KV crossover calibration across 2K–48K prefixes (`vendor_claim`) on warmed pod pairs; explicit `load.request_timeout`; the rule that an unengaged mechanism measures nothing. | We extend llm-d's Kubernetes GPU-cluster focus to heterogeneous CPU data planes, WAN gateways, and edge handoffs, and tie KV crossover decisions to `paretoplanner.runtime.kv_cache` (`tier_break_even`, `handoff_break_even`). |
| **Qualcomm AI Hub + geniex-bench** | Workbench lifecycle split (First App Load, Subsequent App Load, ~100 steady-state inference iterations via `--max_profiler_iterations`, `vendor_claim`); memory reported as min/max ranges in bytes rather than single scalars; per-layer compute-unit and HTP delegation verification; `geniex-bench` Snapdragon defaults (512 prompt, 128 output, seed 42, 1 warmup + 5 measured repetitions, `vendor_claim`) and strict parity rules (no Q4_0 vs Q8_0 comparison). | We ingest Workbench and `geniex-bench` outputs into the same five-stage schema and provenance partition used for GPU and WAN probes so edge latency and memory feed directly into cascade routing decisions. |
| **ParetoPlanner** | Five-stage `paretoplanner.stage-intent` v1 schema (`prefill`, `decode`, `preprocess`, `postprocess`, `etl`); `EfficiencyBasis` precedence (`calibrated` > `plugin` > `backend`); `KVBlockSpec` capacity checks; `MachineSpec` pricing from `vendor/skypilot-catalog`; `LIVE_GATES` budget enforcement; golden digest pinning under `--strict-markers`. | Existing probes measure individual hardware tiers in isolation; this specification binds them into a single engagement-gated, cross-tier benchmark matrix with uniform statistical and artifact discipline. |

## 3. The benchmark matrix

| Scenario ID | Workload | Hardware tier | Stage coverage (`stage-intent` v1) | Metric set | Repository probe |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `S1-single-gpu` | `W1-prefix-shared`, `W2-decode-heavy` | Single neocloud GPU (L4 / A100 / H100 / B200) | `prefill`, `decode` | TTFT, ITL/TPOT, E2E latency, prefill tok/s, output tok/s, goodput, queue depth, KV occupancy, prefix-cache hit rate, peak memory, J/tok, USD/1M tok | `tools/probe_vllm_endpoint.py`, `tools/probe_flash_attn_stage.py`, `tools/probe_nvidia_modal.py` |
| `S2-multi-gpu-disagg` | `W1-prefix-shared` | Multi-GPU / multi-pod prefill-decode disaggregation | `prefill`, `decode` | TTFT (cold vs warmed pull), ITL/TPOT, E2E latency, goodput, KV occupancy, prefix-cache hit rate, KV transfer crossover (`minCachedTokenDelta`), USD/1M tok | `tools/probe_vllm_endpoint.py` (extended for multi-pod P2P KV), `tools/probe_nvidia_modal.py` |
| `S3-cpu-dataplane` | `W4-hybrid-rag-etl` | Host CPU-only data plane | `etl`, `preprocess`, `postprocess` | Stage latency (p50/p95), throughput (items/s, tok/s), peak RSS memory, USD/1M tok | `tools/probe_etl_pipeline.py` (declared `DataNode.pipelines`, measured `EtlRun`), `tools/probe_host.py` |
| `S4-wan-handoff` | `W4-hybrid-rag-etl` | Edge-to-neocloud WAN link | `etl`, `preprocess`, `postprocess` | WAN RTT (ms), bulk throughput (GB/s), handoff latency overhead, effective E2E latency delta | `tools/probe_wan_gateway.py` |
| `S5-phone-npu` | `W3-edge-single-stream` | Android phone Snapdragon NPU / hybrid / CPU | `prefill`, `decode`, `preprocess` | TTFT, prefill tok/s, decode tok/s, `first_load_time`, `warm_load_time`, `estimated_inference_time`, memory peak/increase ranges (bytes), per-layer NPU share | `tools/probe_host.py` (extended to wrap `geniex-bench` and parse Workbench profiles) |
| `S6-edge-cloud-cascade` | `W4-hybrid-rag-etl` | Mixed Android edge + WAN + neocloud GPU | `etl`, `preprocess`, `prefill`, `decode`, `postprocess` | End-to-end trajectory latency, stage-attributed latency breakdown, goodput under SLO, escalation rate, modelled vs measured delta, USD/1M tok | `tools/run_hybrid_e2e.py` (orchestrating S1–S5 probes) |

## 4. Workloads and datasets

All workloads hold model weights, quantisation format, context window, temperature, and seed fixed within any comparison.

| Workload ID | Prompt length | Output length | Concurrency | Prefix sharing | Arrival pattern | Justification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`W1-prefix-shared`** (Prefill & KV-cache stress) | Calibration sweep: 2,048 / 8,192 / 16,384 / 32,768 / 49,152 tokens (`modelled` from llm-d 2K–48K sweep, `vendor_claim`). Steady run: 6,000-token shared context (`vendor_claim`) + 1,200-token query (`vendor_claim`). | Calibration: 64 tokens (`vendor_claim`). Steady run: 128 tokens (`modelled`). | 1 to 64 active sequences (`modelled`, capped by `max_concurrent_sequences`). | Calibration: 128 prefixes × 49,152 tokens (~6M-token working set, ~5× single-pod GPU cache, `vendor_claim`). Steady run: 83.3% shared prefix (`modelled`: 6,000 / 7,200). | Constant-rate stages ramped from 2 QPS to saturation (`modelled`, adapted from llm-d 3–60 QPS ramp, `vendor_claim`) with explicit `load.request_timeout`. | Proves prefix-cache and P2P KV transfer engagement; establishes `minCachedTokenDelta` and `handoff_break_even`. |
| **`W2-decode-heavy`** (ITL stress) | 1,000 tokens mean (`vendor_claim`) including 250-token shared system prompt (`vendor_claim`). | 4,096 tokens mean, 8,192 tokens cap (`modelled`, scaled down from llm-d 8,000 mean / 32,768 max, `vendor_claim`, to stay within live run budgets). | 16 to 128 active sequences (`modelled`, capped by `max_concurrent_sequences`). | 25.0% shared prefix (`modelled`: 250 / 1,000). | Two modes: (a) constant-rate steady stages for ITL SLO (`modelled`); (b) 500-prompt asynchronous burst (`vendor_claim`, Modular MAX Sonnet decode-heavy) for peak throughput and scheduler-cap diagnosis only. | Isolates memory-bandwidth-bound decode (ITL/TPOT) and exposes server concurrency ceilings. |
| **`W3-edge-single-stream`** (On-device NPU/CPU) | 512 tokens (`vendor_claim`). | 128 tokens (`vendor_claim`). | 1 (`vendor_claim`, SingleStream). | 0% (`modelled`, cold prompt per rep). | Synchronous back-to-back: 1 warmup + 5 measured reps with seed 42 (`vendor_claim`, `geniex-bench`); ~100 inference iterations (`vendor_claim`, Workbench). | Matches `geniex-bench` and MLPerf v6.1 Edge SingleStream; prevents invalid cross-quantisation comparisons (e.g. Q4_0 vs Q8_0). |
| **`W4-hybrid-rag-etl`** (End-to-end cascade) | Local edge draft: 512 tokens (`modelled`). Cloud escalation: 4,096 tokens including retrieved chunks (`modelled`). | Local draft: 64 tokens (`modelled`). Cloud escalation: 512 tokens (`modelled`). | 1 per edge client, up to 16 concurrent gateway streams (`modelled`). | 50.0% across multi-turn trajectory steps (`modelled`). | Closed-loop replay of 20 recorded trajectories (`vendor_claim`, MLPerf v6.1 Agentic Edge Inference count). | Exercises all five `paretoplanner.stage-intent` v1 stages across CPU, WAN, edge NPU, and cloud GPU. |

## 5. Metric definitions

| Metric | Unit | Computation | Stage (`stage-intent` v1) | Admissible source |
| :--- | :--- | :--- | :--- | :--- |
| **TTFT** | `ms` (GPU) / `µs` (Workbench) | `t_first_token - t_request_sent` | `prefill` | `measured`: `tools/probe_vllm_endpoint.py`, `tools/probe_host.py` (`geniex-bench`) |
| **ITL / TPOT** | `ms/tok` | `(t_last_token - t_first_token) / max(output_tokens - 1, 1)` | `decode` | `measured`: `tools/probe_vllm_endpoint.py`, `tools/probe_flash_attn_stage.py`, `tools/probe_host.py` |
| **End-to-end latency** | `ms` | `t_final_postprocess - t_client_submit` (includes WAN RTT when cascaded) | All five stages | `measured`: `tools/run_hybrid_e2e.py`, `tools/probe_vllm_endpoint.py`, `tools/probe_wan_gateway.py` |
| **Output tok/s** | `tok/s` | `total_generated_tokens / wall_time_s` (steady-state window) | `decode` | `measured`: `tools/probe_vllm_endpoint.py`, `tools/probe_host.py` (`geniex-bench`) |
| **Prefill tok/s** | `tok/s` | `total_prompt_tokens_computed / prefill_time_s` | `prefill` | `measured`: `tools/probe_vllm_endpoint.py`, `tools/probe_flash_attn_stage.py`, `tools/probe_host.py` |
| **Goodput under SLO** | `req/s` (or `tok/s`) | Count of completed requests meeting both TTFT and ITL SLO bounds divided by steady-state window duration | `prefill`, `decode` | `measured`: `tools/probe_vllm_endpoint.py`, `tools/run_hybrid_e2e.py` |
| **Queue depth** | `requests` | Mean and p95 waiting-request gauge scraped from `/metrics` | `prefill` | `measured`: `tools/probe_vllm_endpoint.py` |
| **KV-cache occupancy** | `%` (and `blocks`) | `active_kv_blocks / blocks_per_gpu × 100` (checked against `paretoplanner.runtime.kv_cache`) | `prefill`, `decode` | `measured`: `tools/probe_vllm_endpoint.py` (`/metrics`), `tools/probe_flash_attn_stage.py` |
| **Prefix-cache hit rate** | `%` | `cached_prompt_tokens / total_prompt_tokens × 100` | `prefill` | `measured`: `tools/probe_vllm_endpoint.py` (`/metrics`) |
| **Peak device memory** | `bytes` (range on Workbench) / `GiB` | GPU: max allocated + reserved VRAM; Edge Workbench: `first_load_memory_increase_range`, `warm_load_memory_peak_range`, `inference_memory_peak_range` | `prefill`, `decode`, `preprocess` | `measured`: `tools/probe_nvidia_modal.py`, `tools/probe_flash_attn_stage.py`, `tools/probe_host.py` (Workbench parser) |
| **J/token** | `J/tok` | `mean_power_watts / output_tok_per_s` (omitted and marked `unavailable` where power telemetry is absent) | `prefill`, `decode` | `measured`: `tools/probe_nvidia_modal.py` (NVML power) or `tools/probe_host.py` (host power telemetry) |
| **Cost per 1M output tokens** | `USD / 1M tok` | `(machine_hourly_usd / 3600) / (goodput_output_tok_per_s / 1e6)` | All active stages | `modelled`: `MachineSpec` hourly rate from `vendor/skypilot-catalog` divided by `measured` goodput output tok/s |

## 6. Statistical discipline

- **Warmup and steady state per tier**:
  - **Neocloud GPU / disaggregated pods (`S1`, `S2`)**: Warm up CUDA graphs, KV block tables, and peer-to-peer KV transport sessions before recording. On disaggregated pairs, discard the initial peer-to-peer session-establishment pull (~6 s one-time cost, `vendor_claim`). Record metrics only during constant-rate steady-state stages where queue depth is stable or explicitly tagged as saturated.
  - **Qualcomm AI Hub Workbench (`S5`)**: Measure First App Load and Subsequent App Load once each (caches cannot be cleared between loads, `vendor_claim`). Run ~100 inference iterations (`--max_profiler_iterations`, `vendor_claim`) for steady-state `estimated_inference_time`.
  - **Snapdragon `geniex-bench` (`S5`)**: Execute 1 warmup + 5 measured repetitions with seed 42 (`vendor_claim`). Hold prompt length, context size, generated tokens, temperature, seed, repetitions, and quantisation format identical across backends (`cpu`, `npu`, `hybrid`, `gpu`).
  - **CPU data plane and WAN gateway (`S3`, `S4`)**: Execute 10 warmup iterations (`modelled`) followed by at least 100 measured samples (`modelled`) so transient TCP slow-start and cold allocator pages are excluded.
- **Central tendency and tail reporting**:
  - Low-sample edge runs (`geniex-bench`, 5 measured reps, `vendor_claim`): report **median ± stdev** only.
  - High-sample server, CPU, WAN, and Workbench runs: report **median (p50), p95, and p99** for latency; mean and max for throughput and queue depth; explicit `[min, max]` byte ranges for Workbench memory (`vendor_claim`).
- **p95 admissibility rule**: A p95 figure is admissible only when `N >= 100` (`modelled`) independent measured samples exist in the steady-state window. Any p95 computed on fewer than 100 samples (`modelled`, including 5-rep `geniex-bench` runs) is rejected by the normaliser and omitted from dossiers.
- **Engagement validity rule**: Following the llm-d P2P KV guide, a run whose target mechanism is not provably engaged measures nothing. Unengaged runs are marked `invalid_unengaged` and excluded from all summaries and comparisons.

## 7. The engagement proofs (gates before measurement)

No measurement window may be accepted into a dossier until its scenario engagement proof passes.

| Scenario | Mechanism under test | Required proof before measurement | Verification source |
| :--- | :--- | :--- | :--- |
| `S1-single-gpu` (kernel) | Paged KV & FlashAttention-3 decode | Block table non-empty and cache `seqlens` advance monotonically across decode steps; block count matches `KVBlockSpec` / `blocks_per_gpu`. | `tools/probe_flash_attn_stage.py`, `paretoplanner.runtime.kv_cache` |
| `S1-single-gpu` (serving) | Prefix caching on `W1-prefix-shared` | `prefix_cache_hit_rate > 0%` (`measured`) during the steady-state window. | `tools/probe_vllm_endpoint.py` (`/metrics`) |
| `S2-multi-gpu-disagg` | Disaggregated P2P KV transfer | On a warmed pod pair, cold-pod prefill latency with KV pull is lower than recompute above `minCachedTokenDelta` (aligned with `handoff_break_even`), and KV transfer byte counter is `> 0` (`measured`). | `tools/probe_vllm_endpoint.py` (extended), `paretoplanner.runtime.kv_cache` |
| `S3-cpu-dataplane` | CPU ETL/preprocess execution | Non-zero processed item/token count on target host CPU with pinned thread count recorded. | `tools/probe_host.py` |
| `S4-wan-handoff` | Real WAN traversal | Non-zero payload bytes cross the gateway endpoint; measured RTT exceeds loopback threshold (`> 1.0 ms`, `modelled`) and bulk GB/s is recorded. | `tools/probe_wan_gateway.py` |
| `S5-phone-npu` | NPU delegation & quantisation parity | Workbench per-layer profile and HTP analysis confirm target transformer layers execute on NPU (no silent NPU→CPU fallback); quantisation format matches across compared backends (no Q4_0 vs Q8_0). | `tools/probe_host.py` (Workbench profile parser + `geniex-bench` metadata) |
| `S6-edge-cloud-cascade` | End-to-end lowered plan | `LoweredPlan.technique_verified == True` and all constituent stage proofs (`S1`–`S5`) pass before the cascade run executes. | `tools/run_hybrid_e2e.py` |

## 8. Cost and budget control

Live execution reuses the `LIVE_GATES` registry in `tests/_helpers/live.py` (ten gates, each declaring `touches`, `requires`, and `cost_per_run_usd`, closed by default unless its `PARETO_*` environment variable is set to `1`).

| Scenario ID | `LIVE_GATES` env toggle pattern | `cost_per_run_usd` (`modelled` from `vendor/skypilot-catalog`) | Notes |
| :--- | :--- | :--- | :--- |
| `S1-single-gpu` | `PARETO_LIVE_MODAL_GPU=1` / `PARETO_LIVE_VLLM=1` | `$1.50` (`modelled`) | Single H100/B200 neocloud run (~15 min window). |
| `S2-multi-gpu-disagg` | `PARETO_LIVE_DISAGG=1` | `$4.50` (`modelled`) | Warmed multi-GPU pair for P2P KV crossover + steady run. |
| `S3-cpu-dataplane` | `PARETO_LIVE_HOST=1` | `$0.00` (`modelled`) | Local host CPU; zero cloud spend. |
| `S4-wan-handoff` | `PARETO_LIVE_WAN=1` | `$0.10` (`modelled`) | Gateway egress + short probe window. |
| `S5-phone-npu` | `PARETO_LIVE_EDGE_ANDROID=1` | `$0.00` (`modelled`) | Owned Snapdragon device / Workbench job quota. |
| `S6-edge-cloud-cascade` | `PARETO_LIVE_HYBRID_E2E=1` | `$3.00` (`modelled`) | 20-trajectory cascade across edge, WAN, and cloud GPU. |

- **Daily ceiling rule**: Before launching any live test session, the harness sums `cost_per_run_usd` across all enabled `LIVE_GATES` plus recorded same-day spend. If the total exceeds `$25.00` (`modelled` daily hard cap), execution aborts before provisioning cloud resources.
- **Engagement-before-spend rule**: Every live scenario runs a lightweight preflight check (endpoint reachability, `LoweredPlan.technique_verified`, quantisation parity, and cache/NPU configuration). If the engagement proof cannot pass, the scenario is skipped with status `skipped_unengaged` and `$0.00` (`modelled`) cloud charge is incurred.

## 9. Data model and artifacts

- **Record shape**: Each run emits a canonical JSON document keyed by the five `paretoplanner.stage-intent` v1 stages (`prefill`, `decode`, `preprocess`, `postprocess`, `etl`), plus top-level `scenario_id`, `workload_id`, `hardware_tier`, `engagement_proofs`, and `budget_usd`.
- **Provenance partition**: Every numeric field is stored as a tagged record carrying:
  - `provenance`: one of `measured`, `modelled`, or `vendor_claim`.
  - `efficiency_basis`: `calibrated`, `plugin`, or `backend` from `paretoplanner.simulate.efficiencies.stage_efficiencies`.
  - `probe`: exact script path and git commit SHA that produced it.
- **Digest discipline**: Canonical JSON (sorted keys, UTF-8, fixed float precision) is hashed with SHA-256 into `manifest.sha256`. Deterministic simulation outputs are pinned byte-for-byte under the `golden` marker in `tests/` and verified with `pytest -m golden --strict-markers`.
- **Artifact layout**:
  - `artifacts/runs/<utc_date>/<scenario_id>/<run_id>/raw/` — unmodified probe outputs (vLLM `/metrics`, `geniex-bench` stdout/JSON, Workbench profile JSON, WAN probe JSON).
  - `artifacts/runs/<utc_date>/<scenario_id>/<run_id>/stage_record.json` — normalised five-stage record with provenance tags.
  - `artifacts/runs/<utc_date>/<scenario_id>/<run_id>/engagement.json` — boolean verdict and raw evidence for every required proof.
  - `artifacts/runs/<utc_date>/<scenario_id>/<run_id>/manifest.sha256` — content digests of all files in the run directory.
- **Dossier consumption**: `tools/run_hybrid_e2e.py` and downstream dossier builders read only `stage_record.json` and `engagement.json`. Dossiers display `EfficiencyBasis` alongside every modelled vs measured comparison and refuse to render any scenario where `engagement.json` contains a `false` verdict.

## 10. Acceptance gates

| Gate | Threshold |
| :--- | :--- |
| `G-e2e-1` | `pytest -m "unit or contract or integration or golden" --strict-markers` exits `0` (`measured`) with `0` golden digest mismatches (`measured`). |
| `G-e2e-2` | `engagement.json` reports `all_passed == true` (`measured`) for every scenario included in a dossier; `LoweredPlan.technique_verified == True` (`measured`) on `S6-edge-cloud-cascade`. |
| `G-e2e-3` | On `W1-prefix-shared`, `prefix_cache_hit_rate > 0%` (`measured`) for `S1-single-gpu`, and KV transfer byte counter `> 0` (`measured`) above `minCachedTokenDelta` for `S2-multi-gpu-disagg`. |
| `G-e2e-4` | On `S5-phone-npu`, Workbench per-layer HTP profile confirms `>= 90%` (`modelled` threshold) of transformer layers execute on NPU (`measured`), and quantisation tags match across compared backends (`measured`). |
| `G-e2e-5` | Every reported p95 metric has sample count `N >= 100` (`measured`); any run with `N < 100` (`measured`) reports median ± stdev only and omits p95. |
| `G-e2e-6` | Every numeric field in `stage_record.json` carries a valid provenance label (`measured`, `modelled`, or `vendor_claim`) and `EfficiencyBasis` (`calibrated`, `plugin`, or `backend`) with `0` schema validation errors (`measured`). |
| `G-e2e-7` | Sum of `cost_per_run_usd` across enabled `LIVE_GATES` plus same-day spend is `<= $25.00` (`modelled`), and `0` (`measured`) live cloud charges occur for scenarios failing preflight engagement checks. |

## 11. Non-goals

- Producing official MLPerf Inference v6.1 Closed-division audit submissions or retraining reference models.
- Ranking Datacenter GPUs against Edge phones on a single unified leaderboard bar.
- Benchmarking training, fine-tuning, or RLHF throughput.
- Comparing mismatched quantisation formats (such as Q4_0 against Q8_0) as if they were equivalent workloads.
- Reporting latency metrics from 500-prompt (`vendor_claim`) asynchronous burst runs as user-facing SLO latency.
- Recording or publishing benchmark numbers from runs whose target optimisation mechanism was not provably engaged.

## 12. Rollout

| Phase | Scope (independently mergeable) | Existing repository tool(s) extended |
| :--- | :--- | :--- |
| **Phase 1: Schema, provenance & golden digests** | Define `stage_record.json` and `engagement.json` schemas keyed by `paretoplanner.stage-intent` v1, enforce provenance labels (`measured` / `modelled` / `vendor_claim`), and add contract + golden digest tests under `--strict-markers`. | `paretoplanner.standards.stage_intent`, `tests/` (`contract` and `golden` tiers) |
| **Phase 2: Single-GPU & paged-KV engagement** | Add `W1-prefix-shared` and `W2-decode-heavy` load profiles, scrape `/metrics` for prefix-cache hit rate and queue depth, enforce `N >= 100` p95 gating, and bind block-table proofs to `KVBlockSpec`. | `tools/probe_vllm_endpoint.py`, `tools/probe_flash_attn_stage.py`, `tools/probe_nvidia_modal.py` |
| **Phase 3: Multi-GPU disaggregation & WAN** | Add warmed pod-pair P2P KV crossover sweep (2K–48K prefixes, `vendor_claim` points) to measure `minCachedTokenDelta` against `handoff_break_even`, and emit stage-intent records for WAN RTT and bulk GB/s. | `tools/probe_vllm_endpoint.py`, `tools/probe_wan_gateway.py` |
| **Phase 4: CPU data plane & Android edge** | Add `W4-hybrid-rag-etl` CPU stage timing, wrap `geniex-bench` (512/128, seed 42, 1+5 reps, `vendor_claim`) with quantisation parity checks, and parse Qualcomm AI Hub Workbench JSON (memory ranges + per-layer NPU/HTP delegation). | `tools/probe_host.py` |
| **Phase 5: Hybrid cascade & budget enforcement** | Wire `S6-edge-cloud-cascade` across all five stages, enforce `LoweredPlan.technique_verified == True`, integrate daily `$25.00` (`modelled`) ceiling and preflight-skip logic into `LIVE_GATES`, and publish modelled vs measured dossiers with `EfficiencyBasis`. | `tools/run_hybrid_e2e.py`, `tests/_helpers/live.py` |