# Inference services vs. ParetoPlanner's end-to-end Pareto evaluation

**Date:** 2026-12-07 · **Status:** research note (not a spec) · **Provenance:** every competitor figure here is
`vendor_claim` — they measured it, we did not. Our own figures are marked `measured` and link to the run that
produced them.

The question this note answers: *where does an end-to-end, stage-by-stage Pareto evaluation sit next to the
companies selling inference — and what should each be trusted for?*

## What each thing is, in one line

| Service | What it is | Where it runs |
|---|---|---|
| **Magni** (`magnihq.com`) — "MaaS" | A per-model × per-workload × per-chip **custom inference engine**, built by an agent swarm that profiles your traffic and compiles a bespoke engine | **Your own GPUs** |
| **Magni tritrun** | One such engine: a ternary-weight (trits packed, `dp4a` int8) decoder for PrismML's Ternary-Bonsai-2.5-27B | T4 → RTX 5090 |
| **ZML / LLMD** (`zml.ai`) | An inference **stack** (Zig + MLIR + OpenXLA) that lowers a model to CUDA / ROCm / TPU / Trainium / Metal, plus `llmd`, a serving binary with paged attention, continuous batching, TP sharding, prefix caching, speculative decoding | Your accelerators, same codebase |
| **Baseten** | A managed **platform**: per-token Model APIs, per-minute dedicated GPU replicas (T4 → B200), training, sandboxes | Their cloud |
| **ParetoPlanner (this repo)** | A **cost-and-latency frontier over configurations**: prices and measures whole pipelines (ETL → preprocess → prefill/decode → postprocess) across GPU, CPU, WAN and edge, from calibrated/measured inputs | Anywhere — it is the decision layer, not a runtime |

## Their published numbers (all `vendor_claim`; baselines are named because they name them)

| Claim | Figure | Baseline named by the claimant |
|---|---|---|
| Magni optimizer, Qwen3.8-27B on 1× RTX PRO 6000, coding-agent traffic | prefill 16.8k tok/s (3.1–3.2×), decode 336 tok/s (4.4×), TTFT p50 5.3 s → 1.38 s, 0.47 → 1.86 req/s | *tuned* vLLM (FP8 weights, MTP-3, FP8 KV), 8 concurrent, 98k context |
| Magni vs untuned vLLM/SGLang | 3.3–5.7× output | each model's public recipe |
| Magni long-context | TTFT 11.4 s vs 18.4 s on a cold 128K prompt (38 % less) | tuned vLLM; 14.7 s with exact BF16 attention |
| **tritrun** ternary 27B | 323.6 tok/s on RTX 5090 vs 241.4 (fork) = 1.34×; **L4 73.7 vs 63.7**; T4 60.1 vs 46.8; A10 112.7 vs 99.5; 5–7 % less memory | PrismML's llama.cpp fork at its best settings |
| tritrun prefill, 512 tokens | T4 412 vs 331; **L4 827 vs 741**; A10 994 vs 913; 5090 4043 vs 2899 | same fork |
| ZML LLMD | DFlash speculative decoding "up to 10× tok/s/user" on Gemma 4 / Qwen | their own engine, before DFlash |
| Baseten | gpt-oss-120B $0.10 in / $0.50 out per 1M; dedicated T4 $0.63/h → H100 $6.50/h → B200 $9.98/h | list price |

Two things are worth crediting, and they are the reason this note takes Magni seriously: every number **names
its baseline**, and they publish the **losses** too (Kimi K3 prefill fell to 0.84× because 85 % of input came
from cache; GLM-5.3-Flash lost 2.3 points of GPQA Diamond; FlashInfer was 3.9 % slower than Triton on short
prompts). That is the same discipline this repository's `G-honesty` gate enforces.

## The comparison that actually matters

| Axis | Magni | ZML / LLMD | Baseten | ParetoPlanner |
|---|---|---|---|---|
| Unit it optimises | one engine for one (model, workload, chip) | one model across many accelerators | one deployment on rented GPUs | **one configuration choice across tiers** |
| Touches kernels | yes — this is the product | yes (compiler + kernels) | no (vLLM/SGLang/BIS-LLM beneath) | **no** — it delegates and measures |
| Cross-tier cost normalisation | no | no | per-token / per-minute, single tier | **yes**: USD per 1M output tokens at every point |
| Edge / NPU in scope | robotics + voice on RTX/GB10 (still NVIDIA) | CUDA/ROCm/TPU/Trainium/Metal — no Qualcomm NPU | no | **yes**: QNN/DLC adapter, LFM2 SLM tier, measured |
| WAN and hand-off priced | no | no | no | **yes**: measured RTT/bulk, `handoff_break_even` |
| ETL / data plane as a stage | no | no | no | **yes**: dlt/Dagster/BigQuery adapters, measured rows/s |
| KV tiering arithmetic | implicit in the engine | paged attention + prefix cache | implicit | **explicit and validated** against vLLM's own allocator (14 822 vs 14 848 blocks, 58 sequences exactly) |
| Measurement discipline | self-measured, baseline named, quality-gated | benchmarks in repo | benchmarks claim on Model APIs | provenance on **every** field; a run whose mechanism is not engaged is refused |
| Reproducibility for an outsider | engine is not public | stack is open source | platform is opaque | scripts + recorded runs + tests in-repo |
| Quality gating | yes — a change ships only if evals pass | model-level | "matches published benchmarks" | quality is a **field in the record**, not a gate (see gaps) |

**The overlap is small and the complementarity is large.** They make one tier faster. We decide which tier,
which configuration, and at what cost — and we can consume their numbers as evidence.

## Worked example: the only directly comparable card

L4 is the one GPU where we have our own measurement and Magni published one:

- **tritrun on L4**: 73.7 tok/s decode, 827 tok/s prefill (512-token prompt) for a *ternary 27B*.
- **Our L4 (vLLM, Qwen2.5-7B-AWQ, cluster)**: 52.75 tok/s decode, 2 519 tok/s prefill — measured here, plus
  `num_gpu_blocks=14848`, concurrency 58, prefix-cache hit rate 67 %.
- **Our L4 (LFM2-350M/1.2B, fp16, batch 1)**: 45.5 / 44.3 tok/s decode, ~11 000 tok/s prefill.

These are **not** a shoot-out: three different models, two precisions, one of them ternary. What they *do*
show is that a purpose-built engine moves decode on a small card by a factor that our model of the same card
does not predict — which is precisely why the frontier takes *measured* engine rates as input rather than
deriving them from a roofline. Our roofline says a 27B ternary model should decode near the LPDDR/HBM
bandwidth limit; only a measurement tells you how close an implementation gets.

## What we do not do (and should not claim)

1. **We do not write kernels.** Magni and ZML rewrite attention, fuse ops, pack trits, and rebuild CUDA graphs
   per step width. We call their results "measured" when we can reproduce them, and otherwise quote them as
   `vendor_claim`.
2. **We do not serve traffic.** No batching scheduler, no prefix-cache router, no autoscaler. The planner
   emits a Terraform/Helm/KEDA surface; the runtime is vLLM/SGLang/LLMD/Magni.
3. **We do not enforce quality.** Our records carry a `quality` field and the frontier can filter on it, but
   no eval suite gates a run the way Magni's does. That is a real gap, and the honest name for it is "quality
   is a labelling obligation here, not a check".
4. **Our edge numbers are not phone numbers yet.** The QNN export path is blocked (see
   `docs/results/s2.4-two-profile-validation.md` §6). We now measure LFM2 on CPU and L4 ourselves; the NPU
   tier is priced from measured device attributes and explicitly unavailable decode rates.

## Where each wins, as a recommendation

- **Choose Magni** when the model, GPU and traffic are fixed and the question is "how much more throughput can
  this exact stack give me" — their 2.6× against tuned vLLM, quality-gated, is the right shape of answer.
- **Choose ZML** when you need the same model on several accelerator families (CUDA + ROCm + TPU + Metal) with
  one hermetic binary and flat latencies.
- **Choose Baseten** when you want someone else to run it: per-token for off-the-shelf models, per-minute for
  your own, no cluster.
- **Use ParetoPlanner** *before* any of the above, and again between them: it answers "which tier, which
  model, which precision, which data plane, edge or cloud — and what does that cost per million tokens", with
  the arithmetic validated against a real engine and the numbers labelled. Its natural input is a measured
  rate from one of the three; its output is the configuration you then hand to them.

## Feeding their numbers in (the intended composition)

```
Magni / ZML / Baseten measured rate  ──►  EvidenceRecord(provenance="vendor_claim" | "measured")
                                              │
                        ParetoPlanner frontier ◄┘   (cost per 1M tokens × latency × quality)
                                              │
                                   chosen configuration ──► deploy/qovery | k8s_wrapper | opentofu
```

The rule that keeps this honest: a figure we did not produce is `vendor_claim`, and a frontier point built on
one says so in the dossier. A frontier that mixes measured and claimed points without labelling them is the
failure mode this repository exists to prevent.

## Open questions worth a ticket

1. A **rate-ingest adapter** that turns a third-party published table (Magni's, Baseten's) into
   `EvidenceRecord`s with `vendor_claim` provenance and a source URL, so the comparison above is reproducible
   rather than prose.
2. A **quality-gate hook**: an eval suite that must pass before a `measured` record can enter a frontier — the
   one discipline Magni has that we do not.
3. **Phone decode**: close the QNN export path (three named gates are in `edge/qnn_dlc.py`
   `prepare_onnx_for_qnn`) or get Device Run allowlisted, so the NPU tier stops being `unavailable`.
