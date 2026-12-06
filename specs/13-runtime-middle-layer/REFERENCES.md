# REFERENCES — papers behind Spec 13 (slice S2)

The design choices in [`SPEC.md`](SPEC.md) are not invented. Each parameter, benchmark, and algorithm
below is anchored to a paper, so an interviewer or reviewer can be pointed at the source. This file
maps **ticket → paper → parameter it justifies → benchmark to simulate → algorithm to implement**.

**Provenance rule (repository invariant).** Every figure quoted from a paper is a **`vendor_claim`**
— a published number with a citation — and therefore **never enters a `measured` frontier**. It is used
only to (a) choose a parameter default, (b) choose a benchmark shape, and (c) sanity-band a measured
result. A number becomes `measured` only when our own harness produces it. This is the same rule
`tools/check_provenance_honesty.py` enforces.

Papers were found with the `alphaxiv` skill (search + AI overviews) on 2026-12-05. arXiv ids are given
so every claim is checkable.

---

## S2.1 — Paged KV block sizing and VRAM→RAM→NVMe break-even (ticket #3)

| Paper | What it justifies in Spec 13 | Parameter it fixes | Benchmark to simulate | Algorithm to implement |
|---|---|---|---|---|
| **PagedAttention / vLLM** — Kwon et al., SOSP 2023, [2309.06180](https://arxiv.org/abs/2309.06180) | The whole block model: fixed-size blocks, a block table, near-zero fragmentation. The paper's ablation is the direct source of our default. | `block_size` **8–16 tokens is the measured optimum** (we take 16); `blocks_per_gpu`; `max_concurrent_sequences`; **swap beats recompute** for large models → the `tier_break_even` direction | ShareGPT / Alpaca workloads, OPT & LLaMA, throughput vs sequence length, memory-waste % | Paged block allocation + block table; the `swap` (spill) vs `recompute` break-even |
| **StreamingLLM / attention sinks** — Xiao et al., ICLR 2024, [2309.17453](https://arxiv.org/abs/2309.17453) | Eviction is not free: dropping the *first* tokens collapses quality. Our eviction policy must pin sinks. | `attention_sink_tokens` (pin a small fixed prefix); rolling window size | Perplexity stable to **4M tokens**; per-token decode latency (reported **22.2×** vs sliding-window recompute on Llama-2-7B) | Sink-pinned + rolling-window eviction; relative position re-indexing |
| **TTKV** — temporal-tiered KV, [2604.19769](https://arxiv.org/abs/2604.19769) | The two-tier (HBM fast/full-precision, DRAM slow/compressed) split, and the key insight that **K and V have different precision sensitivity**. | per-tier `kv_bits` — **K=8, V=4** differential; `transfer_ms`; `prefill_saved_ms`; host-to-GPU traffic | 128K-context tasks: host↔GPU traffic (**2.8–5.94×** less), p95 per-token decode (**35 % → 76 %** lower), throughput (**up to 2×**) | Temporal tiering with differential K/V quantisation; pipelined prefetch overlapped with attention |
| **PulseInfer** — I/O-centric sparse offload, [2609.34555](https://arxiv.org/abs/2609.34555) | The offload cost is **I/O-shaped**, not capacity-shaped: recall volume varies per layer/step/request, and per-head selection fragments PCIe transfers. | `transfer_gbps` must be modelled as an *effective* rate (fragmentation-aware), not peak; `prefetch_schedule`; `recall_volume_blocks` | Qwen-3 14B, 16K→64K mean input; LongBench; decode throughput (**1.5–4.7×** SGLang) | Interruptible layer-wise scheduling (IRQ); IOAA admission; SoloHead shared-block selection; gather-transfer-scatter |
| **CXL processing-near-memory** — [2511.00321](https://arxiv.org/abs/2511.00321) | A **fourth tier** beyond NVMe: CXL memory with a near-memory accelerator, so the tier itself computes. | `tier_capacity_gb` for CXL; a tier may carry `compute_capable: bool` | 1M-token, up to 405B: **21.9×** throughput, **60×** lower energy/token | Steady Token Selection (partial GPU attention + PNM attention); data-parallel per-device batching |
| **E8 lattice key quantisation** — [2610.15384](https://arxiv.org/abs/2610.15384) | How low `kv_bits` can go without quality loss — sets the floor of the quantisation knob. | `kv_bits` floor — **k2v2 (2-bit K, 2-bit V)** with E8-lattice VQ for keys | Near-baseline quality at 2-bit keys | E8-lattice vector quantisation for keys; scalar for values |
| **EpiKV / Random Attention / ValueDiff** — [2606.26472](https://arxiv.org/abs/2606.26472), [2609.03430](https://arxiv.org/abs/2609.03430), [2609.23314](https://arxiv.org/abs/2609.23314) | **Negative result that shapes the design:** eviction *scoring* is low-signal — random eviction matches the strongest baseline. So the model should not over-invest in an eviction-scoring parameter; the **memory budget** is what matters. | de-emphasise `eviction_score`; keep `kv_budget_blocks` as the real knob | Reasoning tasks (long CoT); task accuracy under tight budgets | Uniform-random eviction per head (as the validated baseline); no attention-matrix dependency (kernel-compatible) |
| **PBKV** — prediction-based KV for agent workflows, [2605.06472](https://arxiv.org/abs/2605.06472) | Ties S2.1 to **agentic workflows**: reuse is *structural* (agent-call graph), not temporal (LRU). | `agent_transition_predictor`; `prefetch_horizon_k`; `hit_rate` as a first-class output | HoVer, SWE-bench, FinanceBench: latency (**1.85×**), per-agent TTFT (**2.03×**), KV hit rate (**2.55×**) | GraphSAGE multi-signal predictor; hierarchical eviction (deterministic retired + prediction-scored); conservative prefetch |

**Net effect on S2.1:** `block_size=16` (PagedAttention), `kv_bits` 16→8→4→2 with K/V differential (TTKV, E8), sink-pinned eviction (StreamingLLM), effective-not-peak `transfer_gbps` (PulseInfer), and `hit_rate` + `agent_transition` outputs for agentic traffic (PBKV).

---

## S2.2 — HybridEnvironment: edge SLM + cloud reasoning + WAN (ticket #4)

| Paper | What it justifies in Spec 13 | Parameter it fixes | Benchmark to simulate | Algorithm to implement |
|---|---|---|---|---|
| **AceSpec** — asymmetric edge-cloud collaborative inference, [2609.02514](https://arxiv.org/abs/2609.02514) | The **delegation cascade** itself (§2a): a small edge draft model + a cloud target model, with the WAN as the cost. The paper's key move is making rejection recovery **O(1) and local**, so WAN latency is hidden. | `wan_transfer_gbps`; `wan_rtt_ms`; **`draft_hit_rate`**; `branch_allocation` (non-uniform, geometrically decaying); handoff payload in **scalars, not tensors** | GSM8K, HumanEval (**0.97** draft hit); throughput (**3.52×**); **bandwidth immunity down to 50 Kbps** | Probabilistic KV-cache manager with O(1) state recovery; asymmetric scalar-only protocol; Lagrangian-optimised non-uniform branch allocation |
| **DySCo** — dynamic sharding, depth-synchronised batching, [2610.08268](https://arxiv.org/abs/2610.08268) | Edge↔cloud **split point** is a decision variable, and heterogeneous split points create idle gaps between cloud invocations. | `split_point` (layer index); `depth_sync_batch_size` | Layer-wise edge-cloud; idle-gap vs throughput | Depth-synchronised batching; dynamic shard re-assignment |
| **6G edge-device empirical evaluation** — [2611.27994](https://arxiv.org/abs/2611.27994) | The **taxonomy of delegation modes** we must be able to price: edge inference, model routing, model split, speculative decoding. | `delegation_mode` enum | Heterogeneous hardware + stochastic wireless channels (not idealised datacentre) | (evaluation methodology — defines the four modes) |
| **Disaggregated Quantization** — [2609.26333](https://arxiv.org/abs/2609.26333) | Prefill and decode want **different formats**; the **KV cache is the interface/boundary** between independently-optimised prefill and decode engines. This is exactly our `StageIntent` split. | `prefill_kv_bits` vs `decode_kv_bits`; `prefill_format` (NVFP4) / `decode_format` (LUT2/LUT3) | Qwen 3 / Gemma 3, MMLU-Pro, MMMU-Pro; NVFP4 prefill **1.49–1.67×** | Format disaggregation with a shared KV boundary; offloaded disaggregated prefill (ODP) streaming from SSD |
| **FluidPD** — in-place P/D elasticity, [2610.06917](https://arxiv.org/abs/2610.06917) | The **prefill/decode worker ratio is dynamic**, not fixed; transient imbalance is absorbed by offloading tokens rather than adding GPUs. | `prefill_decode_ratio` (dynamic); `fluid_token_offload` | Bursty + sustained P/D demand shifts; SLO violations | FluidToken offloading; SLO-aware in-place elasticity |
| **Nebula** — distributed position-independent caching, [2611.09474](https://arxiv.org/abs/2611.09474) | **Distributed KV across a cluster** + **position-independent** reuse for RAG/agent segments (the retrieved documents are not at position 0). | `cluster_kv_capacity`; `position_independent_reuse: bool` | RAG + agent long prompts; distributed cache capacity vs cost | Distributed KV cache with position-independent (segment) caching |
| **HiState / Sparse Prefix Caching** — [2610.41508](https://arxiv.org/abs/2610.41508), [2605.05219](https://arxiv.org/abs/2605.05219) | Agentic workloads **revisit earlier contexts**, so reusable prefixes need retained **checkpoints** at chosen boundaries. | `checkpoint_interval` (sparse); `recurrent_state_checkpoints` | Agent workloads; hit rate vs checkpoint density | Hierarchical prefix-cache checkpoints; sparse recurrent-state resume |

**Net effect on S2.2:** `WanLink` carries `transfer_gbps`/`rtt_ms`/`usd_per_gb`; the cascade has a `draft_hit_rate` and a non-uniform branch allocation; `split_point` and dynamic `prefill_decode_ratio` are decisions; `position_independent_reuse` and sparse checkpoints are modelled.

---

## S2.3 — ZML-style lowering registry: tile programming, kernel fusion, scheduling (ticket #5)

| Paper | What it justifies in Spec 13 | Parameter it fixes | Benchmark to simulate | Algorithm to implement |
|---|---|---|---|---|
| **ML-Triton** — multi-level compilation, [2503.14985](https://arxiv.org/abs/2503.14985) | The **multi-level IR** is the reason a lowering seam exists: lower workgroup → warp → intrinsic, preserving high-level info via **layout encoding** rather than premature lowering. | `layout_encoding`; `tile_bytes`; warp-level `num_warps`/`num_stages`; `LoweredPlan.eff_flops`/`eff_bw` | GEMM, FlashAttention-2, **warp-level Paged Attention** vs Intel XeTLA: **95 %+** geometric mean | Progressive multi-level lowering guided by layout encoding; compiler hints + warp-level API |
| **Triton-distributed** — overlapping distributed kernels, [2504.19442](https://arxiv.org/abs/2504.19442) | Distributed kernels are a **lowering target**, not a separate stack: MPMD, symmetric memory, OpenSHMEM primitives, compute/communication overlap. | `tp_degree` / `dp_degree` / `cp_degree`; `comm_overlap: bool` | AllGather/ReduceScatter intra/inter-node on H800/MI308X (**1.28–44.97×**) | MPMD model; symmetric memory + signal exchange; compiler-assisted comm overlap |
| **Hexagon-MLIR** — NPU compilation stack, [2602.19762](https://arxiv.org/abs/2602.19762) | The **edge plugin**: MLIR `linalg.generic` **operator fusion → mega-kernels** that maximise on-chip (TCM) locality and cut DRAM traffic. | `fusion_factor`; `tile_bytes` for TCM; double-buffer depth | GELU/Vec-Add on Qualcomm Hexagon (**63.9×** GELU fp16); multi-threading up to **3.95×** | `linalg.generic` fusion into mega-kernels; tiling for memory hierarchy; async multi-threading; double buffering |
| **AI as a Compiler** — AI lowering, [2609.36800](https://arxiv.org/abs/2609.36800) | An **alternative lowering backend**: an LLM lowers Triton→PTX directly, registered as one more plugin behind the same seam. | `lowering_backend` enum (`triton` \| `ai-lowering` \| …) | 12 kernels on L40S/H100/B200; recent kernels (**0.83–3.34×** Triton) | Agentic generate→evaluate→revise lowering; a verifier for the emitted ISA |
| **Together Compiler / ScanWeaver** — [2611.14681](https://arxiv.org/abs/2611.14681), [2606.00601](https://arxiv.org/abs/2606.00601) | Continual compilation and **associative-scan lowering** (the Mamba/SSM path) are lowering plugins too. | `scan_lowering: bool` | Affine recurrences / SSM kernels | Associative-scan lowering; continual (warm-start) compilation |

**Net effect on S2.3:** `LoweredPlan` carries `layout_encoding`, `tile_bytes`, `fusion_factor`, and `comm_overlap`; the registry accepts a `lowering_backend` (Triton, MLIR/NPU, AI-lowering); `tp/dp/cp_degree` are lowering parameters, not simulator branches.

---

## Cross-cutting — vector DB and agentic workflow execution

The KV module does not sit alone: the workloads it prices are RAG and agentic. These papers justify the
retrieval/agentic stages and the small-orchestrator delegation.

| Paper | What it justifies | Parameter | Benchmark | Algorithm |
|---|---|---|---|---|
| **RAGO** — systematic RAG serving optimisation, [2503.14649](https://arxiv.org/abs/2503.14649) | Retrieval is a **first-class stage** with its own bottleneck; `RAGSchema` is the analogue of our `StageIntent`. | retrieval `k`; `task_placement`; `resource_allocation`; `batching` | 4 RAG paradigms: **1.7×** max QPS/chip, **55 %** lower TTFT | RAGSchema abstraction; joint task-placement + resource + batching search; micro-batching for TTFT |
| **GRaSP** — geo-distributed RAG, [2610.26938](https://arxiv.org/abs/2610.26938) | Retrieval across **geo-distributed** stores: latency-decayed relevance under a cardinality budget and per-region caps. | `region_caps`; `latency_decay`; `egress_usd_per_gb` | Tail latency + cross-region egress cost | Drop-in latency/cost re-scoring layer (no retraining) |
| **ANNLib** — ANN search framework, [2607.17582](https://arxiv.org/abs/2607.17582) | The vector-DB primitive: recall/QPS/memory trade-off that the retrieval stage must model. | `recall@k`; `qps`; `index_memory_gb` | ANN recall vs QPS vs memory | ANN index (HNSW/IVF) benchmarking harness |
| **ToolOrchestra** — small orchestrator over tools, [2511.21689](https://arxiv.org/abs/2511.21689) | The **delegation economics** for the agentic layer: an 8B orchestrator beats a monolithic LLM on cost/latency at higher accuracy — the empirical case for the edge-SLM/server-reasoning split. | `delegation_fraction`; `orchestrator_cost`; multi-objective reward (outcome, efficiency, preference) | HLE (**37.1 %** vs GPT-5 35.1 %), τ²-Bench, FRAMES; **2.5×** more efficient, **~30 %** cost | RL orchestrator with outcome/efficiency/preference rewards; verifiable ToolScale dataset |
| **WorkflowArena** — workflow orchestration benchmark, [2611.12856](https://arxiv.org/abs/2611.12856) | The agentic workflow structure is itself a **measured capability**; we need a benchmark shape for it. | workflow structure quality | Executable multi-agent workflows | Benchmark harness for workflow orchestration |

---

## Master parameter table (what to evaluate, and the paper that sets it)

| Parameter | Unit | Default / range | Source paper |
|---|---|---|---|
| `block_size` | tokens | **16** (8–16 optimal) | PagedAttention 2309.06180 |
| `kv_bits` (K, V) | bits | 16 → 8 → **K8/V4** → **k2v2** | TTKV 2604.19769, E8 2610.15384 |
| `attention_sink_tokens` | tokens | small fixed (e.g. 4) | StreamingLLM 2309.17453 |
| `eviction_policy` | enum | sink-pinned; random is a valid baseline | StreamingLLM, Random Attention 2609.03430 |
| `kv_budget_blocks` | blocks | tier capacity | PagedAttention, EpiKV 2606.26472 |
| `transfer_gbps` (per tier) | GB/s | effective, fragmentation-aware | PulseInfer 2609.34555, TTKV |
| `prefill_tok_s` / `decode_tok_s` | tokens/s | roofline-derived | 00-core roofline |
| `handoff_worth_it` | flag | `transfer_ms < prefill_saved_ms` | PagedAttention (swap>recompute) |
| `wan_transfer_gbps` / `wan_rtt_ms` / `usd_per_gb` | GB/s / ms / USD/GB | S2.2 `WanLink` | AceSpec 2609.02514, GRaSP 2610.26938 |
| `draft_hit_rate` / `branch_allocation` | ratio / policy | non-uniform, geometric decay | AceSpec 2609.02514 |
| `split_point` / `prefill_decode_ratio` | layer / ratio | dynamic | DySCo 2610.08268, FluidPD 2610.06917 |
| `prefill_format` / `decode_format` | enum | NVFP4 / LUT2-3 | Disaggregated Quantization 2609.26333 |
| `position_independent_reuse` | flag | RAG/agent segments | Nebula 2611.09474 |
| `checkpoint_interval` | tokens | sparse | HiState 2610.41508, Sparse Prefix 2605.05219 |
| `tp_degree` / `dp_degree` / `cp_degree` | int | parallelism | Triton-distributed 2504.19442 |
| `layout_encoding` / `tile_bytes` / `fusion_factor` / `comm_overlap` | — | `LoweredPlan` fields | ML-Triton 2503.14985, Hexagon-MLIR 2602.19762 |
| `lowering_backend` | enum | triton \| mlir-npu \| ai-lowering | ML-Triton, Hexagon-MLIR, AI-as-Compiler 2609.36800 |
| `retrieval_k` / `recall@k` / `region_caps` | int / ratio | RAG stage | RAGO 2503.14649, ANNLib 2607.17582, GRaSP 2610.26938 |
| `delegation_fraction` / `escalation_rate` | ratio | cascade split | ToolOrchestra 2511.21689, AceSpec |

## Benchmarks to simulate (so our numbers are comparable)

| Domain | Datasets / shapes | Source paper |
|---|---|---|
| Serving throughput/latency | ShareGPT, Alpaca; OPT/LLaMA | PagedAttention 2309.06180 |
| Long-context decode | 128K–1M tokens; LongBench | TTKV 2604.19769, PulseInfer 2609.34555, CXL-PNM 2511.00321 |
| Reasoning | GSM8K, HumanEval; HLE, τ²-Bench, FRAMES | AceSpec 2609.02514, ToolOrchestra 2511.21689 |
| Quantised quality | MMLU-Pro, MMMU-Pro (Qwen 3 / Gemma 3) | Disaggregated Quantization 2609.26333 |
| Kernels | GEMM, FlashAttention-2, Paged Attention vs XeTLA; 12 kernels on L40S/H100/B200; GELU/Vec-Add on Hexagon | ML-Triton 2503.14985, AI-as-Compiler 2609.36800, Hexagon-MLIR 2602.19762 |
| RAG | 4 RAG paradigms; ANN recall/QPS; geo-RAG tail latency | RAGO 2503.14649, ANNLib 2607.17582, GRaSP 2610.26938 |
| Agentic | HoVer, SWE-bench, FinanceBench; WorkflowArena | PBKV 2605.06472, WorkflowArena 2611.12856 |

## Algorithms to implement (by ticket)

**S2.1** — paged block table (PagedAttention); sink-pinned rolling-window eviction (StreamingLLM); temporal tiering with differential K/V quantisation (TTKV); interruptible layer-wise offload scheduling + gather-transfer-scatter (PulseInfer); graph-prediction eviction/prefetch for agentic traffic (PBKV).

**S2.2** — edge-draft/cloud-target cascade with O(1) local state recovery and non-uniform branch allocation (AceSpec); dynamic split-point and depth-synchronised batching (DySCo); prefill/decode format disaggregation over a shared KV boundary (Disaggregated Quantization); in-place P/D elasticity + token offload (FluidPD); distributed position-independent caching (Nebula); sparse checkpoint retention (HiState, Sparse Prefix Caching).

**S2.3** — progressive multi-level lowering guided by layout encoding (ML-Triton); MPMD + symmetric memory + comm overlap (Triton-distributed); `linalg.generic` mega-kernel fusion for on-chip locality (Hexagon-MLIR); AI lowering (LLM→ISA) as a registered backend (AI-as-Compiler).

**Cross-cutting** — RAGSchema-style joint placement/resource/batching search (RAGO); latency/cost re-scoring for geo-RAG (GRaSP); RL orchestrator with outcome/efficiency/preference rewards (ToolOrchestra).

---

## Citation list

1. Kwon et al. *Efficient Memory Management for LLM Serving with PagedAttention.* SOSP 2023. arXiv:2309.06180
2. Xiao et al. *Efficient Streaming Language Models with Attention Sinks.* ICLR 2024. arXiv:2309.17453
3. *TTKV: Temporal-Tiered KV Cache for Long-Context LLM Inference.* arXiv:2604.19769
4. *PulseInfer: I/O-Centric Sparse KV Cache Offloading.* arXiv:2609.34555
5. *Scalable Processing-Near-Memory for 1M-Token LLM Inference (CXL).* arXiv:2511.00321
6. *E8 Lattice Key Quantization for Low-Bit KV-Cache Compression.* arXiv:2610.15384
7. *EpiKV: Epiphany-Aware KV Cache Eviction Without the Attention Matrix.* arXiv:2606.26472
8. *Random Attention: Rethinking KV Cache Eviction for Efficient Reasoning.* arXiv:2609.03430
9. *ValueDiff: Value-Geometric KV Cache Eviction for Sink-Suppressed LLMs.* arXiv:2609.23314
10. *Efficient Serving for Dynamic Agent Workflows with Prediction-based KV-Cache Management (PBKV).* arXiv:2605.06472
11. *AceSpec: Asymmetric Edge-Cloud Collaborative Framework.* arXiv:2609.02514
12. *DySCo: Dynamic Sharding for Collaborative Edge-Cloud LLM Inference.* arXiv:2610.08268
13. *Rethinking Edge-Device Collaborative LLM Inference for 6G AI Edge.* arXiv:2611.27994
14. *Disaggregated Quantization: Specializing LLM Prefill and Decode.* arXiv:2609.26333
15. *FluidPD: In-Place Elasticity for SLO-Aware Prefill-Decode Disaggregated Serving.* arXiv:2610.06917
16. *Nebula: Distributed Position-Independent Caching for LLM Serving.* arXiv:2611.09474
17. *HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads.* arXiv:2610.41508
18. *Sparse Prefix Caching for Hybrid and Recurrent LLM Serving.* arXiv:2605.05219
19. *ML-Triton: A Multi-Level Compilation and Language Extension to Triton.* arXiv:2503.14985
20. *Triton-distributed: Programming Overlapping Kernels on Distributed AI Systems.* arXiv:2504.19442
21. *Hexagon-MLIR: An AI Compilation Stack for Qualcomm's NPUs.* arXiv:2602.19762
22. *AI as a Compiler: Compiling Triton Kernels without the Triton Compiler.* arXiv:2609.36800
23. *RAGO: Systematic Performance Optimization for RAG Serving.* arXiv:2503.14649
24. *GRaSP: Latency-Aware Optimization for Geo-Distributed RAG.* arXiv:2610.26938
25. *ANNLib: A Development Framework for Efficient Approximate Nearest Neighbor Search.* arXiv:2607.17582
26. *ToolOrchestra: Elevating Intelligence via Efficient Model and Tool Orchestration.* arXiv:2511.21689
27. *WorkflowArena: Benchmarking Executable Workflow Orchestration in Multi-Agent Systems.* arXiv:2611.12856
