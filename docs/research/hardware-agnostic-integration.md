# Hardware-agnostic integration — the library map and the wrapper pattern

**Question.** Across NVIDIA, AMD, Modular, ZML, Intel, Apple, Qualcomm and Google, which GitHub
libraries can we modularise behind wrappers, and how do we define the integration so the *same*
programming pattern (tile programming, fusion, prefill/decode, KV tiering, comm) is expressed once and
supported across every hardware configuration?

**Answer, in one line.** Do not wrap vendors; wrap the **eight stable seams** the ecosystem has already
converged on. Each seam has a portable contract; each vendor library is a thin adapter behind it; the
simulator branches on the seam, never on the vendor.

Research date: 2026-12-05. Sources are GitHub repos and vendor docs, linked in §8. Everything here is
`vendor_claim` / documentation — it selects adapters and knobs, and never enters a `measured` frontier.

---

## 1. The integration thesis

The naive approach — one adapter per vendor, per layer — is an N×M explosion: N vendors × M layers
(ISA, memory, graphs, comm, compiler, serving, verification). The ecosystem has already collapsed most
of that N×M into a handful of **portable contracts** that many vendors now implement. If we build on
the contracts, adding a vendor is a plugin, not a fork of the simulator.

The evidence that the contracts exist:

- **StableHLO + PJRT** is the graph-level contract: JAX, TensorFlow, PyTorch/XLA, **ZML**, **IREE**,
  and **Modular MAX**'s MLIR all meet there. PJRT is literally "the hardware-agnostic device-runtime
  API" — implement it and your accelerator runs JAX.
- **Triton** is the kernel-level contract: CUDA and ROCm today, Gluon for explicit layouts, and it is
  the code-generation layer *inside* XLA and inside the HF kernel hub.
- **The HF `kernels` hub** is the *distribution* contract: `get_kernel("org/name")` loads a portable,
  versioned kernel package whose supported architectures are declared, with ROCm/Metal/XPU/TPU/Neuron
  tiers.
- **NIXL** is the transport contract: Dynamo, llm-d, vLLM and TensorRT-LLM all move KV through it.
- **LMCache / KVBM** are the KV-tiering contracts: engine-independent, multi-backend, cross-engine.
- **The OpenAI-compatible API** is the serving contract: vLLM, SGLang, TensorRT-LLM, MAX and Dynamo all
  speak it.
- **The Gateway API Inference Extension / EPP** is the routing contract: KV-cache-aware, load-aware,
  LoRA-aware endpoint picking, framework-neutral.

---

## 2. The eight seams

| # | Seam | Portable contract | What the wrapper does | Vendors that plug in |
|---|---|---|---|---|
| 1 | **Graph / IR** | StableHLO + PJRT/IFRT | lower a `StageIntent` graph to StableHLO; run via a PJRT client | XLA/JAX, ZML, IREE, PyTorch/XLA, Modular MAX |
| 2 | **Kernel / DSL** | Triton (+ Gluon), HF `kernels` | lower a tile/fusion intent to a kernel; load a versioned kernel | CUTLASS/CuTe, CK `ck_tile`, Triton/Gluon, Mojo, MLX/MSL, QNN, XeTLA |
| 3 | **Attention backend** | pluggable attention `Backend` | select/config the attention impl | vLLM, SGLang, FlashInfer, ZML, TRT-LLM, AITER |
| 4 | **KV transfer / offload** | connectors + block manager | price/execute a tier move | LMCache, Dynamo KVBM, SGLang HiCache, TRT-LLM KV exchange |
| 5 | **Serving / API** | OpenAI-compatible HTTP | launch/bench a server | vLLM, SGLang, TRT-LLM, MAX, Dynamo, llm-d |
| 6 | **Transport / fabric** | NIXL / RDMA / EFA / NVLink | move bytes between tiers/nodes | NIXL, NCCL, RCCL, NVSHMEM, UCX, EFA |
| 7 | **Routing** | EPP protocol / InferencePool | score and pick a replica | llm-d EPP, GKE Inference Gateway, any ext-proc gateway |
| 8 | **Verification** | roofline / parity / anti-hack gates | reject impossible numbers | SOL-ExecBench, KernelGuard, ncu, rocprof, Omniperf, Xcode Metal Trace, HF kernel CI |

The repo already implements seams 5, 6 and 8 partially (`ports/`, `gpu_adapters.py`), and seam 2's
*registry* is the subject of **S2.3** (`targets/dsl_lowering.py`). This document says how to fill the
rest without vendor branches.

---

## 3. Library catalog (vendor × tier)

Tier names are the repo's `GpuStackTier`. `repo` is the GitHub project.

### NVIDIA

| Tier | Library | Repo | Role / contract |
|---|---|---|---|
| ISA | CUDA / PTX / SASS | (toolkit) | inline PTX, warp shuffles, SASS inspection |
| ISA | CUTLASS / CuTe DSL | `NVIDIA/cutlass` | tensor-core micro-tiled GEMM/FlashAttention |
| ISA | cuDNN / cuBLAS | (toolkit) | dense libs XLA/Triton fall back to |
| Memory/IO | GPUDirect Storage, DALI | `NVIDIA/gds`, `NVIDIA/DALI` | NVMe→VRAM DMA, I/O overlap |
| Memory/IO | **Dynamo KVBM** | `ai-dynamo/dynamo` (`lib/bindings/kvbm`) | G1 GPU → G2 host → G3 SSD → G4 object tiering; block lifecycle allocate→register→match; NIXL |
| Execution | CUDA Graphs / streams | (toolkit) | zero-overhead launch, persistent grids |
| Interconnect | NCCL / NVLink / SHARP | `NVIDIA/nccl` | collectives |
| Interconnect | **NIXL** | `ai-dynamo/nixl` | point-to-point KV transfer over RDMA/NVLink/NVMe |
| Compiler | Triton | `triton-lang/triton` | portable kernel DSL (CUDA+ROCm) |
| Compiler | **TensorRT-LLM** | `NVIDIA/TensorRT-LLM` | compiled engine, disaggregated serving, KV cache exchange (multi-backend, layout transform) |
| Serving | vLLM | `vllm-project/vllm` | continuous batching, PagedAttention, prefix cache |
| Serving | SGLang | `sgl-project/sglang` | RadixAttention, structured decoding |
| Serving | Dynamo + ModelExpress | `ai-dynamo/dynamo`, `ai-dynamo/modelexpress` | datacenter-scale serving; weight streaming (7× cold-start) |

### AMD

| Tier | Library | Repo | Role / contract |
|---|---|---|---|
| ISA | HIP / ROCm | `ROCm/ROCm` | AMD GPU runtime |
| ISA | Composable Kernel (CK) | `ROCm/composable_kernel` | **`ck_tile` tile-programming** API; `block_tile_pipeline`; FMHA fwd/bwd |
| ISA | hipBLASLt / MIOpen / rocPRIM | `ROCm/*` | dense libs (XLA ROCm backend wraps these) |
| Compiler | **AITER** | `ROCm/aiter` | AI Tensor Engine for ROCm: Triton + CK + ASM backends, framework-agnostic, **default attention backend for vLLM/SGLang on ROCm**; JAX XLA FFI bridge |
| Interconnect | RCCL / xGMI | `ROCm/rccl` | AMD collectives |
| Serving | ATOM | `ROCm/ATOM` | native on AITER |

### Modular (MAX / Mojo)

| Tier | Library | Repo | Role / contract |
|---|---|---|---|
| Compiler | **MAX graph compiler** | `modular/modular` (`GraphCompiler/`) | MLIR graph compiler; automatic elementwise fusion; device-graph construction |
| Compiler | **Mojo kernels** | `modular/modular` (`max/kernels/`) | accelerator kernel library; `custom_extensions`; `comptime if` for CPU/GPU |
| Runtime | **MAX runtime** | `modular/modular` | source-available runtime; backends for NVIDIA, AMD, Apple Silicon, CPU; Qualcomm Dragonfly + Google TPU planned |
| Serving | **MAX serve** | `modular/modular` | OpenAI-compatible serving; `InferenceSession`; eager + graph modes |

**Status note:** as of 2026 the full MAX stack (graph compiler, runtime, hardware backends) is
**source-available** under the MAX License, and the Mojo compiler is open source. This is a first-class
target for our seam 1 and seam 2 adapters.

### ZML

| Tier | Library | Repo | Role / contract |
|---|---|---|---|
| Compiler | **ZML** | `zml/zml` | Zig + MLIR/StableHLO + PJRT; single codebase → CUDA/ROCm/oneAPI/TPU/Neuron; `dsl/` plugin dir |
| Compiler | **ZML/v2 attention** | `zml/zml` | `zml.attention.Backend` — a pluggable attention backend (vanilla / FA2 / FA3) |
| Memory/IO | `zml.mem.DmaAllocator`, `zml.io.MemoryWriter` | `zml/zml` | pinned memory, zero-copy overlapped I/O, userland VFS |

### Intel

| Tier | Library | Repo | Role / contract |
|---|---|---|---|
| ISA | oneAPI / SYCL | `oneapi-src/*` | Intel GPU/CPU compute |
| ISA | XeTLA | (oneAPI) | expert tile lib that ML-Triton matches at 95 % |
| Compiler | **OpenVINO** | `openvinotoolkit/openvino` | optimised inference graphs, INT8/INT4, CPU/GPU/NPU |
| Compiler | **IPEX-LLM** | `intel/ipex-llm` | ⚠️ **archived 2026-01-28** — do not depend; use llama.cpp SYCL + OpenVINO |

### Apple

| Tier | Library | Repo | Role / contract |
|---|---|---|---|
| ISA | Metal (MSL) | (SDK) | simdgroup matrix, threadgroup memory |
| Runtime | **MLX** | `ml-explore/mlx` | unified-memory array framework, quant kernels |
| Compiler | jax-mps / palladium | `jax-ml/jax-mps`, `palladium` | Metal kernel compiler for JAX via **Pallas** |

### Qualcomm

| Tier | Library | Repo | Role / contract |
|---|---|---|---|
| ISA | QAIRT / QNN (Hexagon HTP) | `quic/ai-hub-*` | static-graph NPU execution, HVX, VTCM |
| Compiler | **Hexagon-MLIR** | (paper arXiv:2602.19762) | MLIR → Hexagon; `linalg.generic` mega-kernel fusion |
| Tooling | Qualcomm AI Hub | `quic/ai-hub-models` | device profiling, `ExecutionAudit` (CPU-fallback detection) |

### Google

| Tier | Library | Repo | Role / contract |
|---|---|---|---|
| Compiler | **XLA / OpenXLA** | `openxla/xla` | StableHLO → HLO → CPU/GPU/TPU; GPU codegen fans out to cuBLAS/cuDNN/Triton |
| Compiler | **Pallas** | `jax-ml/jax` (`jax/pallas`) | kernel language: GPU→Triton, TPU→**Mosaic**; escape hatch as `custom-call` |
| Runtime | **PJRT / IFRT** | `openxla/xla` | hardware-agnostic device-runtime API (the seam) |
| Serving | tpu-inference | `vllm-project/tpu-inference` | JetStream successor (JetStream archived 2026-02-01) |
| Compiler | Helion | `pytorch-labs/helion` | high-level kernel DSL; compiles to Pallas for TPU |

### Cross-vendor / distribution

| Tier | Library | Repo | Role / contract |
|---|---|---|---|
| Compiler | **Triton + Gluon** | `triton-lang/triton` | tile SPMD DSL; **Gluon** adds explicit layouts/warp specialization/TMA |
| Compiler | torch.compile / Inductor | `pytorch/pytorch` | vertical fusion + CUDA-graph capture |
| Compiler | IREE | `iree-org/iree` | MLIR end-to-end, multiple HAL backends |
| Compiler | TVM / Relax | `apache/tvm` | graph + tensor IR |
| Kernel hub | **HF `kernels`** | `huggingface/kernels` | `get_kernel("org/name", version=N)`; `kernel-builder`; `kernels-community`; hardware tiers (CUDA/CPU T1, ROCm/XPU/Metal/TPU T2, Huawei NPU/Neuron T3) |
| KV tiering | **LMCache** | `LMCache/LMCache` | engine-independent KV daemon; `LMCacheConnectorV1` (in-process) / `LMCacheMPConnector` (MP server); cross-engine SGLang↔vLLM reuse; 256-token chunks |
| KV tiering | SGLang HiCache | `sgl-project/sglang` | L1 GPU / L2 host / L3 shared |
| Routing | **Gateway API Inference Extension** | `kubernetes-sigs/gateway-api-inference-extension` | EPP protocol; KV-cache/load/LoRA-aware routing |
| Routing | llm-d Router | `llm-d/llm-d-router` | EPP + scheduler |
| Verify | SOL-ExecBench / KernelGuard | `wafer-ai/*` | roofline floor, register-spill and batch-invariant gates |

---

## 4. The agnostic wrapper pattern

One interface per seam, one thin adapter per vendor. The simulator calls the **registry**, never a
vendor symbol. This is the S2.3 `LoweringPlugin` generalised to all eight seams.

```mermaid
flowchart TB
    subgraph Intent["Portable intent (vendor-free)"]
        SI["StageIntent: prefill | decode | preprocess | postprocess | etl"]
        KVQ["KvTierRequest: seq_len, kv_bits, target tier"]
        RTQ["RoutingRequest: prefix hash, load, lora"]
    end

    subgraph Registry["Seam registries (resolve by capability, not by name)"]
        LR["LoweringRegistry<br/>(seam 1+2: graph / kernel)"]
        AR["AttentionBackendRegistry<br/>(seam 3)"]
        KR["KvTierRegistry<br/>(seam 4)"]
        SR["ServingRegistry<br/>(seam 5)"]
        CR["TransportRegistry<br/>(seam 6)"]
        RR["RoutingRegistry<br/>(seam 7)"]
    end

    subgraph Adapters["Thin vendor adapters (declare isa + knobs + fabric)"]
        A1["XLA/PJRT · ZML · IREE · MAX"]
        A2["Triton/Gluon · CUTLASS · CK ck_tile · Mojo · MLX · QNN · XeTLA"]
        A3["FlashInfer · AITER · ZML attention · vLLM attn"]
        A4["LMCache · Dynamo KVBM · SGLang HiCache · TRT-LLM"]
        A5["vLLM · SGLang · TRT-LLM · MAX · Dynamo"]
        A6["NIXL · NCCL · RCCL · NVSHMEM · UCX · EFA"]
        A7["llm-d EPP · GKE Inference Gateway"]
    end

    subgraph Sim["Simulator (no vendor branches)"]
        RF["simulate/roofline"]
        PT["simulate/partition"]
        PL["planner/core"]
    end

    SI --> LR
    KVQ --> KR
    RTQ --> RR
    LR --> A1
    LR --> A2
    AR --> A3
    KR --> A4
    SR --> A5
    CR --> A6
    RR --> A7
    A1 -->|"LoweredPlan"| RF
    A2 -->|"LoweredPlan"| RF
    A3 -->|"attn config"| RF
    A4 -->|"TierBreakEven"| PT
    A5 -->|"measured rows"| RF
    A6 -->|"transfer_gbps"| PT
    RF --> PL
    PT --> PL
```

**The adapter contract (one dataclass, reused).** This is `GpuAdapterSpec` extended with a `seam`
field and an optional `lower()` hook:

```python
@dataclass(frozen=True)
class SeamAdapter:
    key: str                     # "lmcache", "kvbm", "triton-gluon", "max-graph", ...
    seam: Seam                   # graph | kernel | attention | kv_tier | serving | transport | routing | verify
    tier: GpuStackTier
    supported_isas: tuple[ISA, ...]
    min_compute_capability: tuple[int, int] | None = None
    knobs: tuple[str, ...] = ()          # the tunables the planner sweeps
    requires_fabric: tuple[str, ...] = () # nvlink, rdma, efa, nvme, wan
    contract_version: str = ""            # e.g. PJRT API version, kernels version branch
    reference_source: str = ""            # the repo/paper
```

Adding a vendor = one `SeamAdapter` + one `lower()`/`run()` implementation. **No edit to
`simulate/`.**

---

## 5. Same programming pattern, every hardware

The point of the seams is that each *programming pattern* is written once and lowered per vendor.

| Pattern | Written once as | NVIDIA | AMD | Modular | ZML / XLA | Apple | Qualcomm | Intel |
|---|---|---|---|---|---|---|---|---|
| **Tile programming** | Triton/Gluon `LoweredPlan` | CUTLASS/CuTe, TMA | CK `ck_tile` | Mojo kernels | Pallas / StableHLO | MLX simdgroup | Hexagon HVX/TCM | XeTLA |
| **Kernel fusion** | graph fusion intent | cuDNN/TRT fusion | CK epilogue pipeline | MAX graph compiler | XLA fusion passes | MLX fusion | Hexagon-MLIR mega-kernel | OpenVINO fusion |
| **Prefill / decode** | `StageIntent` + format | TRT-LLM disagg | AITER MLA/MHA | MAX session | ZML attention backend | MLX | QNN graphs | OpenVINO |
| **KV tiering** | `KvTierRequest` + `tier_break_even` | KVBM (G1–G4), NIXL | ROCm + KVBM | MAX KV | ZML `DmaAllocator` | unified memory | on-device KV | host tier |
| **Comm / sharding** | `tp/dp/cp_degree` | NCCL/NVLink/SHARP | RCCL/xGMI | MAX mesh | PJRT/IFRT sdy.mesh | — | — | oneCCL |
| **Serving API** | OpenAI-compatible | vLLM/SGLang/TRT-LLM/Dynamo | vLLM/SGLang+AITER | MAX serve | ZML/LLMD | MLX serve | AI Hub | OpenVINO Model Server |
| **Routing** | EPP score | llm-d EPP | llm-d EPP | — | — | — | — | GKE Inference Gateway |

The rows are the **same six intents**; only the adapter column changes. That is the whole design.

---

## 6. Gap analysis vs the repo today

`targets/gpu_adapters.py` already has 23 adapters across 7 tiers and covers NVIDIA, AMD, Apple,
Qualcomm and ZML well. `targets/backends.py` has `vllm, sglang, llmd, llamacpp-*, mlx, litert-lm,
qai-hub, onnxruntime`. Gaps, ranked by value:

| Gap | Add | Seam | Why |
|---|---|---|---|
| **Modular MAX / Mojo** absent | `max-graph` (compiler), `max-serve` (serving), `mojo-kernel` (ISA) | 1, 2, 5 | now source-available; a real second graph-compiler path beside ZML/XLA |
| **KV-tier implementations** only named generically | `lmcache`, `kvbm`, `sglang-hicache` adapters behind `kv-cache-tiering` | 4 | the ticket S2.1 prices them; we need the concrete connectors |
| **NIXL** buried in one comm adapter | promote to a first-class transport adapter used by both KVBM and disagg P/D | 6 | it is the ecosystem's transport contract |
| **TensorRT-LLM** reserved (Spec 12) | `tensorrtllm` backend + disagg serving | 5 | third production serving engine; KV cache exchange is a distinct contract |
| **HF `kernels` hub** absent | `hf-kernels` loader adapter | 2 | the distribution contract for portable kernels across tiers |
| **Triton Gluon** treated as Triton | `triton-gluon` kernel adapter | 2 | explicit layouts/warp-spec/TMA — the "tile programming" lever |
| **Pallas / XLA / IREE / Helion** absent | `pallas`, `xla-pjrt`, `iree`, `helion` graph adapters | 1 | the graph seam; one intent, many compilers |
| **Routing** absent | `epp-router` adapter | 7 | KV-cache-aware routing is a planner decision, not an ops detail |
| **Intel** via ZML only | `openvino`, `llama.cpp-sycl` | 1, 2 | IPEX-LLM is **archived**; OpenVINO + SYCL is the live path |

Two honesty notes to carry into the adapters:

1. **IPEX-LLM was archived 2026-01-28.** Do not build a wrapper on it; route Intel through
   llama.cpp-SYCL / OpenVINO / ZML-oneAPI.
2. **JetStream was archived 2026-02-01.** TPU serving is `tpu-inference` now.

---

## 7. Wrapper build plan (thin first)

Build order favours **thin adapters over stable contracts**, and defers anything needing a vendor SDK.

**Phase A — no vendor SDK (pure Python + HTTP/loader contracts).**
1. `hf-kernels` adapter (seam 2): `get_kernel` + `has_kernel` + `get_kernel_variants`; declare
   `contract_version = version branch`.
2. `openai-http` serving adapter (seam 5): one adapter for vLLM/SGLang/TRT-LLM/MAX/Dynamo; `launch`
   returns a `LaunchSpec`, the plane spawns.
3. `lmcache` / `kvbm` / `hicache` KV adapters (seam 4): connector config + `tier_break_even`.
4. `nixl` transport adapter (seam 6): transfer `gbps` + fabric requirements.
5. `epp-router` adapter (seam 7): the EPP score inputs (prefix length, load, LoRA).

**Phase B — compiler/IR contracts (needs the toolchains, opt-in extras).**
6. `xla-pjrt` / `zml` / `iree` graph adapters (seam 1): emit StableHLO, run via PJRT.
7. `triton-gluon` + `pallas` kernel adapters (seam 2): `LoweredPlan` with explicit layouts.
8. `max-graph` / `max-serve` (seams 1, 5).
9. `attention-backend` port (seam 3): FlashInfer / AITER / ZML / vLLM.

**Invariants (unchanged from CONTRIBUTING).**
- **Measured or labelled.** Adapter defaults are `vendor_claim`; a number is `measured` only from a
  real run.
- **Delegate to installed packages.** Import the vendor's own enum/descriptor; never copy it.
- **Ports, not platforms.** A new vendor is a `SeamAdapter`, never an `if` in `simulate/`.
- **Units in names.** `transfer_gbps`, `tile_bytes`, `blocks`, `ms`, `tok_s`.
- **Fail closed.** An unsupported `(seam, target, intent)` raises with the candidate list.

---

## 8. Sources (2026-12-05)

**NVIDIA** — `github.com/NVIDIA/TensorRT-LLM` (disaggregated serving, KV cache exchange);
`github.com/ai-dynamo/dynamo` + `docs.nvidia.com/dynamo/.../kvbm` (KVBM G1–G4, block lifecycle,
NIXL); `github.com/ai-dynamo/nixl`; `github.com/NVIDIA/cutlass`; `github.com/NVIDIA/nccl`.

**AMD** — `github.com/ROCm/aiter` (Triton/CK/ASM, default vLLM/SGLang attention on ROCm, MLA 17×,
MHA 14×, JAX XLA FFI); `github.com/ROCm/composable_kernel` (`ck_tile`, FMHA, block_tile_pipeline);
`github.com/ROCm/rccl`.

**Modular** — `github.com/modular/modular`; `modular.com/blog/max-license` (source-available 2026);
`docs.modular.com/max/develop/build-custom-ops`; `modular.com/blog/26-7`.

**ZML** — `github.com/zml/zml`; `zml.ai/posts/zml-v2` (pluggable attention, `DmaAllocator`, VFS);
`docs.zml.ai`.

**Intel** — `github.com/intel/ipex-llm` (**archived 2026-01-28**);
`github.com/openvinotoolkit/openvino`; llama.cpp SYCL backend.

**Apple** — `github.com/ml-explore/mlx`; `jax-ml/jax-mps`, palladium (Metal Pallas backend).

**Qualcomm** — `github.com/quic/ai-hub-models`; Hexagon-MLIR, arXiv:2602.19762.

**Google** — `github.com/openxla/xla`; `openxla.org/xla/gpu_architecture` (StableHLO→HLO→codegen);
`jax-ml/jax` Pallas (`Mosaic` on TPU); `rocm.blogs.amd.com/.../openxla-jax-rocm`;
`github.com/vllm-project/tpu-inference`.

**Cross-vendor** — `github.com/triton-lang/triton` (Gluon tutorials);
`github.com/huggingface/kernels` (hardware tiers); `github.com/LMCache/LMCache` (connectors, MP
server, cross-engine reuse); `github.com/sgl-project/sglang` (HiCache);
`github.com/kubernetes-sigs/gateway-api-inference-extension` (EPP);
`github.com/llm-d/llm-d-router`; `github.com/pytorch-labs/helion`;
`github.com/iree-org/iree`; `wafer-ai/*` (SOL-ExecBench, KernelGuard).
