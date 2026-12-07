# Attention kernel backends: what each library gives us, and where it runs

Research note for **Spec 13 §8** (the lowering seam) and **Spec 08** (execution plane). Compiled
2026-12-07 from the vendor repositories, PyPI metadata, the SkyPilot v8 catalogue vendored at
`vendor/skypilot-catalog`, and three papers found with the `alphaxiv` skill.

**Provenance:** every throughput figure below is `vendor_claim` unless marked otherwise. Nothing in
this note enters a `measured` frontier.

## 1. Who actually defines "prefill" and "decode" in Python

The open-source inference engines converged on a *shared kernel layer* rather than each owning
attention math:

| Library | Prefill symbol | Decode symbol | Paged KV | Block-scaled |
|---|---|---|---|---|
| **FlashInfer** (`flashinfer-python`) | `BatchPrefillWithPagedKVCacheWrapper`, `BatchPrefillWithRaggedKVCacheWrapper` | `BatchDecodeWithPagedKVCacheWrapper`, `cudnn_batch_decode_with_kv_cache` | ✅ | ✅ |
| **FlashAttention-2/3** (`flash-attn`) | `flash_attn_varlen_func`, `flash_attn_func` | `flash_attn_with_kvcache` | ✅ | ✅ |
| **FlashAttention-4** (`flash-attn-4`) | `flash_attn.cute.interface.flash_attn_func`, `flash_fwd_sm100`, `flash_fwd_sm120` | `flash_fwd_decode_sm100` | ✅ | ✅ |
| **Triton** (`triton`) | — (a DSL; the kernel author picks the stage) | — | ❌ | ❌ |
| **PyTorch SDPA** (`torch`) | `nn.functional.scaled_dot_product_attention` | same symbol (stage-agnostic) | ❌ | ❌ |

These are declared as data in `paretoplanner/standards/kernel_backends.py::KERNEL_BACKENDS` and
translated into the published `StageIntent` vocabulary, so the planner inherits the libraries' names
instead of inventing synonyms.

## 2. Why they cannot be core dependencies

PyPI metadata (2026-12):

| Package | `requires_dist` (abridged) | Wheels |
|---|---|---|
| `flashinfer-python` 0.7.6 | `cuda-python>=12.0`, `cuda-tile>=1.4`, `apache-tvm-ffi`, `nccl4py` | linux x86_64 only |
| `flash-attn` 2.8.3 | `torch`, `einops` | **none** (source-only CUDA build) |
| `flash-attn-4` 4.0.0b42 | `nvidia-cutlass-dsl>=4.6.2`, `quack-kernels`, `torch` | linux x86_64 only, **beta** |
| `triton` 3.9.0 | — | linux x86_64 / aarch64 only |
| `torch` 2.15.0 | filelock, sympy, networkx, jinja2 | linux + macOS |

Importing any CUDA package at module load would break both the macOS developer loop and the GPU-less
`ubuntu-latest` CI job. So: **declaration is data, availability is probed, the import is opt-in and
gated**.

## 3. Hardware envelope → backend preference

`rank_backends_for_target()` orders candidates newest-kernel-family-first
(`flash-attn-4` → `flash-attn` → `flashinfer` → `triton` → `torch-sdpa`), filtered by ISA and CUDA
compute capability.

| Target preset | CC | Eligible backends | Cloud instance (SkyPilot v8, `vendor_claim`) |
|---|---|---|---|
| `nvidia/blackwell-b200` | `(10, 0)` | **FA-4**, FA-2/3, FlashInfer, Triton, SDPA | AWS `p6-b200.48xlarge` (`$160.65/h`, 8 GPU) |
| `nvidia/hopper-h100-sxm` | `(9, 0)` | FA-2/3, FlashInfer, Triton, SDPA | AWS `p5.48xlarge` (`$68.80/h`, 8 GPU) / `p5.4xlarge` (`$8.60/h`, 1 GPU) |
| `nvidia/ampere-a100-40gb` | `(8, 0)` | FA-2/3, FlashInfer, Triton, SDPA | GCP `a2-highgpu-1g` / AWS `p4d.24xlarge` |
| `nvidia/ada-l4` | `(8, 9)` | FA-2/3, FlashInfer, Triton, SDPA | AWS `g6.16xlarge` (`$4.93/h`, 1 GPU) / `g6.12xlarge` (`$6.67/h`, 4 GPU) |
| `amd/cdna4-mi355x` | — | Triton, SDPA (ROCm) | BYOK ROCm node |
| `apple/a18-pro` | — | SDPA (Metal) | on-device |
| `qualcomm/snapdragon-8gen3-adreno-750` | — | **none** | on-device NPU (QNN/LiteRT path, not this seam) |

A phone NPU ranking zero CUDA backends is a *correct signal*, not a gap: that tier is served by
`targets/backends.py` (`qai-hub`, `litert-lm`, `llamacpp-*`) and profiled through Qualcomm AI Hub.

## 4. What the papers actually justify

**FlashAttention-4 — Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling**
(arXiv:2603.05451; Zadouri, Hoehnerbach, Shah, Liu, Thakkar, Dao — Princeton / Together AI / Meta /
NVIDIA / Colfax)

- Blackwell doubles tensor-core throughput while shared-memory bandwidth and the exponential unit
  (MUFU: 16 ops/cycle/SM vs 8192 ops/cycle/SM for MMAs) barely move, so **softmax-side work becomes
  the bottleneck**, not the matmuls.
- Techniques: fully asynchronous MMA pipelines with 128×128 tiles; a software-emulated `2^x` on FMA
  units (Cody–Waite reduction + degree-3 polynomial, 10–25 % of entries); conditional softmax
  rescaling when the running-max change is below τ; TMEM-resident intermediates; 2-CTA MMA mode
  halving operand-B shared-memory traffic and `dQ` atomic reductions.
- Results on B200: **1613 TFLOP/s BF16 (71 % utilisation)**, 1.3× over cuDNN 9.13 and 2.7× over
  Triton on forward; deterministic backward at 75 % of the non-deterministic speed.
- **Implementation is CuTe-DSL embedded in Python**, with 20–30× faster compilation than the C++
  template approach (2.5 s vs 55 s for the forward pass) — which is precisely why a *Python*
  backend registry can cover it.

*Consequence for us:* FA-4 is `sm_100+` only, so `min_compute_capability=(10, 0)` is a hard gate, and
the compile-time win is why registering it as a plugin (rather than hand-writing kernels) is viable.

**Hardware-Aware FP4 FlashAttention-4** (arXiv:2609.04105; Graphcore Research)

- FP4 tensor cores do **not** automatically speed attention up: once the matmuls shrink, softmax
  conversion and on-chip dependencies dominate.
- `Direct-P` maps scores straight to FP4 probabilities: up to **2.13× the BF16 forward throughput on
  GB200** (peak 2998 TFLOP/s), with 95.5 % prediction agreement with BF16 on ViT.
- The causal path reuses forward quantization in the backward pass and uses FP8 gradients: 1.14× on a
  full 8B-parameter single-GPU update; **all tested MXFP4 P/V training trajectories diverge**.

*Consequence for us:* `block_scaled=True` is declared as a *capability* and never assumed to be free;
and FP4 attention is only admissible for inference on Blackwell with a quality-retention record —
which is exactly what `Quality` in the evidence plane exists to carry.

**FlashInfer — Efficient and Customizable Attention Engine for LLM Inference Serving**
(arXiv:2501.01005)

- The shared paged prefill/decode engine under vLLM, SGLang and MLC-Engine; explicit prefill and
  decode wrappers over paged KV blocks, CUDA-Graph compatible.
- NVIDIA upstreamed several TensorRT-LLM kernels into FlashInfer, which is why a single
  `flashinfer` registration covers many engines.

*Consequence for us:* FlashInfer is the **portable baseline** for any CUDA tier that runs vLLM or
SGLang, and the reason our KV oracle's `block_size` must keep matching the engine's page size.

## 5. How this wires into the planner

```
StageIntent (published standard, dependency-free)
        │
KERNEL_BACKENDS (declared symbols + ISA/CC envelope)      ← this note
        │
hardware_supports_backend(target) ──► rank_backends_for_target(target)
        │                                     │
        │                                     └─► which kernel family the plugin may claim
        ▼
load_kernel_backend(key, target=…)  ── opt-in import, gated: hardware → platform → installed → import
        │
LoweringPlugin.lower()  ──► LoweredPlan(eff_flops, eff_bw, provenance)
        │
simulate/roofline  ──► prefill_tok_s ──► runtime/kv_cache (S2.1 break-even + handoff)
```

The efficiency a plugin reports must be tagged: a `vendor_claim` datapoint from a paper, a
`modelled` estimate, or `measured` from our own probe on a pinned card. A kernel family being
*available* on a target never by itself makes a number `measured`.

## 6. Confirmed non-members

- **ZML** — compiles Zig against CUTLASS/CuTe, ROCm and XLA/TPU with **no Python runtime at all**;
  it cannot be imported as a Python kernel backend. It belongs on the lowering-plugin side
  (Spec 08).
- **TensorRT-LLM** — `LlmRequestType.CONTEXT`/`GENERATION` is reachable only through a compiled
  NVIDIA-only runtime; registered as a serving/lowering adapter, not a Python kernel package.
- **IPEX-LLM** (archived 2026-01-28) and **JetStream** (archived 2026-02-01) — replaced paths are
  Intel via OpenVINO / llama.cpp-SYCL / ZML-oneAPI and `tpu-inference` respectively.

## 7. Submodule tree we import (verified against each repository)

`KERNEL_SUBMODULES` in `standards/kernel_backends.py` declares, per package, which modules exist and
which standard stage each one actually implements. `resolve_stage_callable()` then imports the real
submodule and returns the library's own callable — no wrappers, no stubs.

`flash_attn` (Dao-AILab/flash-attention `main`, 2026-12-07):

| Submodule | Stage(s) | Why |
|---|---|---|
| `cute` | PREFILL, DECODE | CuTe-DSL kernels: `flash_fwd_sm100/sm120/sm90`, dedicated `flash_fwd_decode_sm100`, `paged_kv` |
| `flash_attn_interface` | PREFILL, DECODE | FA-2/FA-3 dispatch: `flash_attn_varlen_func`, `flash_attn_with_kvcache` |
| `flash_attn_triton` | PREFILL, DECODE | Triton attention fallback |
| `modules.mha` | PREFILL, DECODE | `MHA.forward` dispatches to the kernel per mode |
| `bert_padding` | **PREPROCESS, POSTPROCESS** | `unpad_input` packs ragged batches before the kernel; `pad_input` restores layout after |
| `modules.block`, `modules.embedding`, `modules.mlp` | — | model components, not stage APIs |
| `ops`, `ops.triton` | — | fused element-wise kernels (dense, layer_norm, rms_norm, activations) |
| `losses` | — | training-only |
| `models`, `layers`, `utils`, `flash_blocksparse_attention` | — | builders / helpers / block-sparse variant |

Because `bert_padding` is a real pre/postprocess API, `flash-attn` covers **4 of the 5** published
stages (`ETL` genuinely has no kernel equivalent — it is the `DataNode`/`dlt` plane).

Live check on this machine (`uv run --with torch --with einops`):

```
torch-sdpa PREFILL -> torch._C._nn.scaled_dot_product_attention      # real import, real callable
imported submodule -> torch.nn.functional
flash-attn/nvidia/ada-l4          -> not_installed: (requires a CUDA toolkit; published platforms …)
flash-attn/nvidia/blackwell-b200  -> not_installed
flash-attn-4/ada-l4               -> hardware_unsupported: requires sm_100+; target is sm_89
```

So the import path is real for packages this host can build, and refuses by name for those it cannot —
never silently substituting a stub.

## 8. Live validation on real silicon (2026-12-07)

Three separate executions, each driving **this repository's** `standards` layer against the real
library — no stubs.

### (a) Qovery BYOK GKE, NVIDIA L4 (`pareto-byok-l4`, `sm_89`) — the serving container

Executed inside the live Qovery Helm `vllm-stack` pod:

```
torch 2.14.0+cu130 | device "NVIDIA L4" | capability [8, 9] | SDPA on CUDA: ok
flash_attn   installed: FALSE        flashinfer installed: TRUE (0.7.3)   triton: TRUE
flashinfer BatchPrefillWithPagedKVCacheWrapper: exposed
flashinfer BatchDecodeWithPagedKVCacheWrapper:  exposed
```

Then the same pod, running our module (`kubectl cp src/paretoplanner`):

```
host_platform            linux_x86_64
rank(ada-l4)             [flash-attn, flashinfer, triton, torch-sdpa]
rank(blackwell-b200)     [flash-attn-4, flash-attn, flashinfer, triton, torch-sdpa]
load flashinfer          -> 0.7.3                     (real import, real package)
PREFILL callable         -> BatchPrefillWithPagedKVCacheWrapper
DECODE  callable         -> BatchDecodeWithPagedKVCacheWrapper
flash-attn               -> not_installed (source-only; no wheel for this image)
flash-attn-4             -> hardware_unsupported: requires sm_100+; target is sm_89
triton                   -> KeyError: declares no symbol for stage 'prefill' (a DSL, not a stage API)
ETL symbols declared     {}   (the non-ETL pipeline is what a GPU tier serves)
```

### (b) Modal H100 (`sm_90`) — FA-3, the generation L4 cannot reach

`tools/probe_flash_attn_stage.py` installs the **real** `flash_attn` wheel from the GitHub release
(PyPI has sdist only) and executes every non-ETL stage:

```
device                  NVIDIA H100 80GB HBM3     capability [9, 0]
declared_generation     fa3                        <- answers "does FA-3 work here?"
flash_attn_version      2.8.3.post2                (real wheel, real import)

PREFILL     callable -> flash_attn.flash_attn_interface.flash_attn_varlen_func
PREFILL     callable -> flash_attn.flash_attn_interface.flash_attn_func        (dense variant)
DECODE      callable -> flash_attn.flash_attn_interface.flash_attn_with_kvcache
PREPROCESS  callable -> flash_attn.bert_padding.unpad_input
POSTPROCESS callable -> flash_attn.bert_padding.pad_input

executed on H100:
  prefill dense   -> [1, 512, 8, 64]   finite
  prefill varlen  -> [512, 8, 64]      finite
  decode paged    -> [1, 1, 8, 64]     finite
  unpad           -> [400, 128]        (400 real tokens of 512)
  pad round-trip  -> [1, 512, 128]     EXACT
```

### (c) Why not Cloud Run

Cloud Run GPU offers only **L4** (`sm_89`), so it cannot exercise FA-3 either. Hopper needs either a
Modal/managed H100 or a GKE H100 node pool; the Modal path costs roughly `$0.60` for a ten-minute
session and the app is stopped immediately afterwards.

### What this establishes

| Claim | Evidence |
|---|---|
| The declared flash attention symbol names are the real ones | flashinfer prefill/decode wrappers exposed in the live pod; flash-attn callables bound by name |
| Hardware gating is real, not decorative | `flash-attn-4` refused on `sm_89` with a named reason; `kernel_generation_for` returns `fa2` on L4, `fa3` on H100, `fa4` on B200 |
| Import is genuinely opt-in and degrades cleanly | macOS dev loop and GPU-less CI import nothing; the L4 pod imports flashinfer for real |
| The non-ETL pipeline is fully covered | PREFILL, DECODE, PREPROCESS and POSTPROCESS all bound **and executed** on H100; ETL has no kernel backend by design |
