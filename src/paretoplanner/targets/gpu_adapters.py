"""Full-stack GPU Programming & Multi-Architecture Adapter Taxonomy.

Maps every vertical optimization lever — from low-level silicon programming
(PTX/SASS, TMA/WGMMA, CUTLASS/CuTe, HIP/Composable Kernel, MSL, QNN HTP) and
system fabrics (NVLink/NCCL, EFA/RDMA, NIXL, NVSHMEM, GPUDirect Storage) up to
cross-accelerator compilers (Triton, ZML MLIR/PJRT, FlashInfer) and serving
stacks (vLLM, SGLang, ZML/LLMD) — onto typed, ISA- and SM-gated adapters.

Grounded in three verified upstream references:
  * ``cfregly/ai-performance-engineering`` (O'Reilly Ch. 2-19: hardware,
    NCCL/NIXL/EFA, GPUDirect Storage, PTX/SASS, CUTLASS, TMA, CUDA Graphs,
    NVSHMEM, Triton, disaggregated P/D, KV cache tuning)
  * ``wafer-ai/kernel-arena`` & ``wafer-ai/gpu-perf-engineering-resources``
    (WaferBench NVFP4 on B200, KernelBench HIP on MI300X, FlashInfer,
    SOL-ExecBench, KernelGuard, batch-invariant deterministic kernels)
  * ``zml/zml`` (Zig + MLIR/StableHLO + PJRT single-codebase compilation across
    CUDA, ROCm, OneAPI, Metal, TPU, and AWS Neuron/Trainium)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

from paretoplanner.runtime.kv_cache import Provenance
from paretoplanner.targets.isa import ISA, ISATarget
from paretoplanner.targets.presets import get as get_target

AdapterPortKind = Literal[
    "kernel", "runtime", "serving", "cluster", "edge", "comm", "storage", "verify"
]


class GpuStackTier(StrEnum):
    """Vertical layers from silicon ISA up to serving & verification."""

    LOW_LEVEL_ISA = "low_level_isa"
    MEMORY_AND_IO = "memory_and_io"
    EXECUTION_AND_GRAPHS = "execution_and_graphs"
    INTERCONNECT_AND_COMM = "interconnect_and_comm"
    KERNEL_COMPILER_DSL = "kernel_compiler_dsl"
    SERVING_AND_DISAGGREGATION = "serving_and_disaggregation"
    VERIFICATION_AND_PROFILING = "verification_and_profiling"


@dataclass(frozen=True)
class GpuAdapterSpec:
    """Typed contract for one GPU/accelerator programming or runtime adapter."""

    key: str
    tier: GpuStackTier
    port_kind: AdapterPortKind
    supported_isas: tuple[ISA, ...]
    #: Provenance of the *declaration*. Typed as the trust lattice so a typo (`"bogus"`, `"measured "`) cannot
    #: be stored at all — an untyped string let one through, found by review. The default is the **weakest**
    #: tier an adapter can honestly carry: until a probe or a run proves otherwise, an adapter is a claim.
    status: Provenance = "arch_ready"
    #: Minimum CUDA SM capability ``(major, minor)`` when hardware-gated.
    min_compute_capability: tuple[int, int] | None = None
    #: Tunable parameters exposed to ParetoPlanner sweeps and config diffs.
    knobs: tuple[str, ...] = ()
    #: Fabric or storage prerequisites (e.g. ``nvlink``, ``efa``, ``rdma``, ``nvme``).
    requires_fabric: tuple[str, ...] = ()
    verification_tool: str = ""
    reference_source: str = ""
    notes: str = ""


@dataclass(frozen=True)
class AdapterCompatibility:
    """Result of checking whether ``adapter`` can run on ``target``."""

    compatible: bool
    reason: str
    target_key: str
    adapter_key: str


_ALL_GPU_ADAPTERS: tuple[GpuAdapterSpec, ...] = (
    # --- Tier 1: Low-Level ISA & Hardware Libraries ----------------------
    GpuAdapterSpec(
        key="cuda-ptx-sass",
        tier=GpuStackTier.LOW_LEVEL_ISA,
        port_kind="kernel",
        supported_isas=(ISA.CUDA,),
        min_compute_capability=(8, 0),
        knobs=("maxrregcount", "launch_bounds", "ptx_version", "vector_width"),
        verification_tool="ncu --set full + cuobjdump --dump-sass",
        reference_source="cfregly/ai-performance-engineering Ch.6-9 (inline PTX & SASS)",
        notes="Direct inline PTX, warp shuffles, register pressure & SASS inspection.",
    ),
    GpuAdapterSpec(
        key="cutlass-cute",
        tier=GpuStackTier.LOW_LEVEL_ISA,
        port_kind="kernel",
        supported_isas=(ISA.CUDA,),
        min_compute_capability=(8, 0),
        knobs=("tile_m", "tile_n", "tile_k", "epilogue_fusion", "swizzle"),
        verification_tool="ncu + torch.testing.assert_close",
        reference_source="cfregly Ch.9 + zml/llmd --backend=cute (sm>=8.0)",
        notes="Tensor Core micro-tiled GEMM & FlashAttention via CUTLASS/CuTe.",
    ),
    GpuAdapterSpec(
        key="hopper-tma-clusters",
        tier=GpuStackTier.LOW_LEVEL_ISA,
        port_kind="kernel",
        supported_isas=(ISA.CUDA,),
        min_compute_capability=(9, 0),
        knobs=("cluster_shape", "tma_stages", "warp_specialized_roles", "dsmem_bytes"),
        verification_tool="ncu (TMA pipe & cluster occupancy)",
        reference_source="cfregly Ch.8 & Ch.10 (TMA double-buffering, WGMMA, DSMEM clusters)",
        notes="Hopper/Blackwell async TMA loads, warp-specialized producer/consumer.",
    ),
    GpuAdapterSpec(
        key="wafer-nvfp4-fused",
        tier=GpuStackTier.LOW_LEVEL_ISA,
        port_kind="kernel",
        supported_isas=(ISA.CUDA,),
        min_compute_capability=(10, 0),
        knobs=("block_size_16", "e4m3_scales", "global_scale", "op_fusion"),
        verification_tool="FlashInfer 0.2.6 parity + SOL-ExecBench",
        reference_source="wafer-ai/kernel-arena (waferbench-nvfp4-b200)",
        notes="Blackwell fused Add+RMSNorm+NVFP4Quant and SiLU+Mul microscaled FP4.",
    ),
    GpuAdapterSpec(
        key="rocm-hip-ck",
        tier=GpuStackTier.LOW_LEVEL_ISA,
        port_kind="kernel",
        supported_isas=(ISA.ROCM,),
        knobs=("wavefront_size", "lds_pad", "mfma_layout", "ck_tile_config"),
        verification_tool="rocprof + Omniperf + torch.allclose(rtol=1e-3, atol=1e-3)",
        reference_source="wafer-ai/kernel-arena (kernelbench-hip-mi300x, ROCm 7.0)",
        notes="AMD CDNA3/4 HIP, Composable Kernel (CK), and hipBLASLt.",
    ),
    GpuAdapterSpec(
        key="metal-msl-mlx",
        tier=GpuStackTier.LOW_LEVEL_ISA,
        port_kind="edge",
        supported_isas=(ISA.METAL,),
        knobs=("threadgroup_memory", "simdgroup_matrix", "quant_bits", "group_size"),
        verification_tool="Xcode Metal System Trace + MLX parity",
        reference_source="Apple MLX + zml/zml platforms/metal",
        notes="Apple Silicon unified-memory Metal Shading Language & MLX kernels.",
    ),
    GpuAdapterSpec(
        key="qnn-htp-hvx",
        tier=GpuStackTier.LOW_LEVEL_ISA,
        port_kind="edge",
        supported_isas=(ISA.NPU,),
        knobs=("target_runtime", "htp_precision", "vtcm_mb", "graph_parts"),
        verification_tool="qai-hub Workbench ExecutionAudit (zero CPU fallback)",
        reference_source="Spec 03 (Qualcomm QAIRT/QNN DLC on Hexagon HTP)",
        notes="Qualcomm Snapdragon Hexagon NPU static-graph execution.",
    ),
    # --- Tier 2: Memory Hierarchy & Storage I/O --------------------------
    GpuAdapterSpec(
        key="gpudirect-storage",
        tier=GpuStackTier.MEMORY_AND_IO,
        port_kind="storage",
        supported_isas=(ISA.CUDA,),
        min_compute_capability=(8, 0),
        knobs=("io_queue_depth", "nvme_block_kb", "prefetch_workers"),
        requires_fabric=("nvme",),
        verification_tool="gdsio + nsys I/O overlap trace",
        reference_source="cfregly Ch.5 (GPUDirect Storage & DALI I/O overlap)",
        notes="Direct NVMe-to-VRAM DMA bypassing host CPU bounce buffers.",
    ),
    GpuAdapterSpec(
        key="kv-cache-tiering",
        tier=GpuStackTier.MEMORY_AND_IO,
        port_kind="runtime",
        supported_isas=(ISA.CUDA, ISA.ROCM, ISA.METAL, ISA.ONEAPI),
        knobs=("kv_cache_dtype", "block_size", "vram_budget_gb", "ram_offload_gb", "nvme_dir"),
        verification_tool="transfer_ms < prefill_saved_ms break-even gate",
        reference_source="cfregly Ch.18 + paretoplanner Spec 03/runtime KV tiering",
        notes="Hierarchical PagedAttention KV spillover: VRAM -> Host RAM -> NVMe.",
    ),
    # --- Tier 3: Execution & Zero-Overhead Launch ------------------------
    GpuAdapterSpec(
        key="cuda-graphs-streams",
        tier=GpuStackTier.EXECUTION_AND_GRAPHS,
        port_kind="runtime",
        supported_isas=(ISA.CUDA,),
        min_compute_capability=(8, 0),
        knobs=("capture_mode", "num_streams", "static_batch_buckets", "persistent_grid"),
        verification_tool="nsys launch-overhead delta (eager vs graph replay)",
        reference_source="cfregly Ch.11-12 (CUDA Streams, CUDA Graphs, persistent kernels)",
        notes="Eliminates Python/host kernel-launch overhead on small-batch decode (6.23x on L4).",
    ),
    GpuAdapterSpec(
        key="hip-graphs-streams",
        tier=GpuStackTier.EXECUTION_AND_GRAPHS,
        port_kind="runtime",
        supported_isas=(ISA.ROCM,),
        knobs=("hip_graph_capture", "num_streams", "static_batch_buckets"),
        verification_tool="rocprof launch-gap trace",
        reference_source="ROCm HIP Graph capture (AMD counterpart to cfregly Ch.11)",
        notes="Graph replay for AMD Instinct decode loops.",
    ),
    # --- Tier 4: Interconnect & Distributed Fabrics ----------------------
    GpuAdapterSpec(
        key="nccl-nvlink-sharp",
        tier=GpuStackTier.INTERCONNECT_AND_COMM,
        port_kind="comm",
        supported_isas=(ISA.CUDA,),
        min_compute_capability=(8, 0),
        knobs=("tp_degree", "ep_degree", "nccl_algo", "sharp_enable", "comm_overlap"),
        requires_fabric=("nvlink",),
        verification_tool="nccl-tests + nvidia-smi topo -m",
        reference_source="cfregly Ch.2 & Ch.4 (NVLink/NVSwitch, NCCL topology, SHARP)",
        notes="Intra-node NVLink & inter-node InfiniBand/SHARP collective comms.",
    ),
    GpuAdapterSpec(
        key="efa-rdma-nixl",
        tier=GpuStackTier.INTERCONNECT_AND_COMM,
        port_kind="comm",
        supported_isas=(ISA.CUDA, ISA.ROCM),
        knobs=("transport", "efa_interfaces", "rdma_qp_count", "kv_chunk_mb"),
        requires_fabric=("efa", "rdma"),
        verification_tool="NIXL KV transfer GB/s + EFA DRA topology check",
        reference_source="cfregly Ch.4 & Ch.17 (NIXL KV transfer + AWS EFA/RDMA)",
        notes="Zero-copy RDMA/EFA KV-cache transfer for disaggregated Prefill->Decode.",
    ),
    GpuAdapterSpec(
        key="nvshmem-device-comm",
        tier=GpuStackTier.INTERCONNECT_AND_COMM,
        port_kind="comm",
        supported_isas=(ISA.CUDA,),
        min_compute_capability=(8, 0),
        knobs=("symmetric_heap_gb", "all_to_all_dispatch", "moe_ep_degree"),
        requires_fabric=("nvlink",),
        verification_tool="nvshmem perf + MoE all-to-all tail latency",
        reference_source="cfregly Ch.12 & Ch.15 (NVSHMEM device-initiated MoE comms)",
        notes="Device-side multi-GPU orchestration without host CPU sync barriers.",
    ),
    GpuAdapterSpec(
        key="rccl-xgmi",
        tier=GpuStackTier.INTERCONNECT_AND_COMM,
        port_kind="comm",
        supported_isas=(ISA.ROCM,),
        knobs=("tp_degree", "ep_degree", "rccl_net_gdr_level"),
        requires_fabric=("xgmi",),
        verification_tool="rccl-tests + rocm-smi --showtopo",
        reference_source="AMD Instinct MI300X/MI355X xGMI + RCCL fabric",
        notes="High-bandwidth AMD intra-node xGMI & RoCEv2 collectives.",
    ),
    # --- Tier 5: Cross-Architecture Kernel Compilers & DSLs --------------
    GpuAdapterSpec(
        key="triton-dsl",
        tier=GpuStackTier.KERNEL_COMPILER_DSL,
        port_kind="kernel",
        supported_isas=(ISA.CUDA, ISA.ROCM),
        knobs=("BLOCK_SIZE", "num_warps", "num_stages", "TRITON_INTERPRET"),
        verification_tool="TTIR/PTX zero-spill audit + triton.testing.do_bench",
        reference_source="cfregly Ch.14 + wafer-ai + zml/zml (Triton NVFP4 MoE on ROCm)",
        notes="Portable Python-to-PTX/AMDGPU kernel compiler (RMSNorm, FlashAttn, Mamba-3).",
    ),
    GpuAdapterSpec(
        key="torch-compile-inductor",
        tier=GpuStackTier.KERNEL_COMPILER_DSL,
        port_kind="runtime",
        supported_isas=(ISA.CUDA, ISA.ROCM, ISA.AVX, ISA.NEON),
        knobs=("mode", "fullgraph", "dynamic", "cudagraphs"),
        verification_tool="PyTorch Profiler + eager parity check",
        reference_source="cfregly Ch.13-14 (torch.compile + Inductor Triton codegen)",
        notes="Automatic vertical fusion + CUDA Graph capture (measured 6.23x on L4).",
    ),
    GpuAdapterSpec(
        key="flashinfer-kernels",
        tier=GpuStackTier.KERNEL_COMPILER_DSL,
        port_kind="kernel",
        supported_isas=(ISA.CUDA,),
        min_compute_capability=(8, 0),
        knobs=("page_size", "kv_layout", "fp8_kv", "mla_enabled"),
        verification_tool="FlashInfer-Bench + vLLM/SGLang trace replay",
        reference_source="wafer-ai/gpu-perf-engineering-resources (FlashInfer-Bench)",
        notes="Production paged-attention, MLA, and FP4/FP8 decode kernels.",
    ),
    GpuAdapterSpec(
        key="zml-mlir-pjrt",
        tier=GpuStackTier.KERNEL_COMPILER_DSL,
        port_kind="runtime",
        supported_isas=(ISA.CUDA, ISA.ROCM, ISA.ONEAPI, ISA.METAL, ISA.AVX, ISA.NEON),
        knobs=("zml_platform_flag", "attention_backend", "sharding_mesh", "dma_chunk_size"),
        verification_tool="bazel test + PJRT cross-ISA numerical parity",
        reference_source="zml/zml (Zig + MLIR/StableHLO + PJRT: CUDA/ROCm/OneAPI/Metal/TPU/Neuron)",
        notes="Single-codebase AOT MLIR compilation decoupling models from vendor lock-in.",
    ),
    # --- Tier 6: Serving & Disaggregated Inference -----------------------
    GpuAdapterSpec(
        key="vllm-serving",
        tier=GpuStackTier.SERVING_AND_DISAGGREGATION,
        port_kind="serving",
        supported_isas=(ISA.CUDA, ISA.ROCM, ISA.AVX, ISA.NEON),
        knobs=("max_num_seqs", "gpu_memory_utilization", "enable_prefix_caching", "kv_cache_dtype"),
        verification_tool="OpenAI bench client (TTFT/ITL p50/p95/p99)",
        reference_source="cfregly Ch.16-18 + paretoplanner serving/VllmServingAdapter",
        notes="Continuous batching, PagedAttention, chunked prefill, FP8/INT4.",
    ),
    GpuAdapterSpec(
        key="sglang-radix",
        tier=GpuStackTier.SERVING_AND_DISAGGREGATION,
        port_kind="serving",
        supported_isas=(ISA.CUDA, ISA.ROCM),
        knobs=("radix_cache", "chunked_prefill_size", "grammar_backend", "speculative_algo"),
        verification_tool="Multi-turn agent prefix-hit + grammar-valid-rate gate",
        reference_source="cfregly Ch.16 + wafer-ai resources (SGLang RadixAttention)",
        notes="RadixAttention prefix reuse & compressed FSM structured decoding.",
    ),
    GpuAdapterSpec(
        key="disaggregated-pd-pool",
        tier=GpuStackTier.SERVING_AND_DISAGGREGATION,
        port_kind="serving",
        supported_isas=(ISA.CUDA, ISA.ROCM),
        knobs=("prefill_pool_gpu", "decode_pool_gpu", "kv_transfer_backend", "slo_ttft_ms"),
        requires_fabric=("rdma",),
        verification_tool="TTFT vs ITL interference isolation sweep",
        reference_source="cfregly Ch.15 & Ch.17 (Disaggregated Prefill/Decode + Dynamo/NIXL)",
        notes="Separates compute-bound Prefill (H100/B200) from memory-bound Decode (L4/MI300X).",
    ),
    # --- Tier 7: Verification, Roofline & Anti-Reward-Hack Gates ---------
    GpuAdapterSpec(
        key="sol-roofline-guard",
        tier=GpuStackTier.VERIFICATION_AND_PROFILING,
        port_kind="verify",
        supported_isas=(ISA.CUDA, ISA.ROCM, ISA.ONEAPI, ISA.METAL, ISA.NPU, ISA.AVX, ISA.NEON),
        knobs=("dram_roofline_pct_floor", "max_register_spills", "batch_invariant_check"),
        verification_tool="SOL-ExecBench + KernelGuard static/physics floor",
        reference_source="wafer-ai resources (SOL-ExecBench, KernelGuard, batch-invariant LLM)",
        notes="Rejects impossible >100% speed-of-light claims, register spills, and batch drift.",
    ),
)

GPU_ADAPTERS: Mapping[str, GpuAdapterSpec] = MappingProxyType({a.key: a for a in _ALL_GPU_ADAPTERS})
ALL_GPU_ADAPTERS: tuple[GpuAdapterSpec, ...] = _ALL_GPU_ADAPTERS


def get_gpu_adapter(key: str) -> GpuAdapterSpec:
    try:
        return GPU_ADAPTERS[key]
    except KeyError as exc:
        raise KeyError(f"unknown GPU adapter {key!r}; registered: {sorted(GPU_ADAPTERS)}") from exc


def check_adapter_compatibility(
    target: str | ISATarget,
    adapter: str | GpuAdapterSpec,
) -> AdapterCompatibility:
    """Verify whether ``adapter`` is physically supported on ``target``."""
    resolved_target = get_target(target) if isinstance(target, str) else target
    resolved_adapter = get_gpu_adapter(adapter) if isinstance(adapter, str) else adapter

    if resolved_target.isa not in resolved_adapter.supported_isas:
        allowed = ", ".join(isa.value for isa in resolved_adapter.supported_isas)
        return AdapterCompatibility(
            compatible=False,
            reason=(
                f"adapter {resolved_adapter.key!r} requires ISA in ({allowed}), "
                f"but {resolved_target.key!r} is {resolved_target.isa.value}"
            ),
            target_key=resolved_target.key,
            adapter_key=resolved_adapter.key,
        )

    if (
        resolved_target.isa is ISA.CUDA
        and resolved_adapter.min_compute_capability is not None
        and resolved_target.compute_capability is not None
        and resolved_target.compute_capability < resolved_adapter.min_compute_capability
    ):
        cc = resolved_target.compute_capability
        req = resolved_adapter.min_compute_capability
        return AdapterCompatibility(
            compatible=False,
            reason=(
                f"adapter {resolved_adapter.key!r} requires CUDA sm_{req[0]}{req[1]}+, "
                f"but {resolved_target.key!r} is sm_{cc[0]}{cc[1]}"
            ),
            target_key=resolved_target.key,
            adapter_key=resolved_adapter.key,
        )

    return AdapterCompatibility(
        compatible=True,
        reason="ok",
        target_key=resolved_target.key,
        adapter_key=resolved_adapter.key,
    )


def adapters_for_target(
    target: str | ISATarget,
    *,
    tier: GpuStackTier | None = None,
) -> tuple[GpuAdapterSpec, ...]:
    """All GPU programming & runtime adapters compatible with ``target``."""
    resolved_target = get_target(target) if isinstance(target, str) else target
    out: list[GpuAdapterSpec] = []
    for adapter in ALL_GPU_ADAPTERS:
        if tier is not None and adapter.tier is not tier:
            continue
        if check_adapter_compatibility(resolved_target, adapter).compatible:
            out.append(adapter)
    return tuple(out)


def stack_plan_for_target(target: str | ISATarget) -> dict[GpuStackTier, tuple[str, ...]]:
    """Build the full vertical programming stack (L0 ISA -> Verification) for one chip."""
    resolved_target = get_target(target) if isinstance(target, str) else target
    plan: dict[GpuStackTier, tuple[str, ...]] = {}
    for tier in GpuStackTier:
        keys = tuple(a.key for a in adapters_for_target(resolved_target, tier=tier))
        if keys:
            plan[tier] = keys
    return plan


__all__ = [
    "ALL_GPU_ADAPTERS",
    "AdapterCompatibility",
    "AdapterPortKind",
    "GPU_ADAPTERS",
    "GpuAdapterSpec",
    "GpuStackTier",
    "adapters_for_target",
    "check_adapter_compatibility",
    "get_gpu_adapter",
    "stack_plan_for_target",
]
