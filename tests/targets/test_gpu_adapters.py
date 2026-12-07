"""Tests for the full-stack GPU programming & multi-architecture adapter taxonomy."""

from __future__ import annotations

from paretoplanner.targets import (
    ALL_GPU_ADAPTERS,
    GpuStackTier,
    adapters_for_target,
    check_adapter_compatibility,
    stack_plan_for_target,
)


def test_every_vertical_tier_is_represented_and_cited():
    represented_tiers = {a.tier for a in ALL_GPU_ADAPTERS}
    assert represented_tiers == set(GpuStackTier)
    for adapter in ALL_GPU_ADAPTERS:
        assert adapter.reference_source, f"{adapter.key} must cite its upstream source"
        assert adapter.verification_tool, f"{adapter.key} must name its verification tool"


def test_cuda_sm_gating_separates_l4_h100_and_b200_low_level_adapters():
    # L4 (sm_89): supports PTX/SASS, CUTLASS, CUDA Graphs, Triton, ZML, EFA/NIXL — NOT TMA (sm_90+) or NVFP4 (sm_100+)
    l4_keys = {a.key for a in adapters_for_target("nvidia/ada-l4")}
    assert {
        "cuda-ptx-sass",
        "cuda-graphs-streams",
        "triton-dsl",
        "efa-rdma-nixl",
        "zml-mlir-pjrt",
    }.issubset(l4_keys)
    assert "hopper-tma-clusters" not in l4_keys
    assert "wafer-nvfp4-fused" not in l4_keys

    # H100 (sm_90): unlocks TMA / Thread Block Clusters, still rejects B200 NVFP4
    h100_tma = check_adapter_compatibility("nvidia/hopper-h100-sxm", "hopper-tma-clusters")
    assert h100_tma.compatible is True
    h100_nvfp4 = check_adapter_compatibility("nvidia/hopper-h100-sxm", "wafer-nvfp4-fused")
    assert h100_nvfp4.compatible is False
    assert "sm_100+" in h100_nvfp4.reason

    # B200 (sm_100): unlocks WaferBench NVFP4 fused kernels
    assert (
        check_adapter_compatibility("nvidia/blackwell-b200", "wafer-nvfp4-fused").compatible is True
    )


def test_cross_vendor_stack_plans_cover_amd_intel_apple_and_qualcomm():
    # AMD MI300X (ROCm): HIP/CK, RCCL/xGMI, Triton, ZML MLIR, vLLM/SGLang — never CUDA PTX
    amd_plan = stack_plan_for_target("amd/cdna3-mi300x")
    assert "rocm-hip-ck" in amd_plan[GpuStackTier.LOW_LEVEL_ISA]
    assert "rccl-xgmi" in amd_plan[GpuStackTier.INTERCONNECT_AND_COMM]
    assert "triton-dsl" in amd_plan[GpuStackTier.KERNEL_COMPILER_DSL]
    assert "zml-mlir-pjrt" in amd_plan[GpuStackTier.KERNEL_COMPILER_DSL]
    assert check_adapter_compatibility("amd/cdna3-mi300x", "cuda-ptx-sass").compatible is False

    # Intel Battlemage (OneAPI): ZML MLIR/PJRT + KV tiering
    intel_plan = stack_plan_for_target("intel/battlemage-b70")
    assert "zml-mlir-pjrt" in intel_plan[GpuStackTier.KERNEL_COMPILER_DSL]

    # Apple M4 Max (Metal): MSL/MLX + ZML Metal
    apple_plan = stack_plan_for_target("apple/m4-max")
    assert "metal-msl-mlx" in apple_plan[GpuStackTier.LOW_LEVEL_ISA]
    assert "zml-mlir-pjrt" in apple_plan[GpuStackTier.KERNEL_COMPILER_DSL]

    # Qualcomm Snapdragon 8 Gen 3 (NPU): QNN HTP/HVX + SOL roofline guard
    qcom_plan = stack_plan_for_target("qualcomm/snapdragon-8gen3-adreno-750")
    assert "qnn-htp-hvx" in qcom_plan[GpuStackTier.LOW_LEVEL_ISA]
    assert "sol-roofline-guard" in qcom_plan[GpuStackTier.VERIFICATION_AND_PROFILING]
