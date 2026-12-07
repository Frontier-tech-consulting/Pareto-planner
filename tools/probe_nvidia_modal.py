"""Minimal Modal probe: verify targets/backends.py claims against real NVIDIA silicon.

Runs on Modal's free-tier NVIDIA L4 by default (override with ``PARETO_MODAL_GPU``).
Emits one JSON object on stdout containing the real CUDA device name, compute
capability ``[major, minor]``, VRAM (GB), and fp16/bf16/fp8 execution checks so
``tests/test_backends.py`` can assert that ``resolve(target, backend, quant)``
agrees with the actual hardware.

Usage::

    modal run tools/probe_nvidia_modal.py
    PARETO_MODAL_GPU=A100-40GB modal run tools/probe_nvidia_modal.py
"""

from __future__ import annotations

import json
import os
import time

import modal

GPU_SPEC = os.environ.get("PARETO_MODAL_GPU", "L4")

app = modal.App("paretoplanner-backend-probe")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch>=2.5")


@app.function(gpu=GPU_SPEC, image=image, timeout=180)
def probe_cuda_device() -> dict:
    import torch

    assert torch.cuda.is_available(), "CUDA not available inside Modal GPU container"
    props = torch.cuda.get_device_properties(0)
    cc = [int(props.major), int(props.minor)]

    # Verify real tensor ops on the card (not just metadata).
    a_fp16 = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    fp16_ok = bool(torch.isfinite(a_fp16 @ a_fp16).all().item())

    bf16_ok = False
    try:
        a_bf16 = torch.randn((64, 64), device="cuda", dtype=torch.bfloat16)
        bf16_ok = bool(torch.isfinite(a_bf16 @ a_bf16).all().item())
    except Exception:
        bf16_ok = False

    # Native FP8 scaled matmul requires SM >= 8.9 (Ada/Hopper/Blackwell).
    fp8_native = False
    if tuple(cc) >= (8, 9) and hasattr(torch, "float8_e4m3fn"):
        try:
            x = torch.randn((64, 64), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
            y = (
                torch.randn((64, 64), device="cuda", dtype=torch.float16)
                .to(torch.float8_e4m3fn)
                .t()
            )
            scale = torch.tensor(1.0, device="cuda", dtype=torch.float32)
            out = torch._scaled_mm(x, y, scale_a=scale, scale_b=scale, out_dtype=torch.float16)
            fp8_native = bool(torch.isfinite(out).all().item())
        except Exception:
            fp8_native = False

    return {
        "vendor": "nvidia",
        "isa": "cuda",
        "device_name": str(props.name),
        "compute_capability": cc,
        # SI gigabytes (1 GB = 1e9 B), matching the repository's unit rule and the target presets.
        "vram_gb": round(float(props.total_memory) / 1e9, 2),
        "mem_bandwidth_gbs": _measured_bandwidth_gbs(),
        "host_ram_bandwidth_gbs": _host_ram_bandwidth_gbs(),
        "fp16_ok": fp16_ok,
        "bf16_ok": bf16_ok,
        "fp8_native": fp8_native,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or ""),
    }


def _measured_bandwidth_gbs() -> float:
    """Measured device-memory bandwidth from a large D2D copy (read + write).

    A copy moves ``2 bytes/element`` twice (read + write), so bytes = ``n * 2 * 2``. This is a
    *measured* number, distinct from the datasheet ``mem_bandwidth_gbs`` the target preset carries.
    """
    import torch

    n = 256 * 1024 * 1024  # fp16 elements -> 512 MB per tensor
    src = torch.empty(n, device="cuda", dtype=torch.float16)
    dst = torch.empty_like(src)
    torch.cuda.synchronize()
    for _ in range(3):
        dst.copy_(src)
    torch.cuda.synchronize()
    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        dst.copy_(src)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return round((n * 2 * 2 * reps) / dt / 1e9, 1)


def _host_ram_bandwidth_gbs() -> float:
    """Measured host (CPU) memory bandwidth — the VRAM→host-RAM spill link's compute side.

    A CPU tensor copy moves ``4 bytes/element`` twice (read + write). This is the bandwidth a
    device→host KV offload contends with; it is *measured*, not the datasheet PCIe figure.
    """
    import torch

    n = 128 * 1024 * 1024  # fp32 elements -> 512 MB per tensor
    a = torch.ones(n, dtype=torch.float32)
    b = torch.empty_like(a)
    for _ in range(2):
        b.copy_(a)
    reps = 10
    t0 = time.perf_counter()
    for _ in range(reps):
        b.copy_(a)
    dt = time.perf_counter() - t0
    return round((n * 4 * 2 * reps) / dt / 1e9, 1)


@app.local_entrypoint()
def main() -> None:
    result = probe_cuda_device.remote()
    print("PROBE_JSON:" + json.dumps(result))
