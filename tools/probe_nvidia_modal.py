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
            y = torch.randn((64, 64), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn).t()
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
        "vram_gb": round(float(props.total_memory) / (1024**3), 2),
        "fp16_ok": fp16_ok,
        "bf16_ok": bf16_ok,
        "fp8_native": fp8_native,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or ""),
    }


@app.local_entrypoint()
def main() -> None:
    result = probe_cuda_device.remote()
    print("PROBE_JSON:" + json.dumps(result))
