"""Modal NVIDIA L4 fused-vs-eager benchmark for the Edge-to-Cloud pairing study.

Runs the exact same 2-layer small transformer decode block (RMSNorm + MHA +
SwiGLU MLP, d_model=512, n_heads=8) that we profile on a real Qualcomm
Snapdragon phone via AI Hub Workbench, comparing:
  1. Eager PyTorch FP16 on NVIDIA L4
  2. Fused ``torch.compile(mode="reduce-overhead")`` (Triton fusion + CUDA Graphs) on L4

Usage::

    modal run tools/probe_l4_fused_modal.py
"""

from __future__ import annotations

import json
import os

import modal

GPU_SPEC = os.environ.get("PARETO_MODAL_GPU", "L4")

app = modal.App("paretoplanner-l4-fused-bench")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch>=2.5")


@app.function(gpu=GPU_SPEC, image=image, timeout=300)
def benchmark_l4_fused(d_model: int = 512, n_heads: int = 8, n_layers: int = 2) -> dict:
    import math
    import statistics

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            var = x.pow(2).mean(dim=-1, keepdim=True)
            return x * torch.rsqrt(var + self.eps) * self.weight

    class TinyDecodeBlock(nn.Module):
        def __init__(self, dim: int, heads: int) -> None:
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.norm1 = RMSNorm(dim)
            self.qkv = nn.Linear(dim, dim * 3, bias=False)
            self.proj = nn.Linear(dim, dim, bias=False)
            self.norm2 = RMSNorm(dim)
            self.w1 = nn.Linear(dim, dim * 2, bias=False)
            self.w2 = nn.Linear(dim, dim * 2, bias=False)
            self.w3 = nn.Linear(dim * 2, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            h = self.norm1(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(b, s, self.heads, self.head_dim).transpose(1, 2)
            k = k.view(b, s, self.heads, self.head_dim).transpose(1, 2)
            v = v.view(b, s, self.heads, self.head_dim).transpose(1, 2)
            attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn = torch.softmax(attn, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, s, d)
            x = x + self.proj(out)
            h2 = self.norm2(x)
            x = x + self.w3(F.silu(self.w1(h2)) * self.w2(h2))
            return x

    class TinyEdgeLLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList(
                [TinyDecodeBlock(d_model, n_heads) for _ in range(n_layers)]
            )
            self.norm = RMSNorm(d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return self.norm(x)

    torch.manual_seed(0)
    props = torch.cuda.get_device_properties(0)
    model = TinyEdgeLLM().to(device="cuda", dtype=torch.float16).eval()
    x = torch.randn((1, 16, d_model), device="cuda", dtype=torch.float16)

    def _measure(fn, warmup: int = 20, iters: int = 80) -> tuple[float, float]:
        with torch.no_grad():
            for _ in range(warmup):
                _ = fn(x)
            torch.cuda.synchronize()
            times_ms: list[float] = []
            for _ in range(iters):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _ = fn(x)
                end.record()
                torch.cuda.synchronize()
                times_ms.append(float(start.elapsed_time(end)))
        times_ms.sort()
        p50 = statistics.median(times_ms)
        p95 = times_ms[int(math.ceil(0.95 * len(times_ms))) - 1]
        return round(p50, 4), round(p95, 4)

    torch.cuda.reset_peak_memory_stats()
    eager_p50, eager_p95 = _measure(model)
    eager_peak_mb = round(float(torch.cuda.max_memory_allocated()) / (1024**2), 2)

    compiled = torch.compile(model, mode="reduce-overhead")
    torch.cuda.reset_peak_memory_stats()
    fused_p50, fused_p95 = _measure(compiled)
    fused_peak_mb = round(float(torch.cuda.max_memory_allocated()) / (1024**2), 2)

    # Parity check between eager and fused outputs.
    with torch.no_grad():
        ref = model(x)
        cand = compiled(x)
        max_abs_err = float((ref - cand).abs().max().item())

    return {
        "device_name": str(props.name),
        "compute_capability": [int(props.major), int(props.minor)],
        "vram_gb": round(float(props.total_memory) / (1024**3), 2),
        "shape": [1, 16, d_model],
        "eager_p50_ms": eager_p50,
        "eager_p95_ms": eager_p95,
        "fused_p50_ms": fused_p50,
        "fused_p95_ms": fused_p95,
        "fusion_speedup": round(eager_p50 / fused_p50, 2) if fused_p50 > 0 else 0.0,
        "eager_peak_mb": eager_peak_mb,
        "fused_peak_mb": fused_peak_mb,
        "max_abs_err": round(max_abs_err, 6),
        "n_samples": 80,
    }


@app.local_entrypoint()
def main() -> None:
    res = benchmark_l4_fused.remote()
    print("L4_FUSED_JSON:" + json.dumps(res))
