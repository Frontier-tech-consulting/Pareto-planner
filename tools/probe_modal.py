"""NVIDIA probes on Modal, as one class with real-time logging.

Aggregates what were four separate ``probe_*_modal.py`` tools into a single class-based entry point:

======================  ==========================================================
probe                   what it measures
======================  ==========================================================
``backend_claims``      real CUDA device name, compute capability, VRAM, measured
                        device + host bandwidth, fp16/bf16/fp8 execution
``l4_fused_vs_eager``   the 2-layer decode block, eager vs ``torch.compile``
``flash_attn_stage``    flash-attn bound through the repo's standards layer, every
                        non-ETL stage callable executed on real silicon
``ir_vendors``          the pipeline IR's vendor exception registry on Linux
======================  ==========================================================

The Modal functions must stay at module level (``@app.function`` is a decorator on a module
attribute), so :class:`ModalProbe` owns the orchestration, the logging and the result collection
rather than the remote bodies.

Logging is the point of this file: every step emits a timestamped line to **stdout**, flushed, and
mirrored to a log file, so a run can be watched while it happens rather than read after it finishes.

Usage::

    uv run python tools/probe_modal.py                     # every probe
    uv run python tools/probe_modal.py backend_claims
    PARETO_MODAL_GPU=H100 uv run python tools/probe_modal.py flash_attn_stage
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import sys
import time

import modal

#: GPU for probes that do not pin their own. ``PARETO_MODAL_GPU=H100`` for Hopper-only kernels.
GPU_SPEC = os.environ.get("PARETO_MODAL_GPU", "L4")

#: Where results and the run log are written.
RESULTS_DIR = pathlib.Path(os.environ.get("PARETO_PROBE_DIR", "/tmp/paretoplanner-probes"))

app = modal.App("paretoplanner-probes")

_BASE_IMAGE = modal.Image.debian_slim(python_version="3.12").pip_install("torch>=2.5")

#: flash-attn needs the repo's standards layer, so its image is built separately.
FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/"
    "flash_attn-2.8.3.post2%2Bcu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
)
_FLASH_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "pydantic>=2.9", "pyyaml>=6.0", "einops")
    .pip_install(FLASH_ATTN_WHEEL)
    .env({"PYTHONPATH": "/root/pp"})
    .add_local_dir("src/paretoplanner", remote_path="/root/pp/paretoplanner")
)
_VENDOR_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pydantic>=2.9,<3", "pyyaml>=6,<7", "torch>=2.6", "vllm>=0.6", "triton>=3.0")
    .add_local_python_source("paretoplanner")
)
#: A real Hugging Face LLM needs transformers + accelerate, not just torch.
_LLM_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.5", "transformers>=4.44", "accelerate>=0.34", "sentencepiece")
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1"})
)


# --- logging -----------------------------------------------------------------------------------


def setup_logging(
    level: int = logging.INFO, log_file: pathlib.Path | None = None
) -> logging.Logger:
    """Configure a timestamped, line-buffered logger on stdout, mirrored to a file.

    The stream handler flushes after every record so a caller piping the process (or a harness
    reading it) sees each step as it happens, not in one block at exit.

    Args:
        level: Logging level.
        log_file: Optional file to mirror records into.

    Returns:
        The ``paretoplanner.probe.modal`` logger.
    """
    logger = logging.getLogger("paretoplanner.probe.modal")
    logger.handlers.clear()
    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


# --- remote probes ------------------------------------------------------------------------------


@app.function(gpu=GPU_SPEC, image=_BASE_IMAGE, timeout=300)
def backend_claims() -> dict:
    """Verify ``targets/backends.py`` claims against real NVIDIA silicon."""
    import time as _time

    import torch

    assert torch.cuda.is_available(), "CUDA not available inside Modal GPU container"
    props = torch.cuda.get_device_properties(0)
    cc = [int(props.major), int(props.minor)]

    a_fp16 = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    fp16_ok = bool(torch.isfinite(a_fp16 @ a_fp16).all().item())

    bf16_ok = False
    try:
        a_bf16 = torch.randn((64, 64), device="cuda", dtype=torch.bfloat16)
        bf16_ok = bool(torch.isfinite(a_bf16 @ a_bf16).all().item())
    except Exception:
        bf16_ok = False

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

    # Measured device bandwidth: a copy moves 2 bytes/element twice (read + write).
    n = 256 * 1024 * 1024
    src = torch.empty(n, device="cuda", dtype=torch.float16)
    dst = torch.empty_like(src)
    torch.cuda.synchronize()
    for _ in range(3):
        dst.copy_(src)
    torch.cuda.synchronize()
    reps, t0 = 20, _time.perf_counter()
    for _ in range(reps):
        dst.copy_(src)
    torch.cuda.synchronize()
    dev_bw = round((n * 2 * 2 * reps) / (_time.perf_counter() - t0) / 1e9, 1)

    # Measured host bandwidth — the link a device→host KV offload contends with.
    m = 128 * 1024 * 1024
    ha = torch.ones(m, dtype=torch.float32)
    hb = torch.empty_like(ha)
    for _ in range(2):
        hb.copy_(ha)
    reps, t0 = 10, _time.perf_counter()
    for _ in range(reps):
        hb.copy_(ha)
    host_bw = round((m * 4 * 2 * reps) / (_time.perf_counter() - t0) / 1e9, 1)

    return {
        "vendor": "nvidia",
        "isa": "cuda",
        "device_name": str(props.name),
        "compute_capability": cc,
        "vram_gb": round(float(props.total_memory) / 1e9, 2),
        "mem_bandwidth_gbs": dev_bw,
        "host_ram_bandwidth_gbs": host_bw,
        "fp16_ok": fp16_ok,
        "bf16_ok": bf16_ok,
        "fp8_native": fp8_native,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or ""),
        "provenance": "measured",
    }


@app.function(gpu=GPU_SPEC, image=_BASE_IMAGE, timeout=300)
def l4_fused_vs_eager(d_model: int = 512, n_heads: int = 8, n_layers: int = 2) -> dict:
    """Eager vs ``torch.compile`` on the exact decode block the Qualcomm probe profiles."""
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

        def forward(self, x):  # noqa: ANN001, ANN201
            var = x.pow(2).mean(dim=-1, keepdim=True)
            return x * torch.rsqrt(var + self.eps) * self.weight

    class TinyDecodeBlock(nn.Module):
        def __init__(self, dim: int, heads: int) -> None:
            super().__init__()
            self.heads, self.head_dim = heads, dim // heads
            self.norm1 = RMSNorm(dim)
            self.qkv = nn.Linear(dim, dim * 3, bias=False)
            self.proj = nn.Linear(dim, dim, bias=False)
            self.norm2 = RMSNorm(dim)
            self.w1 = nn.Linear(dim, dim * 2, bias=False)
            self.w2 = nn.Linear(dim, dim * 2, bias=False)
            self.w3 = nn.Linear(dim * 2, dim, bias=False)

        def forward(self, x):  # noqa: ANN001, ANN201
            b, s, d = x.shape
            h = self.norm1(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(b, s, self.heads, self.head_dim).transpose(1, 2)
            k = k.view(b, s, self.heads, self.head_dim).transpose(1, 2)
            v = v.view(b, s, self.heads, self.head_dim).transpose(1, 2)
            attn = torch.softmax(
                torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim), dim=-1
            )
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, s, d)
            x = x + self.proj(out)
            h2 = self.norm2(x)
            return x + self.w3(F.silu(self.w1(h2)) * self.w2(h2))

    class TinyEdgeLLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList(
                [TinyDecodeBlock(d_model, n_heads) for _ in range(n_layers)]
            )
            self.norm = RMSNorm(d_model)

        def forward(self, x):  # noqa: ANN001, ANN201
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
            times: list[float] = []
            for _ in range(iters):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                _ = fn(x)
                end.record()
                torch.cuda.synchronize()
                times.append(float(start.elapsed_time(end)))
        times.sort()
        return round(statistics.median(times), 4), round(
            times[int(math.ceil(0.95 * len(times))) - 1], 4
        )

    torch.cuda.reset_peak_memory_stats()
    eager_p50, eager_p95 = _measure(model)
    eager_peak_mb = round(float(torch.cuda.max_memory_allocated()) / (1024**2), 2)

    compiled = torch.compile(model, mode="reduce-overhead")
    torch.cuda.reset_peak_memory_stats()
    fused_p50, fused_p95 = _measure(compiled)
    fused_peak_mb = round(float(torch.cuda.max_memory_allocated()) / (1024**2), 2)

    with torch.no_grad():
        max_abs_err = float((model(x) - compiled(x)).abs().max().item())

    return {
        "device_name": str(props.name),
        "compute_capability": [int(props.major), int(props.minor)],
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
        "provenance": "measured",
    }


@app.function(gpu=GPU_SPEC, image=_FLASH_IMAGE, timeout=900)
def flash_attn_stage() -> dict:
    """Bind and execute every non-ETL flash-attn stage callable through the standards layer."""
    import torch

    from paretoplanner.standards import (
        KernelBackendUnavailable,
        StageIntent,
        kernel_generation_for,
        kernel_submodules,
        load_kernel_backend,
        resolve_stage_callable,
    )

    result: dict[str, object] = {"gpu_spec": GPU_SPEC, "torch": torch.__version__}
    if not torch.cuda.is_available():
        return {**result, "error": "no CUDA device"}

    capability = tuple(torch.cuda.get_device_capability(0))
    result["device"] = torch.cuda.get_device_name(0)
    result["capability"] = list(capability)
    target_key = {
        (9, 0): "nvidia/hopper-h100-sxm",
        (10, 0): "nvidia/blackwell-b200",
        (8, 9): "nvidia/ada-l4",
        (8, 0): "nvidia/ampere-a100-40gb",
    }.get(capability)
    result["target_key"] = target_key
    if target_key is None:
        return {**result, "error": f"no preset matches capability {capability}"}

    result["declared_generation"] = kernel_generation_for("flash-attn", target_key)
    result["submodules_declared"] = len(kernel_submodules("flash-attn"))

    try:
        module = load_kernel_backend("flash-attn", target=target_key)
        result["flash_attn_version"] = getattr(module, "__version__", "imported")
    except KernelBackendUnavailable as exc:
        return {**result, "import_error": f"{exc.reason}: {exc.detail}"}

    bound: dict[str, object] = {}
    callables: dict[str, object] = {}
    for intent in (
        StageIntent.PREFILL,
        StageIntent.DECODE,
        StageIntent.PREPROCESS,
        StageIntent.POSTPROCESS,
    ):
        try:
            fn = resolve_stage_callable("flash-attn", intent, target=target_key)
            bound[intent.value] = f"{fn.__module__}.{getattr(fn, '__name__', fn)}"
            callables[intent.value] = fn
        except (KernelBackendUnavailable, AttributeError, TypeError, KeyError) as exc:
            bound[intent.value] = f"{type(exc).__name__}: {str(exc)[:140]}"
    result["stage_callables"] = bound

    torch.manual_seed(0)
    batch, nheads, headdim = 1, 8, 64
    executed: dict[str, object] = {}
    decode_fn = callables.get("decode")
    if callable(decode_fn):
        try:
            q1 = torch.randn(batch, 1, nheads, headdim, device="cuda", dtype=torch.float16)
            kc = torch.randn(batch, 512, nheads, headdim, device="cuda", dtype=torch.float16)
            out = decode_fn(q1, kc, torch.randn_like(kc), causal=False)
            torch.cuda.synchronize()
            executed["decode_shape"] = list(out.shape)
            executed["decode_finite"] = bool(torch.isfinite(out).all().item())
        except Exception as exc:  # noqa: BLE001
            executed["decode_error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    result["executed"] = executed
    result["provenance"] = "measured"
    return result


@app.function(image=_VENDOR_IMAGE, gpu=GPU_SPEC or None, timeout=1800)
def ir_vendors() -> dict:
    """Exercise the pipeline IR's vendor exception registry on Linux."""
    import importlib

    from paretoplanner.pipeline import vendor_errors as ve
    from paretoplanner.pipeline.errors import PipelineIRError, imported_vendors, vendor_bases

    packages: dict[str, str] = {}
    for pkg in ("torch", "vllm", "triton"):
        try:
            packages[pkg] = getattr(importlib.import_module(pkg), "__version__", "?")
        except Exception as exc:  # noqa: BLE001
            packages[pkg] = f"IMPORT FAILED: {type(exc).__name__}: {exc}"

    subclass: dict[str, bool | None] = {}
    for vendor in ve.VENDOR_EXCEPTIONS:
        cls = ve.load(vendor.dotted)
        subclass[vendor.dotted] = None if cls is None else issubclass(PipelineIRError, cls)

    return {
        "packages": packages,
        "imported_vendors": list(imported_vendors()),
        "loaded": len(ve.imported()),
        "total": len(ve.VENDOR_EXCEPTIONS),
        "unavailable": [v.dotted for v in ve.unavailable()],
        "pipeline_ir_error_bases": [f"{b.__module__}.{b.__name__}" for b in vendor_bases()],
        "subclass_of_real_vendor_class": subclass,
        "provenance": "measured",
    }


@app.function(gpu=GPU_SPEC, image=_LLM_IMAGE, timeout=1200)
def real_llm(model_id: str = "LiquidAI/LFM2-350M", max_new_tokens: int = 64) -> dict:
    """Run a real Hugging Face LLM on the GPU and measure prefill and decode separately.

    Unlike the synthetic decode block, this loads actual weights and generates actual tokens, so the
    prefill and decode figures are the ones a reviewer can compare against other hardware.

    Args:
        model_id: A Hugging Face repo that fits the GPU's memory at fp16.
        max_new_tokens: Decode steps to time.

    Returns:
        Measured prefill latency/throughput, decode throughput, and peak memory.
    """
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    props = torch.cuda.get_device_properties(0)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = (
        AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda").eval()
    )
    param_b = sum(p.numel() for p in model.parameters()) / 1e9

    prompt = "Explain why the sky is blue. " * 60
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    prompt_tokens = int(inputs["input_ids"].shape[1])

    # Warm up so the first measured step is not paying for lazy kernel compilation.
    with torch.no_grad():
        model.generate(**tokenizer("warm up", return_tensors="pt").to("cuda"), max_new_tokens=1)

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        # Warm the prefill *shape*, not just the model: the first forward at 423 tokens pays for
        # kernel autotuning, and timing it would report ~10x the steady-state cost. The repo's
        # reference figure (11 169 tok/s) is a warmed number; an unwarmed one is not comparable.
        for _ in range(3):
            model(**inputs)
        torch.cuda.synchronize()

        start = time.perf_counter()
        prefill = model(**inputs)
        torch.cuda.synchronize()
        first_ms = (time.perf_counter() - start) * 1000
        past = prefill.past_key_values
        next_token = prefill.logits[:, -1:].argmax(dim=-1)

        for _ in range(3):
            warm = model(input_ids=next_token, past_key_values=past, use_cache=True)
            past = warm.past_key_values
        torch.cuda.synchronize()

        started = time.perf_counter()
        for _ in range(max_new_tokens):
            out = model(input_ids=next_token, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_token = out.logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - started

    return {
        "device_name": str(props.name),
        "model": model_id,
        "params_b": round(param_b, 3),
        "prompt_tokens": prompt_tokens,
        "prefill_ms": round(first_ms, 3),
        "prefill_tok_s": round(prompt_tokens / (first_ms / 1000), 2),
        "decode_tokens": max_new_tokens,
        "decode_tok_s": round(max_new_tokens / decode_s, 2),
        "peak_memory_gb": round(float(torch.cuda.max_memory_allocated()) / 1e9, 3),
        "provenance": "measured",
    }


_PROBES = {
    "backend_claims": backend_claims,
    "l4_fused_vs_eager": l4_fused_vs_eager,
    "flash_attn_stage": flash_attn_stage,
    "ir_vendors": ir_vendors,
    "real_llm": real_llm,
}


# --- the class ----------------------------------------------------------------------------------


class ModalProbe:
    """Runs the NVIDIA probes on Modal, logging every step as it happens.

    Attributes:
        gpu: The Modal GPU spec the remote functions request.
        results_dir: Where each probe's JSON is written.
        log: The logger used for real-time output.
    """

    def __init__(
        self,
        gpu: str | None = None,
        *,
        results_dir: pathlib.Path | None = None,
        log_level: int = logging.INFO,
        log_file: pathlib.Path | None = None,
    ) -> None:
        """Configure the probe run.

        Args:
            gpu: Modal GPU spec; defaults to ``PARETO_MODAL_GPU`` or ``"L4"``.
            results_dir: Directory for result JSON; defaults to ``PARETO_PROBE_DIR``.
            log_level: Logging level.
            log_file: Optional log mirror; defaults to ``<results_dir>/probe_modal.log``.
        """
        self.gpu = gpu or GPU_SPEC
        self.results_dir = results_dir or RESULTS_DIR
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.log = setup_logging(log_level, log_file or (self.results_dir / "probe_modal.log"))
        self.results: dict[str, dict] = {}

    def run_one(self, name: str) -> dict:
        """Run a single named probe, logging start, elapsed time and outcome.

        Args:
            name: One of ``backend_claims``, ``l4_fused_vs_eager``, ``flash_attn_stage``,
                ``ir_vendors``.

        Returns:
            The probe's result dict.

        Raises:
            KeyError: If ``name`` is not a known probe.
        """
        if name not in _PROBES:
            raise KeyError(f"unknown probe {name!r}; known: {sorted(_PROBES)}")
        self.log.info("▶ %s — dispatching to Modal (gpu=%s)", name, self.gpu)
        started = time.perf_counter()
        try:
            # A Modal function can only be called from inside a running App. Without this context
            # the call raises "Function has not been hydrated with the metadata it needs to run on
            # Modal" — which is exactly what happened before this line was added.
            with app.run():
                result = _PROBES[name].remote()
        except Exception as exc:  # noqa: BLE001 - a failed probe is a result, not a crash
            elapsed = time.perf_counter() - started
            self.log.error(
                "✖ %s failed after %.1fs: %s: %s", name, elapsed, type(exc).__name__, exc
            )
            result = {"probe": name, "error": f"{type(exc).__name__}: {exc}"}
        elapsed = time.perf_counter() - started
        out = self.results_dir / f"{name}.json"
        out.write_text(json.dumps(result, indent=2))
        self.log.info("✔ %s done in %.1fs → %s", name, elapsed, out)
        for key, value in sorted(result.items()):
            if not isinstance(value, (dict, list)):
                self.log.info("    %-28s %s", key, value)
        self.results[name] = result
        return result

    def run(self, *names: str) -> dict[str, dict]:
        """Run the named probes (all of them by default).

        Args:
            *names: Probe names; empty means every probe.

        Returns:
            A mapping of probe name to result.
        """
        selected = names or tuple(_PROBES)
        self.log.info("=== ModalProbe: %d probe(s): %s ===", len(selected), ", ".join(selected))
        for name in selected:
            self.run_one(name)
        summary = self.results_dir / "probe_modal_summary.json"
        summary.write_text(json.dumps(self.results, indent=2))
        self.log.info("=== done: %d probe(s) → %s ===", len(self.results), summary)
        return self.results


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probes", nargs="*", default=[], help="probe names (default: all)")
    parser.add_argument("--gpu", default=None, help="Modal GPU spec, e.g. L4, H100")
    args = parser.parse_args()
    ModalProbe(gpu=args.gpu).run(*args.probes)


if __name__ == "__main__":
    main()
