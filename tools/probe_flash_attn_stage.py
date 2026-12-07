#!/usr/bin/env python3
"""Validate the flash-attn + ``StageIntent`` layer on real Hopper silicon (Modal H100).

Why this exists
---------------
The repository's own L4 node is ``sm_89``, so it can only exercise the FlashAttention-2 line. FA-3
requires ``sm_90`` (Hopper), which Cloud Run does not offer either (L4 only). This probe runs on a
Modal GPU — H100 by default — installs the *real* ``flash-attn`` wheel, and then drives the
standards layer against it:

1. ``kernel_generation_for("flash-attn", target)`` must resolve to ``"fa3"`` on Hopper.
2. ``load_kernel_backend("flash-attn")`` must import the real package.
3. ``resolve_stage_callable`` must bind the library's own functions for the non-ETL stages:
   ``PREFILL`` (``flash_attn_interface.flash_attn_func``), ``DECODE``
   (``...flash_attn_with_kvcache``), ``PREPROCESS``/``POSTPROCESS`` (``bert_padding``).
4. The bound callables are actually executed on the GPU, so the result is a measurement rather than
   an import check.

Budget: one H100 session of ~10 minutes is roughly $0.60 at ``vendor_claim`` on-demand rates; the
caller is expected to delete the app run afterwards. Nothing here is written into a ``measured``
frontier — it reports on stdout.

Usage::

    modal run tools/probe_flash_attn_stage.py
    PARETO_MODAL_GPU=H100 modal run tools/probe_flash_attn_stage.py
"""

from __future__ import annotations

import json
import os

import modal

GPU_SPEC = os.environ.get("PARETO_MODAL_GPU", "H100")

#: Wheels are published on GitHub releases rather than PyPI, keyed by CUDA + torch build.
FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/"
    "flash_attn-2.8.3.post2%2Bcu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
)

app = modal.App("paretoplanner-flash-attn-stage-probe")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "pydantic>=2.9", "pyyaml>=6.0", "einops")
    .pip_install(FLASH_ATTN_WHEEL)
    .env({"PYTHONPATH": "/root/pp"})
    # Ship the standards layer itself so the probe exercises this repository's code, not a copy.
    # A plain directory mount (rather than add_local_python_source) works even when the package is
    # not installed into the local build environment. Modal requires add_local_* to be the LAST step.
    .add_local_dir("src/paretoplanner", remote_path="/root/pp/paretoplanner")
)


@app.function(gpu=GPU_SPEC, image=image, timeout=900)
def probe_flash_attn_stages() -> dict:
    """Import the real flash-attn package and bind/execute every non-ETL stage callable."""
    import torch

    from paretoplanner.standards import (
        KernelBackendUnavailable,
        StageIntent,
        kernel_generation_for,
        kernel_submodules,
        load_kernel_backend,
        resolve_stage_callable,
    )

    result: dict[str, object] = {
        "gpu_spec": GPU_SPEC,
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
    }
    if not torch.cuda.is_available():
        return json.dumps({**result, "error": "no CUDA device"})

    capability = tuple(torch.cuda.get_device_capability(0))
    result["device"] = torch.cuda.get_device_name(0)
    result["capability"] = list(capability)
    # Which target preset does this silicon correspond to?
    target_key = {
        (9, 0): "nvidia/hopper-h100-sxm",
        (10, 0): "nvidia/blackwell-b200",
        (8, 9): "nvidia/ada-l4",
        (8, 0): "nvidia/ampere-a100-40gb",
    }.get(capability)
    result["target_key"] = target_key
    if target_key is None:
        return json.dumps({**result, "error": f"no preset matches capability {capability}"})

    result["declared_generation"] = kernel_generation_for("flash-attn", target_key)
    result["submodules_declared"] = len(kernel_submodules("flash-attn"))

    # Where the FA-3 Hopper kernels actually live, verified by importability rather than assumed.
    import importlib.util as _ilu

    result["sm90_kernel_modules"] = {
        mod: _ilu.find_spec(f"flash_attn.{mod}") is not None
        for mod in ("cute.flash_fwd_sm90", "cute.flash_bwd_sm90", "hopper")
    }

    # 1. Real package import through the standards loader.
    try:
        module = load_kernel_backend("flash-attn", target=target_key)
        result["flash_attn_version"] = getattr(module, "__version__", "imported")
    except KernelBackendUnavailable as exc:
        return json.dumps({**result, "import_error": f"{exc.reason}: {exc.detail}"})

    # 2. Bind every non-ETL stage callable from the library itself. Prefill exposes two symbols
    #    (ragged/varlen and dense), so both are bound and reported.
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
    try:
        dense_prefill = resolve_stage_callable(
            "flash-attn", StageIntent.PREFILL, target=target_key, symbol_index=1
        )
        bound["prefill_dense"] = (
            f"{dense_prefill.__module__}.{getattr(dense_prefill, '__name__', dense_prefill)}"
        )
        callables["prefill_dense"] = dense_prefill
    except Exception as exc:  # noqa: BLE001
        bound["prefill_dense"] = f"{type(exc).__name__}: {str(exc)[:140]}"
    result["stage_callables"] = bound

    # 3. Actually execute the bound callables on the GPU.
    torch.manual_seed(0)
    batch, seqlen, nheads, headdim = 1, 512, 8, 64
    q = torch.randn(batch, seqlen, nheads, headdim, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    executed: dict[str, object] = {}

    # Dense (non-ragged) prefill: flash_attn_func(q, k, v, causal=True).
    dense_fn = callables.get("prefill_dense")
    if callable(dense_fn):
        try:
            out = dense_fn(q, k, v, causal=True)
            torch.cuda.synchronize()
            executed["prefill_dense_shape"] = list(out.shape)
            executed["prefill_dense_finite"] = bool(torch.isfinite(out).all().item())
        except Exception as exc:  # noqa: BLE001 - report, never mask
            executed["prefill_dense_error"] = f"{type(exc).__name__}: {str(exc)[:180]}"

    # Ragged prefill: flash_attn_varlen_func needs cu_seqlens/max_seqlen, which the *filter* pins.
    varlen_fn = callables.get("prefill")
    if callable(varlen_fn):
        try:
            q_r, k_r, v_r = q[0], k[0], v[0]  # total_tokens, nheads, headdim
            cu = torch.tensor([0, seqlen], device="cuda", dtype=torch.int32)
            out = varlen_fn(q_r, k_r, v_r, cu, cu, seqlen, seqlen, causal=True)
            torch.cuda.synchronize()
            executed["prefill_varlen_shape"] = list(out.shape)
            executed["prefill_varlen_finite"] = bool(torch.isfinite(out).all().item())
        except Exception as exc:  # noqa: BLE001
            executed["prefill_varlen_error"] = f"{type(exc).__name__}: {str(exc)[:180]}"

    decode_fn = callables.get("decode")
    if callable(decode_fn):
        try:
            # Contiguous decode: one new query token against a 512-token KV cache.
            q1 = torch.randn(batch, 1, nheads, headdim, device="cuda", dtype=torch.float16)
            kc = torch.randn(batch, 512, nheads, headdim, device="cuda", dtype=torch.float16)
            vc = torch.randn_like(kc)
            out = decode_fn(q1, kc, vc, causal=False)
            torch.cuda.synchronize()
            executed["decode_contiguous_shape"] = list(out.shape)
            executed["decode_contiguous_finite"] = bool(torch.isfinite(out).all().item())
        except Exception as exc:  # noqa: BLE001
            executed["decode_contiguous_error"] = f"{type(exc).__name__}: {str(exc)[:180]}"

        try:
            # Paged decode: the KV cache is a page pool addressed through a block_table, which is
            # what a PagedAttention scheduler actually does. The pages are deliberately out of order
            # so a wrong block table would produce wrong values.
            seqlen_k = 512
            block_size, num_blocks = 16, seqlen_k // 16
            n_kv_heads = nheads
            page_pool_k = torch.randn(
                num_blocks, block_size, n_kv_heads, headdim, device="cuda", dtype=torch.float16
            )
            page_pool_v = torch.randn_like(page_pool_k)
            block_table = torch.randperm(num_blocks, device="cuda", dtype=torch.int32).unsqueeze(0)
            cache_seqlens = torch.tensor([seqlen_k], device="cuda", dtype=torch.int32)
            out = decode_fn(
                q1,
                page_pool_k,
                page_pool_v,
                block_table=block_table,
                cache_seqlens=cache_seqlens,
                causal=False,
            )
            torch.cuda.synchronize()
            executed["decode_paged_shape"] = list(out.shape)
            executed["decode_paged_finite"] = bool(torch.isfinite(out).all().item())
            executed["decode_paged_block_table_len"] = int(block_table.shape[1])
        except Exception as exc:  # noqa: BLE001
            executed["decode_paged_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"

    # 4. Pre/postprocess: ragged pack/unpack round-trip through bert_padding. The unpadder's return
    #    arity differs across releases, so it is inspected rather than assumed.
    unpad = callables.get("preprocess")
    pad = callables.get("postprocess")
    if callable(unpad) and callable(pad):
        try:
            hidden = torch.randn(batch, seqlen, 128, device="cuda", dtype=torch.float16)
            mask = torch.ones(batch, seqlen, device="cuda", dtype=torch.int32)
            mask[0, 400:] = 0  # 400 real tokens out of 512
            packed = unpad(hidden, mask)
            executed["preprocess_returns"] = len(packed)
            unpadded, indices = packed[0], packed[1]
            restored = pad(unpadded, indices, batch, seqlen)
            executed["preprocess_unpadded_shape"] = list(unpadded.shape)
            executed["postprocess_restored_shape"] = list(restored.shape)
            executed["postprocess_roundtrip_exact"] = bool(
                torch.equal(restored[0, :400], hidden[0, :400])
            )
        except Exception as exc:  # noqa: BLE001
            executed["prepost_error"] = f"{type(exc).__name__}: {str(exc)[:180]}"

    # The seam itself: does the plugin that simulate/ consults price this Hopper target?
    try:
        from paretoplanner.targets import get as get_target
        from paretoplanner.targets import get_backend
        from paretoplanner.targets.dsl_lowering import resolve_lowering

        plugin_plan = resolve_lowering(
            get_target(target_key), get_backend("vllm"), StageIntent.PREFILL
        )
        result["dsl_lowering"] = {
            "lowerer": plugin_plan.lowerer_key,
            "technique": plugin_plan.technique,
            "verified": plugin_plan.technique_verified,
            "generation": plugin_plan.kernel_generation,
            "eff_flops": plugin_plan.eff_flops,
            "tile_bytes": plugin_plan.tile_bytes,
        }
    except Exception as exc:  # noqa: BLE001
        result["dsl_lowering_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"

    result["executed"] = executed
    return json.dumps(result)


@app.local_entrypoint()
def main() -> None:
    print("PROBE_JSON:" + probe_flash_attn_stages.remote())
