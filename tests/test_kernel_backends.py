"""Conformance tests for the declared kernel-backend stage mappings (FlashInfer, FlashAttention, …).

These tests pin the *real* library symbol names we inherit, and prove the probe degrades cleanly on
platforms where the package cannot even be imported (macOS dev loop, GPU-less CI).
"""

from __future__ import annotations

import pytest

from paretoplanner.standards import (
    KERNEL_BACKENDS,
    KernelBackendStageMapping,
    StageIntent,
    VendorStageMapping,
    missing_intents,
    probe_kernel_backend,
    register_kernel_backends,
    stage_intent_of_symbol,
    stage_intents_of_symbol,
    vendor_mapping,
)


def test_declared_backends_have_unique_keys_and_importable_specs():
    assert set(KERNEL_BACKENDS) == {"flashinfer", "flash-attn", "triton", "torch-sdpa"}
    for key, spec in KERNEL_BACKENDS.items():
        assert spec.key == key
        assert spec.pip_package and spec.import_name
        # Every declared symbol must be a real token, not prose.
        for symbols in spec.stage_symbols.values():
            assert symbols and all(s == s.strip() and " " not in s for s in symbols)


def test_inherited_symbol_names_match_the_real_libraries():
    # FlashInfer: explicit prefill and decode wrappers over paged KV blocks.
    assert (
        stage_intent_of_symbol("flashinfer", "BatchPrefillWithPagedKVCacheWrapper")
        is StageIntent.PREFILL
    )
    assert (
        stage_intent_of_symbol("flashinfer", "BatchDecodeWithPagedKVCacheWrapper")
        is StageIntent.DECODE
    )

    # FlashAttention: ragged prefill vs paged decode.
    assert stage_intent_of_symbol("flash-attn", "flash_attn_varlen_func") is StageIntent.PREFILL
    assert stage_intent_of_symbol("flash-attn", "flash_attn_with_kvcache") is StageIntent.DECODE

    # Torch SDPA: one stage-agnostic symbol, and no paged decode.
    sdpa = "torch.nn.functional.scaled_dot_product_attention"
    assert stage_intents_of_symbol("torch-sdpa", sdpa) == frozenset(
        {StageIntent.PREFILL, StageIntent.DECODE}
    )
    # Refusing to guess is the point: picking one silently would misprice the stage.
    with pytest.raises(ValueError, match="stage-agnostic"):
        stage_intent_of_symbol("torch-sdpa", sdpa)
    assert KERNEL_BACKENDS["torch-sdpa"].paged_kv_cache is False


def test_triton_declares_no_stages_because_it_is_a_dsl_not_a_stage_api():
    triton = KERNEL_BACKENDS["triton"]
    assert triton.stage_symbols == {}
    assert triton.covered_intents == frozenset()
    assert KernelBackendStageMapping(triton).covered_intents() == frozenset()
    with pytest.raises(KeyError, match="has no declared stage symbol"):
        stage_intent_of_symbol("triton", "something")


def test_kernel_backends_cover_only_the_inference_stages_of_the_standard():
    # The whole reason the standard has five members: the kernel ecosystem defines two of them.
    assert KERNEL_BACKENDS["flashinfer"].covered_intents == frozenset(
        {StageIntent.PREFILL, StageIntent.DECODE}
    )
    missing = missing_intents(KernelBackendStageMapping(KERNEL_BACKENDS["flashinfer"]))
    assert missing == frozenset({StageIntent.PREPROCESS, StageIntent.POSTPROCESS, StageIntent.ETL})


def test_mappings_satisfy_the_vendor_protocol_and_register_idempotently():
    mapping = KernelBackendStageMapping(KERNEL_BACKENDS["flashinfer"])
    assert isinstance(mapping, VendorStageMapping)
    assert mapping.vendor == "flashinfer"

    first = register_kernel_backends()
    second = register_kernel_backends()  # idempotent, must not raise
    assert first == second == ("flashinfer", "flash-attn", "triton", "torch-sdpa")
    assert vendor_mapping("flashinfer").covered_intents() == frozenset(
        {StageIntent.PREFILL, StageIntent.DECODE}
    )


def test_probe_degrades_cleanly_without_importing_and_names_the_platform():
    # Injected finder: never matters whether the package is actually installed on this machine.
    available = probe_kernel_backend("flashinfer", finder=lambda _name: object())
    assert available.available is True
    assert available.reason == ""

    absent = probe_kernel_backend("flashinfer", finder=lambda _name: None)
    assert absent.available is False
    assert "requires a CUDA toolkit" in absent.reason
    assert "linux_x86_64" in absent.reason

    # flash-attn publishes source-only: a wheel build compiles CUDA kernels.
    source_only = probe_kernel_backend("flash-attn", finder=lambda _name: None)
    assert "source-only" in source_only.reason

    cpu_only = probe_kernel_backend("torch-sdpa", finder=lambda _name: None)
    assert "requires a CUDA toolkit" not in cpu_only.reason

    with pytest.raises(KeyError, match="unknown kernel backend"):
        probe_kernel_backend("not-a-backend")


def test_unknown_backend_and_symbol_fail_closed_with_candidates():
    with pytest.raises(KeyError, match="unknown kernel backend 'nope'"):
        stage_intent_of_symbol("nope", "x")
    with pytest.raises(KeyError, match="declared:"):
        stage_intent_of_symbol("flashinfer", "not_a_real_wrapper")
