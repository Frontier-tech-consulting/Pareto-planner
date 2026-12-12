"""Conformance tests for the declared kernel-backend stage mappings (FlashInfer, FlashAttention, …).

These tests pin the *real* library symbol names we inherit, and prove the probe degrades cleanly on
platforms where the package cannot even be imported (macOS dev loop, GPU-less CI).
"""

from __future__ import annotations

import importlib.util
import types

import pytest

from paretoplanner.standards import (
    BACKEND_PREFERENCE,
    KERNEL_BACKENDS,
    KernelBackendStageMapping,
    KernelBackendUnavailable,
    StageIntent,
    VendorStageMapping,
    hardware_supports_backend,
    host_platform_tag,
    kernel_generation_for,
    kernel_submodules,
    load_kernel_backend,
    load_kernel_submodule,
    missing_intents,
    platform_supports_backend,
    probe_kernel_backend,
    rank_backends_for_target,
    register_kernel_backends,
    resolve_stage_callable,
    stage_intent_of_symbol,
    stage_intents_of_symbol,
    stage_symbols_for,
    vendor_mapping,
)

pytestmark = pytest.mark.contract


def test_declared_backends_have_unique_keys_and_importable_specs():
    assert set(KERNEL_BACKENDS) == {
        "flash-attn-4",
        "flash-attn",
        "flashinfer",
        "triton",
        "torch-sdpa",
    }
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

    # FlashAttention: ragged prefill vs paged decode (module-qualified, as the repo declares them).
    varlen = "flash_attn_interface.flash_attn_varlen_func"
    with_kv = "flash_attn_interface.flash_attn_with_kvcache"
    assert stage_intent_of_symbol("flash-attn", varlen) is StageIntent.PREFILL
    assert stage_intent_of_symbol("flash-attn", with_kv) is StageIntent.DECODE

    # Torch SDPA: one stage-agnostic symbol, and no paged decode.
    sdpa = "nn.functional.scaled_dot_product_attention"  # module-relative to torch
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
    assert (
        first
        == second
        == (
            "flash-attn-4",
            "flash-attn",
            "flashinfer",
            "triton",
            "torch-sdpa",
        )
    )
    assert vendor_mapping("flashinfer").covered_intents() == frozenset(
        {StageIntent.PREFILL, StageIntent.DECODE}
    )


def test_probe_degrades_cleanly_without_importing_and_names_the_platform():
    # Injected finder + explicit platform tag + injected distribution metadata: the result never depends on
    # this machine. The version lookup is injected because identity is by *distribution* — a findable import
    # whose distribution is absent is an inconsistent install, and the probe now says so instead of passing.
    available = probe_kernel_backend(
        "flashinfer",
        finder=lambda _name: object(),
        version_lookup=lambda _dist: "0.7.3",
        platform_tag="linux_x86_64",
    )
    assert available.available is True
    assert available.reason == ""

    absent = probe_kernel_backend(
        "flashinfer",
        finder=lambda _name: None,
        version_lookup=lambda _dist: None,
        platform_tag="linux_x86_64",
    )
    assert absent.available is False
    assert "requires a CUDA toolkit" in absent.reason
    assert "linux_x86_64" in absent.reason

    # On macOS the platform gate fires before installation is even considered.
    macos = probe_kernel_backend(
        "flashinfer", finder=lambda _name: object(), platform_tag="macosx_arm64"
    )
    assert macos.available is False
    assert "not macosx_arm64" in macos.reason

    # flash-attn publishes source-only: a wheel build compiles CUDA kernels.
    source_only = probe_kernel_backend(
        "flash-attn", finder=lambda _name: None, platform_tag="linux_x86_64"
    )
    assert "source-only" in source_only.reason

    cpu_only = probe_kernel_backend(
        "torch-sdpa", finder=lambda _name: None, platform_tag="linux_x86_64"
    )
    assert "requires a CUDA toolkit" not in cpu_only.reason

    with pytest.raises(KeyError, match="unknown kernel backend"):
        probe_kernel_backend("not-a-backend")


def test_unknown_backend_and_symbol_fail_closed_with_candidates():
    with pytest.raises(KeyError, match="unknown kernel backend 'nope'"):
        stage_intent_of_symbol("nope", "x")
    with pytest.raises(KeyError, match="declared:"):
        stage_intent_of_symbol("flashinfer", "not_a_real_wrapper")


def test_flash_attn_4_declares_cute_decode_and_blockscaled_capabilities():
    fa4 = KERNEL_BACKENDS["flash-attn-4"]
    # Blackwell-first CuTe-DSL kernels (arXiv:2603.05451): sm100/sm120 forward plus a
    # dedicated decode kernel, with paged KV and block-scaled (FP4/FP8) operands.
    assert fa4.min_compute_capability == (10, 0)
    assert fa4.paged_kv_cache is True
    assert fa4.block_scaled is True
    # The CuTe entrypoint is stage-agnostic (the kernel is selected internally), and the dedicated
    # decode kernel module is declared at module granularity.
    with pytest.raises(ValueError, match="stage-agnostic"):
        stage_intent_of_symbol("flash-attn-4", "cute.interface.flash_attn_func")
    assert "cute.flash_fwd_decode_sm100" in kernel_submodules("flash-attn-4")
    assert kernel_submodules("flash-attn-4")["cute.flash_fwd_decode_sm100"] == (StageIntent.DECODE,)


def test_backend_ranking_follows_the_hardware_envelope():
    # Blackwell gets the newest kernel family first.
    assert rank_backends_for_target("nvidia/blackwell-b200")[0] == "flash-attn-4"
    # Hopper and Ada are below sm_100: FA-4 is excluded, not merely de-ranked.
    assert "flash-attn-4" not in rank_backends_for_target("nvidia/hopper-h100-sxm")
    assert "flash-attn-4" not in rank_backends_for_target("nvidia/ada-l4")
    # ROCm and Apple silicon never see a CUDA kernel package.
    assert rank_backends_for_target("amd/cdna4-mi355x") == ("triton", "torch-sdpa")
    assert rank_backends_for_target("apple/a18-pro") == ("torch-sdpa",)
    # A phone NPU hosts none of these: an empty ranking is a signal, not a failure.
    assert rank_backends_for_target("qualcomm/snapdragon-8gen3-adreno-750") == ()
    assert tuple(BACKEND_PREFERENCE)[0] == "flash-attn-4"


def test_hardware_verdict_names_the_compute_capability_gap():
    ok = hardware_supports_backend("flash-attn-4", "nvidia/blackwell-b200")
    assert ok.compatible is True and ok.reason == ""

    bad = hardware_supports_backend("flash-attn-4", "nvidia/ada-l4")
    assert bad.compatible is False
    assert "sm_100+" in bad.reason and "sm_89" in bad.reason

    isa_mismatch = hardware_supports_backend("flashinfer", "apple/a18-pro")
    assert isa_mismatch.compatible is False
    assert "target is metal" in isa_mismatch.reason

    with pytest.raises(KeyError, match="unknown kernel backend"):
        hardware_supports_backend("nope", "nvidia/ada-l4")


def test_platform_supports_backend_uses_published_wheels():
    # flashinfer and triton publish no macOS wheels; flash-attn is source-only (compilable);
    # torch publishes macOS wheels.
    assert platform_supports_backend("flashinfer", platform_tag="macosx_arm64") is False
    assert platform_supports_backend("triton", platform_tag="macosx_arm64") is False
    assert platform_supports_backend("flash-attn", platform_tag="macosx_arm64") is True
    assert platform_supports_backend("torch-sdpa", platform_tag="macosx_arm64") is True
    assert platform_supports_backend("flashinfer", platform_tag="linux_x86_64") is True
    assert host_platform_tag().startswith(("linux_", "darwin_", "macosx_"))


def test_load_kernel_backend_gates_hardware_platform_and_install():
    fake_module = types.ModuleType("flash_attn")

    # Hardware gate first: a Blackwell-only kernel is refused for an L4 before any import attempt.
    with pytest.raises(KernelBackendUnavailable) as hw:
        load_kernel_backend(
            "flash-attn-4",
            target="nvidia/ada-l4",
            finder=lambda _n: object(),
            version_lookup=lambda _n: "2.8.3",
            importer=lambda _n: fake_module,
        )
    assert hw.value.reason == "hardware_unsupported"

    # Platform gate: flashinfer has no macOS wheel.
    with pytest.raises(KernelBackendUnavailable) as plat:
        load_kernel_backend(
            "flashinfer",
            finder=lambda _n: object(),
            version_lookup=lambda _n: "2.8.3",
            importer=lambda _n: fake_module,
            platform_tag="macosx_arm64",
        )
    assert plat.value.reason == "platform_unsupported"

    # Install gate: not present on this host.
    with pytest.raises(KernelBackendUnavailable) as missing:
        load_kernel_backend(
            "flashinfer",
            finder=lambda _n: None,
            importer=lambda _n: fake_module,
            platform_tag="linux_x86_64",
        )
    assert missing.value.reason == "not_installed"

    # Import gate: present but broken (e.g. no CUDA driver at import time).
    def _boom(_name: str):
        raise ImportError("libcudart.so.12: cannot open shared object file")

    with pytest.raises(KernelBackendUnavailable) as failed:
        load_kernel_backend(
            "flashinfer",
            finder=lambda _n: object(),
            version_lookup=lambda _n: "2.8.3",
            importer=_boom,
            platform_tag="linux_x86_64",
        )
    assert failed.value.reason == "import_failed"
    assert "libcudart" in failed.value.detail

    # Success path, on a Blackwell target for the FA-4 kernel.
    loaded = load_kernel_backend(
        "flash-attn-4",
        target="nvidia/blackwell-b200",
        finder=lambda _n: object(),
        version_lookup=lambda _n: "2.8.3",
        importer=lambda _n: fake_module,
        platform_tag="linux_x86_64",
    )
    assert loaded is fake_module


def test_flash_attn_declares_the_real_submodule_tree():
    tree = kernel_submodules("flash-attn")
    # Modules verified against Dao-AILab/flash-attention (2026-12-07).
    assert tree["cute"] == (StageIntent.PREFILL, StageIntent.DECODE)
    assert tree["flash_attn_interface"] == (StageIntent.PREFILL, StageIntent.DECODE)
    assert tree["bert_padding"] == (StageIntent.PREPROCESS, StageIntent.POSTPROCESS)
    assert tree["modules.mha"] == (StageIntent.PREFILL, StageIntent.DECODE)
    # Present in the package but not stage APIs: mapping them would be a provenance lie.
    for not_a_stage in (
        "modules.block",
        "modules.mlp",
        "ops",
        "losses",
        "models",
        "layers",
        "utils",
    ):
        assert tree[not_a_stage] == (), not_a_stage

    assert stage_symbols_for("flash-attn", StageIntent.PREPROCESS) == (
        "bert_padding.unpad_input",
        "bert_padding.unpad_input_for_concatenated_sequences",
    )
    assert stage_symbols_for("flash-attn", StageIntent.POSTPROCESS) == ("bert_padding.pad_input",)
    # flash-attn therefore covers 4 of the 5 published stages; ETL genuinely has no kernel API.
    assert stage_symbols_for("flash-attn", StageIntent.ETL) == ()

    with pytest.raises(KeyError, match="does not declare submodule"):
        load_kernel_submodule("flash-attn", "not_a_module", finder=lambda _n: object())


def test_resolve_stage_callable_imports_the_real_submodule_and_binds_the_library_callable():
    imported: list[str] = []

    def _importer(dotted: str):
        imported.append(dotted)
        if dotted == "flash_attn.bert_padding":
            module = types.ModuleType(dotted)
            module.unpad_input = lambda hidden, mask: (hidden, mask)  # the library's own function
            module.unpad_input_for_concatenated_sequences = lambda h, m: (h, m)
            module.pad_input = lambda h, i, b, s: h
            return module
        raise AssertionError(f"unexpected import {dotted}")

    fn = resolve_stage_callable(
        "flash-attn",
        StageIntent.PREPROCESS,
        target="nvidia/ada-l4",
        finder=lambda _n: object(),
        version_lookup=lambda _n: "2.8.3",
        importer=_importer,
        platform_tag="linux_x86_64",
    )
    # The imported module is the declared one, and the returned object is its real function.
    assert imported == ["flash_attn.bert_padding"]
    assert callable(fn)
    assert fn("h", "m") == ("h", "m")

    pad = resolve_stage_callable(
        "flash-attn",
        StageIntent.POSTPROCESS,
        finder=lambda _n: object(),
        version_lookup=lambda _n: "2.8.3",
        importer=_importer,
        platform_tag="linux_x86_64",
    )
    assert pad("h", "i", 1, 2) == "h"


def test_load_kernel_submodule_uses_the_package_root_for_init():
    imported: list[str] = []

    def _importer(dotted: str):
        imported.append(dotted)
        return types.ModuleType(dotted)

    mod = load_kernel_submodule(
        "flashinfer",
        "__init__",
        finder=lambda _n: object(),
        version_lookup=lambda _n: "2.8.3",
        importer=_importer,
        platform_tag="linux_x86_64",
    )
    assert imported == ["flashinfer"]
    assert mod.__name__ == "flashinfer"


def test_resolve_stage_callable_fails_closed_on_every_gate():
    boom = lambda _n: object()  # noqa: E731
    ver = lambda _n: "2.8.3"  # noqa: E731 - the distribution the fake finder pretends to find

    # No declared symbol for the stage.
    with pytest.raises(KeyError, match="declares no symbol for stage 'etl'"):
        resolve_stage_callable("flash-attn", StageIntent.ETL, finder=boom, version_lookup=ver)

    # Hardware gate wins over everything else.
    with pytest.raises(KernelBackendUnavailable) as hw:
        resolve_stage_callable(
            "flash-attn-4",
            StageIntent.DECODE,
            target="nvidia/ada-l4",
            finder=boom,
            version_lookup=ver,
            importer=lambda _n: types.ModuleType("x"),
        )
    assert hw.value.reason == "hardware_unsupported"

    # Vendor rename surfaces as AttributeError naming the module, never as a silent fallback.
    def _importer(dotted: str):
        module = types.ModuleType(dotted)
        module.something_else = lambda: None
        return module

    with pytest.raises(AttributeError, match="has no attribute 'pad_input'"):
        resolve_stage_callable(
            "flash-attn",
            StageIntent.POSTPROCESS,
            finder=boom,
            version_lookup=ver,
            importer=_importer,
            platform_tag="linux_x86_64",
        )

    # A declared symbol that resolves to a non-callable is a standards violation.
    def _noncallable(dotted: str):
        module = types.ModuleType(dotted)
        module.pad_input = "not a function"
        return module

    with pytest.raises(TypeError, match="resolved to a non-callable"):
        resolve_stage_callable(
            "flash-attn",
            StageIntent.POSTPROCESS,
            finder=boom,
            version_lookup=ver,
            importer=_noncallable,
            platform_tag="linux_x86_64",
        )


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="torch not installed; run with `uv run --with torch --with einops pytest`",
)
def test_torch_sdpa_resolves_a_real_callable_from_the_installed_package():
    """Real import, no fakes: prove the loader returns torch's own function."""
    fn = resolve_stage_callable(
        "torch-sdpa",
        StageIntent.PREFILL,
        platform_tag=host_platform_tag(),
    )
    assert callable(fn)
    assert fn.__name__ == "scaled_dot_product_attention"
    # Stage-agnostic by declaration, so the same callable serves decode too.
    same = resolve_stage_callable(
        "torch-sdpa", StageIntent.DECODE, platform_tag=host_platform_tag()
    )
    assert same is fn


def test_kernel_generation_answers_whether_fa3_runs_here():
    # flash-attn ships FA-2 (sm80) and FA-3 (sm90); flash-attn-4 ships FA-4 (sm100).
    assert kernel_generation_for("flash-attn", "nvidia/ampere-a100-40gb") == "fa2"
    assert kernel_generation_for("flash-attn", "nvidia/ada-l4") == "fa2"
    assert kernel_generation_for("flash-attn", "nvidia/hopper-h100-sxm") == "fa3"
    # The FA-2/3 package tops out at FA-3, even on Blackwell; FA-4 is a separate distribution.
    assert kernel_generation_for("flash-attn", "nvidia/blackwell-b200") == "fa3"
    assert kernel_generation_for("flash-attn-4", "nvidia/blackwell-b200") == "fa4"
    assert kernel_generation_for("flash-attn-4", "nvidia/hopper-h100-sxm") is None
    # Backends that declare no generations answer None rather than inventing a line.
    assert kernel_generation_for("flashinfer", "nvidia/ada-l4") is None
    assert kernel_generation_for("torch-sdpa", "apple/a18-pro") is None


def test_flash_attn_4_is_not_satisfied_by_a_flash_attn_install():
    """Regression for the FA-4 false positive: one import name, two distributions."""
    from paretoplanner.standards import KERNEL_BACKENDS, probe_kernel_backend

    fa2, fa4 = KERNEL_BACKENDS["flash-attn"], KERNEL_BACKENDS["flash-attn-4"]
    assert fa2.import_name == fa4.import_name == "flash_attn"
    assert fa4.distribution == "flash-attn-4", "FA-4 must be identified by its distribution"

    # `flash_attn` resolves (both packages import under it) but only `flash-attn` is installed.
    only_fa2 = lambda name: "2.8.3" if name == "flash-attn" else None  # noqa: E731
    found = lambda _n: object()  # noqa: E731

    assert (
        probe_kernel_backend(
            "flash-attn", finder=found, version_lookup=only_fa2, platform_tag="linux_x86_64"
        ).available
        is True
    )
    assert (
        probe_kernel_backend(
            "flash-attn-4", finder=found, version_lookup=only_fa2, platform_tag="linux_x86_64"
        ).available
        is False
    )

    # With flash-attn-4 installed, both resolve.
    both = lambda _n: "4.0.0b42"  # noqa: E731
    assert (
        probe_kernel_backend(
            "flash-attn-4", finder=found, version_lookup=both, platform_tag="linux_x86_64"
        ).available
        is True
    )


def test_has_submodule_asks_find_spec_not_hasattr():
    """flash_attn/__init__ imports flash_attn_interface but not bert_padding or cute."""
    from paretoplanner.standards import has_submodule

    requested: list[str] = []

    def _finder(dotted: str):
        requested.append(dotted)
        return object() if dotted.endswith("bert_padding") else None

    assert has_submodule("flash-attn", "bert_padding", finder=_finder) is True
    assert has_submodule("flash-attn", "cute", finder=_finder) is False
    # It asks about the dotted module, which is the question hasattr cannot answer.
    assert "flash_attn.bert_padding" in requested
    with pytest.raises(KeyError, match="does not declare submodule"):
        has_submodule("flash-attn", "not_a_module", finder=_finder)


def test_resolve_symbol_handles_a_stage_agnostic_symbol():
    """``resolve_stage_callable`` refuses ambiguous symbols; ``resolve_symbol`` resolves them."""
    from paretoplanner.standards import resolve_symbol

    calls: list[str] = []

    def _importer(dotted: str):
        calls.append(dotted)
        module = types.ModuleType(dotted)
        module.pad_input = lambda h, i, b, s: h
        return module

    fn = resolve_symbol(
        "flash-attn",
        "bert_padding.pad_input",
        finder=lambda _n: object(),
        version_lookup=lambda _n: "2.8.3",
        importer=_importer,
        platform_tag="linux_x86_64",
    )
    assert callable(fn) and calls == ["flash_attn.bert_padding"]

    with pytest.raises(KeyError, match="does not declare symbol"):
        resolve_symbol("flash-attn", "pad_input", finder=lambda _n: object())
