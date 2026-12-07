"""Tests for the lowering seam: typed plugins that import real kernel packages (Spec 13 §8).

Every test is offline. Where a real package is needed the import is injected, so the suite runs on a
GPU-less, package-less host and still exercises the same code path the real plugin takes.
"""

from __future__ import annotations

import importlib.util
import types

import pytest
from pydantic import ValidationError

from paretoplanner.standards import StageIntent
from paretoplanner.targets import get, get_backend
from paretoplanner.targets.dsl_lowering import (
    DEFAULT_DECODE_EFFICIENCY,
    DEFAULT_PREFILL_EFFICIENCY,
    BackendEfficiencyPlugin,
    BaseKernelLoweringPlugin,
    FlashAttention4LoweringPlugin,
    FlashAttentionLoweringPlugin,
    FlashInferLoweringPlugin,
    LoweredPlan,
    LoweringMissError,
    LoweringPlugin,
    LoweringRegistry,
    TorchSdpaLoweringPlugin,
    TritonLoweringPlugin,
    resolve_lowering,
)

L4 = get("nvidia/ada-l4")
H100 = get("nvidia/hopper-h100-sxm")
B200 = get("nvidia/blackwell-b200")
VLLM = get_backend("vllm")
MLX = get_backend("mlx")


def _fake_flashinfer() -> types.ModuleType:
    module = types.ModuleType("flashinfer")
    module.__version__ = "0.7.3"
    module.BatchPrefillWithPagedKVCacheWrapper = object()
    module.BatchDecodeWithPagedKVCacheWrapper = object()
    return module


def _registry_with(*plugins) -> LoweringRegistry:
    registry = LoweringRegistry()
    for plugin in plugins:
        registry.register(plugin)
    return registry


# --- fallback keeps today's numbers -----------------------------------------------------------


def test_backend_efficiency_plugin_reproduces_the_roofline_defaults_exactly():
    plugin = BackendEfficiencyPlugin()
    for intent in (StageIntent.PREFILL, StageIntent.DECODE):
        plan = plugin.lower(L4, VLLM, intent)
        # vllm declares 0.55/0.72 in targets/backends.py; the plan must not move those numbers.
        assert plan.eff_flops == pytest.approx(float(VLLM.efficiency["prefill"]))
        assert plan.eff_bw == pytest.approx(float(VLLM.efficiency["decode"]))
        assert plan.kernel_backend == ""
        assert plan.provenance == VLLM.status.value

    bare = type(VLLM)(key="bare", supports=VLLM.supports, quant_formats=VLLM.quant_formats)
    assert plugin.lower(L4, bare, StageIntent.PREFILL).eff_flops == DEFAULT_PREFILL_EFFICIENCY
    assert plugin.lower(L4, bare, StageIntent.DECODE).eff_bw == DEFAULT_DECODE_EFFICIENCY
    # Stage-agnostic on purpose: it serves the two stages the roofline models, nothing else.
    assert plugin.supports(L4, VLLM, StageIntent.ETL) is False


# --- real plugins import the real package ----------------------------------------------------


def test_flashinfer_plugin_imports_the_package_and_reports_observed_capabilities():
    imported: list[str] = []

    def _importer(dotted: str):
        imported.append(dotted)
        return _fake_flashinfer()

    plugin = FlashInferLoweringPlugin(
        importer=_importer, finder=lambda _n: object(), platform_tag="linux_x86_64"
    )
    plan = plugin.lower(L4, VLLM, StageIntent.PREFILL)

    assert imported == ["flashinfer"]  # the real package was requested
    assert plan.kernel_backend == "flashinfer"
    assert plan.technique == "BatchPrefillWithPagedKVCacheWrapper"
    assert "exposes:BatchPrefillWithPagedKVCacheWrapper" in plan.capabilities
    assert "version:0.7.3" in plan.capabilities
    # Efficiency still comes from the backend basis, not from the plugin.
    assert plan.eff_flops == pytest.approx(float(VLLM.efficiency["prefill"]))
    assert "bound from flashinfer" in plan.notes

    decode = plugin.lower(L4, VLLM, StageIntent.DECODE)
    assert decode.technique == "BatchDecodeWithPagedKVCacheWrapper"


def test_supports_is_total_so_a_missing_wheel_falls_through_instead_of_raising():
    registry = _registry_with(
        FlashInferLoweringPlugin(
            importer=lambda _n: _fake_flashinfer(),
            finder=lambda _n: object(),
            platform_tag="linux_x86_64",
        ),
        BackendEfficiencyPlugin(),
    )
    # flashinfer present -> specialised plugin wins.
    assert resolve_lowering(L4, VLLM, StageIntent.PREFILL, registry=registry).lowerer_key == (
        "flashinfer-paged-kv"
    )

    absent = _registry_with(
        FlashInferLoweringPlugin(finder=lambda _n: None, platform_tag="linux_x86_64"),
        BackendEfficiencyPlugin(),
    )
    # Package absent -> the plugin must decline rather than raise from inside resolution.
    assert resolve_lowering(L4, VLLM, StageIntent.PREFILL, registry=absent).lowerer_key == (
        "backend-efficiency"
    )

    wrong_platform = _registry_with(
        FlashInferLoweringPlugin(finder=lambda _n: object(), platform_tag="macosx_arm64"),
        BackendEfficiencyPlugin(),
    )
    assert (
        resolve_lowering(L4, VLLM, StageIntent.PREFILL, registry=wrong_platform).lowerer_key
        == "backend-efficiency"
    )


def test_hardware_envelope_gates_flash_attention_4_before_any_import():
    import_attempted: list[str] = []

    def _importer(dotted: str):
        import_attempted.append(dotted)
        raise AssertionError("must not import a Blackwell-only kernel for an Ada card")

    plugin = FlashAttention4LoweringPlugin(
        importer=_importer, finder=lambda _n: object(), platform_tag="linux_x86_64"
    )
    # L4 is sm_89; FA-4 requires sm_100.
    assert plugin.supports(L4, VLLM, StageIntent.PREFILL) is False
    # Blackwell is eligible.
    assert plugin.supports(B200, VLLM, StageIntent.PREFILL) is True


def test_flash_attention_plugin_reports_generation_per_hardware():
    module = types.ModuleType("flash_attn")
    module.__version__ = "2.8.3"
    plugin = FlashAttentionLoweringPlugin(
        importer=lambda _n: module, finder=lambda _n: object(), platform_tag="linux_x86_64"
    )

    assert plugin.lower(L4, VLLM, StageIntent.PREFILL).kernel_generation == "fa2"
    h100_plan = plugin.lower(H100, VLLM, StageIntent.DECODE)
    assert h100_plan.kernel_generation == "fa3"
    assert h100_plan.technique == "flash_attn_interface.flash_attn_with_kvcache"
    assert "generation:fa3" in h100_plan.capabilities


def test_triton_declares_no_stage_and_is_never_a_candidate():
    plugin = TritonLoweringPlugin(
        importer=lambda _n: types.ModuleType("triton"),
        finder=lambda _n: object(),
        platform_tag="linux_x86_64",
    )
    assert plugin.supported_intents == ()
    assert plugin.supports(L4, VLLM, StageIntent.PREFILL) is False
    registry = _registry_with(plugin, BackendEfficiencyPlugin())
    assert "triton-dsl" not in registry.candidates_for(StageIntent.PREFILL)
    assert resolve_lowering(L4, VLLM, StageIntent.PREFILL, registry=registry).lowerer_key == (
        "backend-efficiency"
    )


def test_torch_sdpa_plugin_probes_real_backend_switches():
    module = types.ModuleType("torch")
    module.__version__ = "2.15.0"
    module.backends = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            flash_sdp_enabled=lambda: True,
            mem_efficient_sdp_enabled=lambda: False,
            math_sdp_enabled=lambda: True,
        )
    )
    module.get_float32_matmul_precision = lambda: "high"
    plugin = TorchSdpaLoweringPlugin(
        importer=lambda _n: module, finder=lambda _n: object(), platform_tag="macosx_arm64"
    )
    plan = plugin.lower(L4, VLLM, StageIntent.PREFILL)
    assert "flash_sdp_enabled:True" in plan.capabilities
    assert "mem_efficient_sdp_enabled:False" in plan.capabilities
    assert "float32_matmul_precision:high" in plan.capabilities
    assert plan.technique == "nn.functional.scaled_dot_product_attention"


# --- registry behaviour ----------------------------------------------------------------------


def test_registry_orders_specialised_plugins_before_the_fallback_and_rejects_duplicates():
    registry = _registry_with(
        BackendEfficiencyPlugin(),
        FlashInferLoweringPlugin(finder=lambda _n: object(), platform_tag="linux_x86_64"),
    )
    assert registry.registered()[0] == "flashinfer-paged-kv"
    assert registry.registered()[-1] == "backend-efficiency"

    with pytest.raises(ValueError, match="already registered"):
        registry.register(BackendEfficiencyPlugin())
    registry.register(BackendEfficiencyPlugin(), replace=True)  # explicit override is allowed
    registry.unregister("flashinfer-paged-kv")
    assert "flashinfer-paged-kv" not in registry.registered()

    with pytest.raises(ValueError, match="non-empty string"):
        registry.register(types.SimpleNamespace(key=""))


def test_miss_errors_name_the_reason_and_the_candidates():
    registry = _registry_with(BackendEfficiencyPlugin())

    # A physically invalid triple fails before any plugin is consulted: mlx is a Metal backend and
    # an L4 is CUDA, so the pair cannot exist.
    with pytest.raises(LoweringMissError) as incompatible:
        resolve_lowering(L4, get_backend("mlx"), StageIntent.PREFILL, registry=registry)
    assert incompatible.value.reason == "incompatible_triple"

    # A stage no plugin serves fails closed and lists what does exist.
    with pytest.raises(LoweringMissError) as miss:
        resolve_lowering(L4, VLLM, StageIntent.ETL, registry=registry)
    assert miss.value.reason == "no_lowering_plugin"
    assert miss.value.candidates == ("backend-efficiency",)
    assert "candidates for etl" in str(miss.value)


def test_plugin_honours_the_lowering_plugin_protocol():
    plugin = FlashInferLoweringPlugin(finder=lambda _n: None)
    assert isinstance(plugin, LoweringPlugin)
    assert isinstance(plugin, BaseKernelLoweringPlugin)
    assert plugin.key and plugin.kernel_backend


def test_lowered_plan_rejects_out_of_range_efficiency():
    with pytest.raises(ValidationError):
        LoweredPlan(
            intent=StageIntent.PREFILL,
            target_key="nvidia/ada-l4",
            backend_key="vllm",
            lowerer_key="x",
            eff_flops=1.4,
            eff_bw=0.5,
        )
    plan = BackendEfficiencyPlugin().lower(L4, VLLM, StageIntent.PREFILL)
    assert plan.ratios == {"prefill": plan.eff_flops, "decode": plan.eff_bw}
    assert "prefill" in plan.describe()


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="torch not installed; run with `uv run --with torch pytest`",
)
def test_default_registry_selects_torch_sdpa_when_torch_is_installed():
    plan = resolve_lowering(L4, VLLM, StageIntent.PREFILL)
    assert plan.lowerer_key == "torch-sdpa"
    assert any(cap.startswith("version:") for cap in plan.capabilities)
    assert plan.technique == "nn.functional.scaled_dot_product_attention"
    # Efficiency is the backend basis even when a real kernel package is bound.
    assert plan.eff_flops == pytest.approx(float(VLLM.efficiency["prefill"]))
