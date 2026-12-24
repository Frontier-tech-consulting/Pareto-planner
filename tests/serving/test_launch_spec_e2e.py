"""End-to-end use-case coverage for ``LaunchSpec`` across ZML backends, Qualcomm AI Hub & model config.

S3.4 Subtask 4 (ticket #10):
    * Every registered ZML platform backend/ISA in ``targets/backends.py`` (``llmd``) and
      ``targets/gpu_adapters.py`` (``zml-mlir-pjrt``) resolves accurately across all ``TARGETS``.
    * The real ``examples/quickscale-rag.yaml`` workload model config (``Qwen/Qwen2.5-7B``)
      renders valid ``LaunchSpec``s for vLLM and SGLang on every compatible ZML cloud target and
      fails closed on ZML-only (oneAPI / Metal) targets.
    * Both Qualcomm Snapdragon 8 Gen 2 and 8 Gen 3 hosted processors are accepted on
      ``qai-hub`` / ``litert-lm`` (``qnn-w8a8``) and rejected loudly by vLLM / SGLang.
    * The real ``examples/rack-quickscale-90gpu.yaml`` environment and
      ``examples/sme-profiles/sme-04-offline-edge-first-field-ops.yaml`` evaluate end to end.
"""

from __future__ import annotations

import pytest

from paretoplanner.environments import load_environment
from paretoplanner.infra import LocalExecutionPlane, ModalExecutionPlane
from paretoplanner.serving import ConfigError, SglangServingAdapter, VllmServingAdapter
from paretoplanner.simulate import resolve_model_arch
from paretoplanner.simulate.engine import simulate_with_diagnostics
from paretoplanner.targets import (
    ALL_TARGETS,
    GPU_ADAPTERS,
    ISA,
    QuantId,
    check_adapter_compatibility,
    get_backend,
    resolve,
)
from paretoplanner.workload import WorkloadSpec
from tests._helpers import live_gate
from tests._helpers.paths import EXAMPLES_DIR

RAG_WORKLOAD_PATH = EXAMPLES_DIR / "quickscale-rag.yaml"
RACK_90GPU_PATH = EXAMPLES_DIR / "rack-quickscale-90gpu.yaml"
FLEET_PATH = EXAMPLES_DIR / "fleet-qualcomm-edge-cloud.yaml"
SME04_PATH = EXAMPLES_DIR / "sme-profiles" / "sme-04-offline-edge-first-field-ops.yaml"
QUALCOMM_TARGETS = (
    "qualcomm/snapdragon-8gen2-adreno-740",
    "qualcomm/snapdragon-8gen3-adreno-750",
)


@pytest.mark.unit
def test_zml_backend_matrix_covers_every_target_and_zml_isa() -> None:
    """All ZML platform backends (``llmd`` + ``zml-mlir-pjrt``) resolve accurately on every target."""
    llmd = get_backend("llmd")
    zml_adapter = GPU_ADAPTERS["zml-mlir-pjrt"]

    assert set(llmd.supports) == {ISA.CUDA, ISA.ROCM, ISA.ONEAPI, ISA.METAL}
    assert set(zml_adapter.supported_isas) == {
        ISA.CUDA,
        ISA.ROCM,
        ISA.ONEAPI,
        ISA.METAL,
        ISA.AVX,
        ISA.NEON,
    }

    covered_isas = {t.isa for t in ALL_TARGETS}
    assert set(llmd.supports) <= covered_isas
    assert set(zml_adapter.supported_isas) <= covered_isas

    for target in ALL_TARGETS:
        verdict = resolve(target.key, "llmd")
        assert verdict.compatible is (target.isa in llmd.supports), target.key

        compat = check_adapter_compatibility(target, zml_adapter)
        assert compat.compatible is (target.isa in zml_adapter.supported_isas), target.key


@pytest.mark.integration
def test_quickscale_rag_model_config_launches_across_compatible_zml_cloud_targets() -> None:
    """``Qwen/Qwen2.5-7B`` from ``quickscale-rag.yaml`` renders on every CUDA/ROCm ZML target."""
    workload = WorkloadSpec.from_yaml(RAG_WORKLOAD_PATH)
    stage = workload.stages[0]
    model = stage.model
    assert model == "Qwen/Qwen2.5-7B"
    arch = resolve_model_arch(workload)
    assert arch.params_b == pytest.approx(7.6)

    cloud_zml_targets = [t for t in ALL_TARGETS if t.isa in (ISA.CUDA, ISA.ROCM)]
    assert cloud_zml_targets

    for target in cloud_zml_targets:
        vllm_cfg = {
            "model": model,
            **dict(stage.config),
            "tensor_parallel_size": 2,
        }
        vllm_spec = VllmServingAdapter().launch(vllm_cfg, target_key=target.key)
        assert vllm_spec.engine == "vllm"
        assert vllm_spec.target_key == target.key
        assert vllm_spec.gpu_request == 2
        assert model in vllm_spec.argv

        sglang_cfg = {
            "model": model,
            "tp_size": 2,
            "mem_fraction_static": 0.88,
            "chunked_prefill_size": 4096,
            "kv_cache_dtype": "fp8_e5m2",
            "port": 30000,
        }
        sglang_spec = SglangServingAdapter().launch(sglang_cfg, target_key=target.key)
        assert sglang_spec.engine == "sglang"
        assert sglang_spec.target_key == target.key
        assert sglang_spec.gpu_request == 2
        assert model in sglang_spec.argv

        local_plan = LocalExecutionPlane().render_launch(vllm_spec)
        modal_plan = ModalExecutionPlane(
            "tools/probe_modal.py", "real_llm", gpu="L4"
        ).render_launch(sglang_spec)
        assert local_plan["argv"] == list(vllm_spec.argv)
        assert modal_plan["argv"] == list(sglang_spec.argv)


@pytest.mark.integration
def test_zml_only_backends_reject_vllm_and_sglang_loudly() -> None:
    """Intel oneAPI and Apple Metal support ZML ``llmd``/``zml-mlir-pjrt`` only, not vLLM/SGLang."""
    model = "Qwen/Qwen2.5-7B"
    for target_key in ("intel/battlemage-b70", "apple/m4-pro"):
        assert resolve(target_key, "llmd").compatible is True
        assert check_adapter_compatibility(target_key, "zml-mlir-pjrt").compatible is True
        assert resolve(target_key, "vllm").compatible is False
        assert resolve(target_key, "sglang").compatible is False

        with pytest.raises(ConfigError, match="incompatible with engine 'vllm'"):
            VllmServingAdapter().launch({"model": model}, target_key=target_key)
        with pytest.raises(ConfigError, match="incompatible with engine 'sglang'"):
            SglangServingAdapter().launch({"model": model}, target_key=target_key)


@pytest.mark.integration
def test_both_qualcomm_hosted_processors_qai_hub_and_sme04_fleet() -> None:
    """Both Snapdragon 8 Gen 2 & 8 Gen 3 resolve on ``qai-hub`` and are rejected by vLLM/SGLang."""
    model = "Qwen/Qwen2.5-7B"
    for target_key in QUALCOMM_TARGETS:
        assert resolve(target_key, "qai-hub").compatible is True
        assert resolve(target_key, "qai-hub", QuantId.QNN_W8A8).compatible is True
        assert resolve(target_key, "qai-hub", QuantId.QNN_W4A16).compatible is True
        assert resolve(target_key, "litert-lm").compatible is True
        for engine in ("vllm", "sglang", "llmd"):
            assert resolve(target_key, engine).compatible is False

        with pytest.raises(ConfigError, match="incompatible with engine 'vllm'"):
            VllmServingAdapter().launch({"model": model}, target_key=target_key)
        with pytest.raises(ConfigError, match="incompatible with engine 'sglang'"):
            SglangServingAdapter().launch({"model": model}, target_key=target_key)

    workload = WorkloadSpec.from_yaml(RAG_WORKLOAD_PATH)

    sme04_env = load_environment(SME04_PATH)
    sme04_targets = {d.target for d in sme04_env.devices}
    assert set(QUALCOMM_TARGETS) <= sme04_targets
    sme04_out = simulate_with_diagnostics(workload, sme04_env)
    assert sme04_out.records
    assert set(QUALCOMM_TARGETS) <= {r.device.name for r in sme04_out.records}

    fleet_env = load_environment(FLEET_PATH)
    fleet_out = simulate_with_diagnostics(workload, fleet_env)
    edge_records = [r for r in fleet_out.records if r.config.get("cascade_tier") == "edge"]
    assert {r.device.name for r in edge_records} == set(QUALCOMM_TARGETS)
    assert all(r.config["quant"] in {"qnn-w8a8", "qnn-w4a16"} for r in edge_records)


@pytest.mark.integration
def test_rack_90gpu_workload_use_case_renders_and_evaluates_end_to_end() -> None:
    """Render valid LaunchSpecs for every node in ``rack-quickscale-90gpu.yaml`` and verify ``evaluate_pipeline`` on the same workload and rack environment."""
    from paretoplanner.pipeline import evaluate_pipeline

    workload = WorkloadSpec.from_yaml(RAG_WORKLOAD_PATH)
    stage = workload.stages[0]
    env = load_environment(RACK_90GPU_PATH)

    for node in env.nodes:
        verdict = resolve(node.target, node.engine, node.quant)
        assert verdict.compatible is True, f"{node.target}: {verdict.reason}"

        spec = VllmServingAdapter().launch(
            {
                "model": stage.model,
                **dict(stage.config),
                "tensor_parallel_size": node.tp_degree,
                "quantization": node.quant.value,
            },
            target_key=node.target,
        )
        assert spec.gpu_request == node.tp_degree
        assert spec.target_key == node.target
        assert "--quantization" in spec.argv

    res = evaluate_pipeline(
        workload=RAG_WORKLOAD_PATH,
        environment=RACK_90GPU_PATH,
        allow_modelled=True,
    )
    assert res.records_considered >= len(env.nodes)
    assert res.pipeline_ir is not None
    assert res.pipeline_ir.dialect == "pipeline"


@pytest.mark.live
@live_gate("qai-hub")
def test_live_qai_hub_lists_both_snapdragon_processors_and_rejects_serving_engines() -> None:
    """Live Qualcomm AI Hub check: both S23 (8 Gen 2) and S24 (8 Gen 3) exist and reject vLLM/SGLang."""
    import qai_hub

    device_names = {d.name for d in qai_hub.get_devices()}
    assert {"Samsung Galaxy S23", "Samsung Galaxy S24"} <= device_names

    for target_key in QUALCOMM_TARGETS:
        with pytest.raises(ConfigError, match="incompatible with engine 'vllm'"):
            VllmServingAdapter().launch(
                {"model": "Qwen/Qwen2.5-7B"}, target_key=target_key
            )
        with pytest.raises(ConfigError, match="incompatible with engine 'sglang'"):
            SglangServingAdapter().launch(
                {"model": "Qwen/Qwen2.5-7B"}, target_key=target_key
            )
