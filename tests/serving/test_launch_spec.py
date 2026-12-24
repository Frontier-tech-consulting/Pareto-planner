"""Tests for ``LaunchSpec``, ``VllmServingAdapter.launch()``, and execution planes (S3.4, #10)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from paretoplanner.infra import LocalExecutionPlane, ModalExecutionPlane
from paretoplanner.ports import LaunchSpec
from paretoplanner.serving import ConfigError, SglangServingAdapter, VllmServingAdapter
from paretoplanner.serving import LaunchSpec as ServingLaunchSpec
from tests._helpers import live_gate
from tests._helpers.paths import REPO_ROOT


@pytest.mark.unit
def test_launch_spec_valid_construction_immutability_and_json_roundtrip() -> None:
    """LaunchSpec carries engine/image/argv/env/ports/gpu_request/volumes/target_key cleanly."""
    assert ServingLaunchSpec is LaunchSpec

    spec = LaunchSpec(
        engine="vllm",
        image="vllm/vllm-openai:latest",
        argv=("vllm", "serve", "Qwen/Qwen2.5-7B", "--tensor-parallel-size", "2"),
        env={"HF_HOME": "/cache/hf"},
        ports=(8000,),
        gpu_request=2,
        volumes={"hf-cache": "/cache/hf"},
        target_key="nvidia/hopper-h100-sxm",
    )
    assert spec.engine == "vllm"
    assert spec.gpu_request == 2
    assert spec.ports == (8000,)
    assert spec.volumes == {"hf-cache": "/cache/hf"}
    assert spec.target_key == "nvidia/hopper-h100-sxm"

    # CPU/mock engines explicitly allow gpu_request=0.
    cpu_spec = LaunchSpec(engine="mock", image="python:3.12-slim", argv=("python",), gpu_request=0)
    assert cpu_spec.gpu_request == 0

    with pytest.raises(ValidationError):
        spec.gpu_request = 4  # type: ignore[misc]

    assert LaunchSpec.model_validate_json(spec.model_dump_json()) == spec


@pytest.mark.unit
def test_launch_spec_rejects_invalid_fields_strictly() -> None:
    """Rejects blank strings, bool coercion on int fields, bad ports, negative GPUs, and extras."""
    valid = {
        "engine": "sglang",
        "image": "lmsysorg/sglang:latest",
        "argv": ("python", "-m", "sglang.launch_server"),
    }

    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "engine": "   "})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "image": "  "})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "argv": "python -m sglang.launch_server"})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "argv": ()})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "argv": ("vllm", "   ")})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "ports": (True,)})  # StrictInt rejects bool coercion
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "ports": (0,)})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "ports": (70000,)})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "ports": (8000, 8000)})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "gpu_request": True})  # StrictInt rejects bool coercion
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "gpu_request": -1})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "volumes": {"": "/mnt"}})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "volumes": {"host": "   "}})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "target_key": "   "})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "unexpected_field": 123})  # type: ignore[call-arg]


@pytest.mark.unit
def test_ports_and_serving_contain_no_subprocess_logic() -> None:
    """LaunchSpec and serving/ remain pure data with zero subprocess imports."""
    for rel in ("src/paretoplanner/ports/__init__.py", "src/paretoplanner/serving/__init__.py"):
        path = Path(REPO_ROOT / rel)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "subprocess" for alias in node.names), rel
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "subprocess", rel


@pytest.mark.unit
def test_vllm_launch_returns_spec_and_renders_for_local_and_modal_planes() -> None:
    """The exact same LaunchSpec renders cleanly on LocalExecutionPlane and ModalExecutionPlane."""
    adapter = VllmServingAdapter()
    spec = adapter.launch(
        {
            "model": "LiquidAI/LFM2-350M",
            "tensor_parallel_size": 2,
            "max_num_seqs": 32,
            "kv_cache_dtype": "fp8",
            "enable_prefix_caching": True,
            "port": 8080,
        },
        env={"HF_HUB_ENABLE_HF_TRANSFER": "1"},
        volumes={"hf-cache": "/root/.cache/huggingface"},
        target_key="nvidia/hopper-h100-sxm",
    )

    assert isinstance(spec, LaunchSpec)
    assert spec.engine == "vllm"
    assert spec.gpu_request == 2
    assert spec.ports == (8080,)
    assert spec.target_key == "nvidia/hopper-h100-sxm"
    assert "--tensor-parallel-size" in spec.argv

    local_plan = LocalExecutionPlane().render_launch(spec)
    modal_plan = ModalExecutionPlane("tools/probe_modal.py", "real_llm", gpu="H100").render_launch(
        spec
    )

    assert local_plan["plane"] == "local"
    assert local_plan["argv"] == list(spec.argv)
    assert local_plan["measured"] is False

    assert modal_plan["plane"] == "modal"
    assert modal_plan["argv"] == list(spec.argv)
    assert modal_plan["gpu"] == "H100:2"
    assert modal_plan["env"]["PARETO_MODAL_GPU"] == "H100:2"
    assert modal_plan["image"] == "vllm/vllm-openai:latest"
    assert modal_plan["ports"] == [8080]
    assert modal_plan["measured"] is True


@pytest.mark.unit
def test_vllm_launch_fails_closed_on_bad_target_empty_image_or_non_positive_tp_pp() -> None:
    """VllmServingAdapter.launch() rejects incompatible targets, image='', and tp/pp < 1."""
    adapter = VllmServingAdapter()
    with pytest.raises(ConfigError, match="incompatible with engine 'vllm'"):
        adapter.launch(
            {"model": "Qwen/Qwen2.5-7B"},
            target_key="qualcomm/snapdragon-8gen3-adreno-750",
        )
    with pytest.raises(ValidationError):
        adapter.launch({"model": "Qwen/Qwen2.5-7B"}, image="")
    with pytest.raises(ConfigError, match="must be >= 1"):
        adapter.launch({"model": "Qwen/Qwen2.5-7B", "tensor_parallel_size": 0})
    with pytest.raises(ConfigError, match="must be >= 1"):
        adapter.launch({"model": "Qwen/Qwen2.5-7B", "pipeline_parallel_size": -1})


@pytest.mark.integration
def test_local_execution_plane_executes_launch_spec_success_and_failure() -> None:
    """LocalExecutionPlane.execute(LaunchSpec) runs argv + env and surfaces non-zero exit codes."""
    ok_spec = LaunchSpec(
        engine="python-echo",
        image="python:3.12-slim",
        argv=(sys.executable, "-c", "import os; print(os.environ['PARETO_LAUNCH_OK'])"),
        env={"PARETO_LAUNCH_OK": "subtask2-green"},
        gpu_request=0,
    )
    out = LocalExecutionPlane().execute(ok_spec)
    assert out["returncode"] == 0
    assert out["stdout"].strip() == "subtask2-green"
    assert out["measured"] is False

    fail_spec = LaunchSpec(
        engine="python-fail",
        image="python:3.12-slim",
        argv=(sys.executable, "-c", "import sys; sys.exit(7)"),
        gpu_request=0,
    )
    failed = LocalExecutionPlane().execute(fail_spec)
    assert failed["returncode"] == 7


@pytest.mark.unit
def test_modal_execution_plane_execute_launch_spec_offline_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline contract test: verifies modal run cmd, PARETO_LAUNCH_SPEC, PARETO_MODAL_GPU & errors."""
    captured: dict[str, Any] = {}

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok", stderr="")

    monkeypatch.setitem(sys.modules, "modal", object())
    monkeypatch.setattr(subprocess, "run", _fake_run)

    spec = VllmServingAdapter().launch(
        {"model": "LiquidAI/LFM2-350M", "tensor_parallel_size": 2},
        env={"CUSTOM_FLAG": "1"},
        target_key="nvidia/hopper-h100-sxm",
    )
    plane = ModalExecutionPlane("tools/probe_modal.py", "real_llm", gpu="H100")
    out = plane.execute(spec)

    assert captured["cmd"] == ["modal", "run", "tools/probe_modal.py::real_llm"]
    assert captured["env"]["PARETO_MODAL_GPU"] == "H100:2"
    assert captured["env"]["CUSTOM_FLAG"] == "1"
    assert json.loads(captured["env"]["PARETO_LAUNCH_SPEC"])["engine"] == "vllm"
    assert out["returncode"] == 0
    assert out["gpu"] == "H100:2"
    assert out["measured"] is True

    def _fake_fail(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode=2, stdout="", stderr="boom")

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    err_out = plane.execute(spec)
    assert err_out["returncode"] == 2
    assert "error" in err_out


@pytest.mark.live
@live_gate("modal-l4")
def test_live_modal_execution_plane_runs_launch_spec_on_l4() -> None:
    """Live Modal L4 check: executes probe_modal.py::real_llm and asserts real stdout output."""
    cloud_spec = VllmServingAdapter().launch(
        {"model": "LiquidAI/LFM2-350M", "max_num_seqs": 16, "port": 8000},
        target_key="nvidia/ada-l4",
    )
    modal_plane = ModalExecutionPlane("tools/probe_modal.py", "real_llm", gpu="L4")
    modal_out = modal_plane.execute(cloud_spec)
    assert modal_out["returncode"] == 0, modal_out.get("stderr", "")
    assert modal_out["measured"] is True
    assert "NVIDIA L4" in modal_out["stdout"] or "real_llm" in modal_out["stdout"]


@pytest.mark.live
@live_gate("qai-hub")
def test_live_qai_hub_edge_devices_stay_outside_vllm_serving_port() -> None:
    """Live Qualcomm AI Hub check: Snapdragon devices exist on EdgePort and are refused by vLLM."""
    import qai_hub

    devices = [d.name for d in qai_hub.get_devices()]
    assert any("Snapdragon" in name or "Galaxy" in name for name in devices)
    with pytest.raises(ConfigError, match="incompatible with engine 'vllm'"):
        VllmServingAdapter().launch(
            {"model": "LiquidAI/LFM2-350M"},
            target_key="qualcomm/snapdragon-8gen3-adreno-750",
        )


# ------------------------------------------------------------------------------------------------
# S3.4 Subtask 3: SglangServingAdapter with its own flag map & loud rejection of unmapped knobs
# ------------------------------------------------------------------------------------------------


@pytest.mark.unit
def test_sglang_launch_returns_spec_and_renders_for_local_and_modal_planes() -> None:
    """SglangServingAdapter builds a LaunchSpec differing from vLLM only in its flag table."""
    adapter = SglangServingAdapter()
    spec = adapter.launch(
        {
            "model": "Qwen/Qwen2.5-7B",
            "tp_size": 2,
            "dp_size": 2,
            "mem_fraction_static": 0.88,
            "chunked_prefill_size": 4096,
            "kv_cache_dtype": "fp8_e5m2",
            "disable_radix_cache": False,
            "enable_torch_compile": True,
            "port": 30001,
        },
        env={"SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1"},
        volumes={"hf-cache": "/root/.cache/huggingface"},
        target_key="nvidia/hopper-h100-sxm",
    )

    assert isinstance(spec, LaunchSpec)
    assert spec.engine == "sglang"
    assert spec.image == "lmsysorg/sglang:latest"
    assert spec.ports == (30001,)
    assert spec.gpu_request == 4
    assert spec.target_key == "nvidia/hopper-h100-sxm"
    assert spec.argv[:3] == ("python3", "-m", "sglang.launch_server")
    assert "--model-path" in spec.argv
    assert "--enable-torch-compile" in spec.argv
    assert "--disable-radix-cache" not in spec.argv

    local_plan = LocalExecutionPlane().render_launch(spec)
    modal_plan = ModalExecutionPlane("tools/probe_modal.py", "real_llm", gpu="H100").render_launch(
        spec
    )
    assert local_plan["argv"] == list(spec.argv)
    assert modal_plan["argv"] == list(spec.argv)
    assert modal_plan["gpu"] == "H100:4"


@pytest.mark.unit
def test_sglang_rejects_unmapped_knobs_and_invalid_types_loudly() -> None:
    """Unmapped knobs (including vLLM-only flags) raise ConfigError naming the offending key."""
    adapter = SglangServingAdapter()
    with pytest.raises(ConfigError, match="gpu_memory_utilization"):
        adapter.launch({"model": "Qwen/Qwen2.5-7B", "gpu_memory_utilization": 0.9})
    with pytest.raises(ConfigError, match="totally_made_up"):
        adapter.serve_command({"model": "Qwen/Qwen2.5-7B", "totally_made_up": 1})
    with pytest.raises(ConfigError, match="tp_size expects int"):
        adapter.serve_command({"tp_size": True})
    with pytest.raises(ConfigError, match="tp_size expects int"):
        adapter.serve_command({"tp_size": 2.9})
    with pytest.raises(ConfigError, match="quantization expects non-empty str"):
        adapter.serve_command({"model": "Qwen/Qwen2.5-7B", "quantization": None})
    with pytest.raises(ConfigError, match="disable_radix_cache expects bool"):
        adapter.serve_command({"disable_radix_cache": "yes"})
    with pytest.raises(ConfigError, match="must be >= 1"):
        adapter.launch({"model": "Qwen/Qwen2.5-7B", "tp_size": 0})
    with pytest.raises(ConfigError, match="must be >= 1"):
        adapter.launch({"model": "Qwen/Qwen2.5-7B", "dp_size": 0})
    with pytest.raises(ValidationError):
        adapter.launch({"model": "Qwen/Qwen2.5-7B"}, image="")
    with pytest.raises(ConfigError, match="incompatible with engine 'sglang'"):
        adapter.launch(
            {"model": "Qwen/Qwen2.5-7B"},
            target_key="qualcomm/snapdragon-8gen3-adreno-750",
        )


@pytest.mark.unit
def test_sglang_serving_port_conformance_and_run_shutdown() -> None:
    """SglangServingAdapter satisfies ServingPort and fails closed when no runner is injected."""
    from paretoplanner.ports import ServingPort

    adapter = SglangServingAdapter()
    assert isinstance(adapter, ServingPort)
    with pytest.raises(RuntimeError, match="has no runner injected"):
        adapter.run({"model": "Qwen/Qwen2.5-7B"})
    assert adapter.shutdown() is None

    seen: list[dict[str, object]] = []
    wired = SglangServingAdapter(runner=lambda cfg: seen.append(cfg) or {"ok": True})
    assert wired.run({"model": "Qwen/Qwen2.5-7B"}) == {"ok": True}
    assert seen == [{"model": "Qwen/Qwen2.5-7B"}]
