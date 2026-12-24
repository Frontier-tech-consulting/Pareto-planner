"""Unit tests for ``LaunchSpec`` (Spec 02 Finding #13 / S3.4 Subtask 1, ticket #10)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from paretoplanner.infra import LocalExecutionPlane, ModalExecutionPlane
from paretoplanner.ports import LaunchSpec
from paretoplanner.serving import ConfigError, VllmServingAdapter
from paretoplanner.serving import LaunchSpec as ServingLaunchSpec
from tests._helpers import live_gate
from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.unit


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

    # Frozen contract
    with pytest.raises(ValidationError):
        spec.gpu_request = 4  # type: ignore[misc]

    # Lossless JSON round-trip
    assert LaunchSpec.model_validate_json(spec.model_dump_json()) == spec


def test_launch_spec_rejects_invalid_fields_strictly() -> None:
    """Rejects blank strings, bare-string argv, out-of-range/duplicate ports, negative GPUs, extras."""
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
        LaunchSpec(**{**valid, "ports": (0,)})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "ports": (70000,)})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "ports": (8000, 8000)})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "gpu_request": -1})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "volumes": {"": "/mnt"}})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "target_key": "   "})
    with pytest.raises(ValidationError):
        LaunchSpec(**{**valid, "unexpected_field": 123})  # type: ignore[call-arg]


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


# ------------------------------------------------------------------------------------------------
# S3.4 Subtask 2: VllmServingAdapter.launch() -> LaunchSpec + ExecutionPlane rendering/execution
# ------------------------------------------------------------------------------------------------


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
    assert modal_plan["image"] == "vllm/vllm-openai:latest"
    assert modal_plan["ports"] == [8080]
    assert modal_plan["measured"] is True


def test_vllm_launch_rejects_incompatible_edge_npu_target() -> None:
    """L0 target_key compatibility check fails loud when asked to run vLLM on a Qualcomm NPU."""
    adapter = VllmServingAdapter()
    with pytest.raises(ConfigError, match="incompatible with engine 'vllm'"):
        adapter.launch(
            {"model": "Qwen/Qwen2.5-7B"},
            target_key="qualcomm/snapdragon-8gen3-adreno-750",
        )


def test_local_execution_plane_executes_launch_spec() -> None:
    """LocalExecutionPlane.execute(LaunchSpec) runs the spec's argv and env via subprocess."""
    spec = LaunchSpec(
        engine="python-echo",
        image="python:3.12-slim",
        argv=(sys.executable, "-c", "import os; print(os.environ['PARETO_LAUNCH_OK'])"),
        env={"PARETO_LAUNCH_OK": "subtask2-green"},
        gpu_request=0,
    )
    out = LocalExecutionPlane().execute(spec)
    assert out["returncode"] == 0
    assert out["stdout"].strip() == "subtask2-green"
    assert out["measured"] is False


@pytest.mark.live
@live_gate("modal-l4")
@live_gate("qai-hub")
def test_live_vllm_launch_spec_on_modal_and_qai_hub_boundary() -> None:
    """Live check: Modal NVIDIA L4 executes while Qualcomm AI Hub handles Snapdragon edge."""
    import qai_hub

    adapter = VllmServingAdapter()
    cloud_spec = adapter.launch(
        {"model": "LiquidAI/LFM2-350M", "max_num_seqs": 16, "port": 8000},
        target_key="nvidia/ada-l4",
    )
    modal_plane = ModalExecutionPlane("tools/probe_modal.py", "real_llm", gpu="L4")
    rendered = modal_plane.render_launch(cloud_spec)
    assert rendered["gpu"] == "L4"
    assert rendered["target_key"] == "nvidia/ada-l4"

    # Real Modal L4 execution via ModalExecutionPlane.execute(LaunchSpec).
    modal_out = modal_plane.execute(cloud_spec)
    assert modal_out["returncode"] == 0, modal_out.get("stderr", "")
    assert modal_out["measured"] is True

    # Real Qualcomm AI Hub boundary: Snapdragon devices live on EdgePort (qai_hub), not vLLM.
    devices = [d.name for d in qai_hub.get_devices()]
    assert "Samsung Galaxy S24" in devices
    with pytest.raises(ConfigError, match="incompatible with engine 'vllm'"):
        adapter.launch(
            {"model": "LiquidAI/LFM2-350M"},
            target_key="qualcomm/snapdragon-8gen3-adreno-750",
        )
