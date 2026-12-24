"""Unit tests for ``LaunchSpec`` (Spec 02 Finding #13 / S3.4 Subtask 1, ticket #10)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from paretoplanner.ports import LaunchSpec
from paretoplanner.serving import LaunchSpec as ServingLaunchSpec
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
