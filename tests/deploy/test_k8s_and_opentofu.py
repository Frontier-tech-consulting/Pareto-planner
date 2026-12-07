"""Tests for deploy/k8s_wrapper.py (Kubernetes SDK) and deploy/opentofu.py (OpenTofu)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml

from paretoplanner.deploy.k8s_wrapper import (
    build_gpu_toleration,
    build_keda_scaled_objects_yaml,
    build_object_meta,
    build_vllm_stack_values_yaml,
)
from paretoplanner.deploy.opentofu import (
    OpenTofuError,
    OpenTofuRunner,
    TofuCommandOutput,
    render_opentofu_qovery_hcl,
)
from paretoplanner.deploy.qovery import QoveryServiceSpec, render_qovery_spec
from paretoplanner.environments import HybridEnvironment
from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.contract

ROOT = REPO_ROOT


class _FakeTofuRunner:
    def __init__(self, output: TofuCommandOutput) -> None:
        self.output = output
        self.calls: list[tuple[str, ...]] = []

    def run(self, argv: Sequence[str], *, cwd: Path, timeout_s: int) -> TofuCommandOutput:
        self.calls.append(tuple(argv))
        return self.output


def test_k8s_wrapper_serializes_toleration_vllm_values_and_keda_via_yaml():
    tol = build_gpu_toleration("nvidia.com/gpu")
    assert tol == {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}

    meta = build_object_meta("pareto-scaler", namespace="ml")
    assert meta["name"] == "pareto-scaler"
    assert meta["namespace"] == "ml"

    svc = QoveryServiceSpec(
        name="pareto-collocated-0",
        role="collocated",
        node_pool="gpu",
        image_name="vllm/vllm-openai",
        image_tag="v0.34.0",
        cpu_millicores=3000,
        memory_mb=12288,
        gpu_count=1,
        min_running_instances=1,
        max_running_instances=4,
        health_check_path="/health",
        health_check_port=8000,
    )
    raw_yaml = build_vllm_stack_values_yaml(svc, model_id="Qwen/Qwen2.5-7B-Instruct-AWQ")
    parsed = yaml.safe_load(raw_yaml)
    model = parsed["servingEngineSpec"]["modelSpec"][0]
    assert model["repository"] == "vllm/vllm-openai"
    assert model["tag"] == "v0.34.0"
    assert model["tolerations"][0]["key"] == "nvidia.com/gpu"
    assert parsed["sharedPvcStorage"]["enabled"] is False

    keda_yaml = build_keda_scaled_objects_yaml((svc,), namespace="prod")
    docs = list(yaml.safe_load_all(keda_yaml))
    assert len(docs) == 1
    assert docs[0]["kind"] == "ScaledObject"
    assert docs[0]["metadata"]["namespace"] == "prod"
    assert docs[0]["spec"]["maxReplicaCount"] == 4


def test_opentofu_hcl_renderer_and_runner_with_di(tmp_path: Path):
    env = HybridEnvironment.from_yaml(ROOT / "examples" / "hybrid-edge-cloud.yaml")
    qspec = render_qovery_spec(env)
    hcl = render_opentofu_qovery_hcl(qspec)
    assert 'required_version = ">= 1.6"' in hcl
    assert 'source  = "qovery/qovery"' in hcl
    assert 'mode       = "PRODUCTION"' in hcl

    fake = _FakeTofuRunner(TofuCommandOutput(returncode=0, stdout='{"valid": true}', stderr=""))
    runner = OpenTofuRunner(binary="tofu", runner=fake)
    tf_path = runner.write_and_validate(qspec, tmp_path / "ws", run_init=True)
    assert tf_path.is_file()
    assert fake.calls == [
        ("tofu", "init", "-backend=false"),
        ("tofu", "validate", "-json"),
    ]

    bad = _FakeTofuRunner(TofuCommandOutput(returncode=1, stdout="", stderr="syntax error"))
    with pytest.raises(OpenTofuError, match="opentofu_validate_failed"):
        OpenTofuRunner(binary="tofu", runner=bad).write_and_validate(qspec, tmp_path / "ws2")
