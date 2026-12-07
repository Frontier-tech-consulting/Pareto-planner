"""Tests for the pure Qovery deployment renderer (Spec 13, ticket #4)."""

from __future__ import annotations

import pytest

from paretoplanner.deploy import (
    BaseDeploymentSpec,
    BaseOrchestratorAdapter,
    QoveryApiPlan,
    QoveryCliAdapter,
    QoveryDeploymentSpec,
    QoveryRenderError,
    QoverySdkAdapter,
    render_keda_scaled_objects,
    render_qovery_spec,
    render_qovery_terraform,
    to_qovery_api_payloads,
    to_qovery_helm_payload,
)
from paretoplanner.edge import EdgeRuntime
from paretoplanner.environments import (
    DataNode,
    EdgeDevice,
    EdgeEnvironment,
    EnvironmentCost,
    HybridEnvironment,
    RackEnvironment,
    RackNode,
    WanLink,
)
from paretoplanner.runtime import KVBlockSpec, handoff_break_even
from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.contract

ROOT = REPO_ROOT


def _make_hybrid(
    *, cloud_target: str = "nvidia/ada-l4", engine: str = "vllm", cost=None
) -> HybridEnvironment:
    return HybridEnvironment(
        name="test-hybrid",
        cost=cost,
        edge_tier=EdgeEnvironment(
            name="s24",
            devices=[
                EdgeDevice(
                    target="qualcomm/snapdragon-8gen3-adreno-750",
                    runtime=EdgeRuntime.LITERT_LM,
                    backend="npu",
                )
            ],
        ),
        cloud_tier=RackEnvironment(
            name="cloud-pool",
            nodes=[
                RackNode(
                    target=cloud_target,
                    count=2,
                    gpus_per_node=4,
                    tp_degree=2,
                    engine=engine,
                )
            ],
        ),
        data_plane=DataNode(
            vcpu_count=16,
            ram_gb=64.0,
            nvme_gb=1000.0,
            throughput_rows_s=25_000.0,
            throughput_mb_s=180.0,
        ),
        wan_link=WanLink(wan_rtt_ms=42.0, wan_transfer_gbps=0.25, wan_usd_per_gb=0.09),
    )


def test_render_qovery_spec_from_hybrid_example():
    env = HybridEnvironment.from_yaml(ROOT / "examples" / "hybrid-edge-cloud.yaml")
    spec = KVBlockSpec(num_layers=32, num_kv_heads=8, head_dim=128, kv_bits=8, block_size=16)
    kv_plan = env.cloud_kv_plan(spec, weights_gb=8.0, seq_len=4096, prefill_tok_s=40_000.0)
    slm = KVBlockSpec(num_layers=24, num_kv_heads=2, head_dim=64, kv_bits=8, block_size=16)
    handoff = handoff_break_even(
        slm, spec, 4096, wan_transfer_gbps=0.25, server_prefill_tok_s=8000.0
    )

    qspec = render_qovery_spec(env, kv_plan=kv_plan, handoff=handoff)
    assert isinstance(qspec, QoveryDeploymentSpec)
    assert qspec.byok_required is False
    assert qspec.gpu_pools[0].total_gpus == 8
    assert qspec.gpu_pools[0].gpu_resource_key == "nvidia.com/gpu"
    assert "g6.12xlarge" in qspec.gpu_pools[0].cloud_instance_families

    gpu_svc = next(s for s in qspec.services if s.node_pool == "gpu")
    # 2 nodes * 4 GPUs / tp_degree=2 = max 4 replicas.
    assert gpu_svc.max_running_instances == 4
    assert gpu_svc.gpu_count == 2
    assert "--block-size" in gpu_svc.arguments and "16" in gpu_svc.arguments
    assert "--kv-cache-dtype" in gpu_svc.arguments and "fp8" in gpu_svc.arguments
    assert "vllm:num_requests_waiting" in gpu_svc.autoscaling_signals
    assert "DATA_PLANE_ENDPOINT" in gpu_svc.env_aliases
    assert qspec.edge_cascade.handoff_reason == "incompatible_kv_geometry"
    assert any("incompatible_kv_geometry" in w for w in qspec.warnings)


def test_render_qovery_spec_rejects_vram_oom():
    """A 70B model on L4 (vram_oom) must fail closed, never emit an unschedulable spec."""
    env = HybridEnvironment.from_yaml(ROOT / "examples" / "hybrid-edge-cloud.yaml")
    spec70 = KVBlockSpec(num_layers=80, num_kv_heads=8, head_dim=128, kv_bits=8, block_size=16)
    oom_plan = env.cloud_kv_plan(spec70, weights_gb=70.6, seq_len=4096, prefill_tok_s=8000.0)
    assert oom_plan.feasibility == "vram_oom"

    with pytest.raises(QoveryRenderError, match="vram_oom"):
        render_qovery_spec(env, kv_plan=oom_plan)


def test_render_qovery_spec_rejects_managed_amd_without_byok():
    env = _make_hybrid(cloud_target="amd/cdna4-mi355x", engine="vllm")
    with pytest.raises(QoveryRenderError, match="unsupported_managed_gpu_vendor"):
        render_qovery_spec(env)

    # Sovereign capex / explicit BYOK succeeds with amd.com/gpu.
    sovereign = _make_hybrid(
        cloud_target="amd/cdna4-mi355x",
        engine="vllm",
        cost=EnvironmentCost(model="sovereign_capex", capex_usd=500_000, amortization_months=36),
    )
    qspec = render_qovery_spec(sovereign)
    assert qspec.byok_required is True
    assert qspec.gpu_pools[0].gpu_resource_key == "amd.com/gpu"
    assert qspec.gpu_pools[0].spot_enabled is False


def test_render_qovery_spec_sglang_and_no_qovery_yaml():
    env = _make_hybrid(cloud_target="nvidia/hopper-h100-sxm", engine="sglang")
    qspec = render_qovery_spec(env, workload_profile="prefix_heavy")
    gpu_svc = next(s for s in qspec.services if s.node_pool == "gpu")
    assert gpu_svc.image_name == "lmsysorg/sglang"
    assert gpu_svc.health_check_path == "/health_generate"
    # Verify no qovery.yaml exists anywhere in the repo.
    assert not list(ROOT.glob("**/qovery.y*ml"))


def test_qovery_api_payloads_and_pinned_tags():
    env = HybridEnvironment.from_yaml(ROOT / "examples" / "hybrid-edge-cloud.yaml")
    qspec = render_qovery_spec(env)
    for svc in qspec.services:
        assert svc.image_tag != "latest"
    plan = to_qovery_api_payloads(
        qspec,
        organization_id="org-123",
        cluster_id="clu-456",
        registry_id="reg-789",
    )
    assert isinstance(plan, QoveryApiPlan)
    assert plan.environment_payload["cluster"] == "clu-456"
    assert len(plan.container_payloads) == 2
    gpu_c = next(c for c in plan.container_payloads if c.get("gpu", 0) > 0)
    assert gpu_c["gpu"] == 2
    assert gpu_c["max_running_instances"] == 4
    assert gpu_c["healthchecks"]["readiness_probe"]["type"]["http"]["path"] == "/health"
    assert len(plan.job_payloads) == 1
    assert "test-hybrid" not in plan.project_payload["name"]


def test_qovery_terraform_and_keda_renderers():
    env = HybridEnvironment.from_yaml(ROOT / "examples" / "hybrid-edge-cloud.yaml")
    qspec = render_qovery_spec(env)
    tf = render_qovery_terraform(qspec)
    assert 'source  = "qovery/qovery"' in tf
    assert 'resource "qovery_container"' in tf
    assert 'resource "qovery_job"' in tf
    assert '"latest"' not in tf

    keda = render_keda_scaled_objects(qspec)
    assert "kind: ScaledObject" in keda
    assert "vllm:num_requests_waiting" in keda
    assert "vllm:kv_cache_usage_perc" in keda
    assert "maxReplicaCount: 4" in keda


def test_qovery_cli_adapter_fails_closed_without_org_or_ready_cluster():
    no_org = QoveryCliAdapter(
        runner=lambda _args, _in: (1, "", "Error: you don't have any organization.")
    )
    with pytest.raises(QoveryRenderError, match="qovery_no_organization"):
        no_org.list_organizations()

    deploying_only = QoveryCliAdapter(
        runner=lambda _args, _in: (0, '{"results":[{"id":"c1","status":"DEPLOYING"}]}', "")
    )
    with pytest.raises(QoveryRenderError, match="qovery_no_ready_cluster"):
        deploying_only.list_ready_clusters("org-123")


def test_qovery_helm_payload_uses_override_file_and_gpu_toleration():
    env = HybridEnvironment.from_yaml(ROOT / "examples" / "hybrid-edge-cloud.yaml")
    qspec = render_qovery_spec(env, model_id="Qwen/Qwen2.5-7B-Instruct-AWQ")
    gpu_svc = next(s for s in qspec.services if s.node_pool == "gpu")
    helm_payload = to_qovery_helm_payload(
        gpu_svc,
        helm_repository_id="helm-repo-1",
        model_id="Qwen/Qwen2.5-7B-Instruct-AWQ",
    )
    assert helm_payload["source"]["helm_repository"]["chart_name"] == "vllm-stack"
    raw_files = helm_payload["values_override"]["file"]["raw"]["values"]
    # Must NOT be named values.yaml (which replaces chart defaults in Qovery Engine).
    assert raw_files[0]["name"] == "override-values.yaml"
    assert "nvidia.com/gpu" in raw_files[0]["content"]
    assert helm_payload["ports"][0]["internal_port"] == 80


def test_qovery_sdk_adapter_inherits_base_and_lists_ready_clusters():
    class _FakeOrgApi:
        def list_organization(self):
            return {"results": [{"id": "org-1", "name": "Pareto-frontier"}]}

    class _FakeClustersApi:
        def list_organization_cluster(self, org_id: str):
            return {
                "results": [
                    {"id": "clu-1", "name": "pareto-byok-l4", "status": "DEPLOYED"},
                    {"id": "clu-2", "name": "pending", "status": "BUILDING"},
                ]
            }

    sdk_adapter = QoverySdkAdapter(org_api=_FakeOrgApi(), clusters_api=_FakeClustersApi())
    cli_adapter = QoveryCliAdapter()
    assert isinstance(sdk_adapter, BaseOrchestratorAdapter)
    assert isinstance(cli_adapter, BaseOrchestratorAdapter)

    orgs = sdk_adapter.list_organizations()
    assert orgs[0]["id"] == "org-1"
    ready = sdk_adapter.list_ready_clusters("org-1")
    assert len(ready) == 1 and ready[0]["id"] == "clu-1"

    env = HybridEnvironment.from_yaml(ROOT / "examples" / "hybrid-edge-cloud.yaml")
    spec = sdk_adapter.render_spec(env, model_id="Qwen/Qwen2.5-7B-Instruct-AWQ")
    assert isinstance(spec, BaseDeploymentSpec)
    assert spec.is_production is True
