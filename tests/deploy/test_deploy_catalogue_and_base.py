"""Tests for deploy/catalogue.py, deploy/runtimes.py, and deploy/base.py (PR #29 review)."""

from __future__ import annotations

from pathlib import Path

import pytest

from paretoplanner.deploy.base import BaseDeploymentSpec, BaseOrchestratorAdapter
from paretoplanner.deploy.catalogue import (
    GPU_CATALOGUE,
    SKYPILOT_SUBMODULE_AVAILABLE,
    MachineSpec,
    derive_host_resources_per_gpu,
    load_skypilot_catalog_csv,
    load_skypilot_v8_machines,
    lookup_gpu_catalogue,
)
from paretoplanner.deploy.runtimes import resolve_serving_runtime
from paretoplanner.environments import EnvironmentMode

pytestmark = pytest.mark.unit


def test_gpu_catalogue_derives_host_resources_from_machine_specs():
    l4 = lookup_gpu_catalogue("nvidia/ada-l4")
    assert l4.gpu_resource_key == "nvidia.com/gpu"
    assert "g2-standard-4" in l4.instance_families
    assert "g6.12xlarge" in l4.instance_families

    # g2-standard-4: 4 vCPU * 0.80 = 3200m -> floor-500m = 3000m; 16 GB * 0.80 = 12800 MB -> floor-1024 = 12288 MB
    cpu_m, mem_mb = derive_host_resources_per_gpu("nvidia/ada-l4")
    assert cpu_m == 3000
    assert mem_mb == 12288
    assert cpu_m < 3920  # fits inside real g2-standard-4 allocatable CPU

    # Custom machine override works without editing catalogue code.
    custom = MachineSpec(
        cloud_provider="gcp",
        instance_type="g2-standard-8",
        vcpu_count=8,
        host_ram_gb=32.0,
        gpu_count=1,
        gpu_vendor="nvidia",
    )
    assert derive_host_resources_per_gpu("nvidia/ada-l4", machine=custom) == (6000, 25600)
    assert "amd/cdna4-mi355x" in GPU_CATALOGUE


def test_load_skypilot_catalog_csv_parses_standard_columns(tmp_path: Path):
    csv_file = tmp_path / "gcp_v7.csv"
    csv_file.write_text(
        "InstanceType,vCPUs,MemoryGiB,AcceleratorName,AcceleratorCount\n"
        "g2-standard-4,4,16,L4,1\n"
        "a3-highgpu-8g,208,1872,H100,8\n"
        "e2-standard-4,4,16,,0\n",
        encoding="utf-8",
    )
    l4_rows = load_skypilot_catalog_csv(csv_file, cloud_provider="gcp", accelerator_filter="L4")
    assert len(l4_rows) == 1
    assert l4_rows[0].instance_type == "g2-standard-4"
    assert l4_rows[0].vcpu_count == 4
    assert l4_rows[0].gpu_count == 1
    # 16 GiB converted to SI GB: 16 * 1024^3 / 1e9 = 17.18 GB.
    assert l4_rows[0].host_ram_gb == pytest.approx(17.18, rel=1e-3)


def test_resolve_serving_runtime_selects_vendor_image_and_fails_closed():
    vllm_nv = resolve_serving_runtime("vllm", "nvidia")
    assert vllm_nv.image_for_vendor("nvidia") == "vllm/vllm-openai"
    assert vllm_nv.image_for_vendor("amd") == "rocm/vllm"

    with pytest.raises(ValueError, match="unsupported_runtime_target"):
        resolve_serving_runtime("tensorrt-llm", "amd")
    with pytest.raises(ValueError, match="unsupported_serving_engine"):
        resolve_serving_runtime("unknown-engine", "nvidia")


def test_base_deployment_spec_and_adapter_abc():
    spec = BaseDeploymentSpec(
        project_name="demo",
        environment_name="demo-staging",
        environment_mode=EnvironmentMode.STAGING,
        cluster_name="clu",
    )
    assert spec.is_production is False
    assert BaseDeploymentSpec.spec_schema_version() == "0.2"
    with pytest.raises(TypeError):
        BaseOrchestratorAdapter()  # type: ignore[abstract]


@pytest.mark.skipif(
    not SKYPILOT_SUBMODULE_AVAILABLE,
    reason="vendor/skypilot-catalog submodule not initialized in this checkout",
)
def test_skypilot_v8_submodule_loads_real_aws_gcp_and_scaleway_gpus():
    aws_l4 = load_skypilot_v8_machines("nvidia/ada-l4", cloud_provider="aws")
    assert any(m.instance_type.startswith("g6.") for m in aws_l4)
    assert all(m.on_demand_usd_per_hour is not None for m in aws_l4)

    gcp_l4 = lookup_gpu_catalogue("nvidia/ada-l4", cloud_provider="gcp")
    assert any(m.instance_type == "g2-standard-4" for m in gcp_l4.machines)

    scw_h100 = load_skypilot_v8_machines("nvidia/hopper-h100-sxm", cloud_provider="scaleway")
    assert any("H100" in m.instance_type for m in scw_h100)
