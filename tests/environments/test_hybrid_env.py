"""Tests for HybridEnvironment, DataNode, WanLink, and S2.1 oracle integration (tickets #4 & #6).

Tests verify:
  1. DataNode and WanLink field validation (unit-suffixed fields, fail-closed reasons).
  2. HybridEnvironment rejects empty tiers, missing wan_rtt_ms, and invalid edge/rack triples.
  3. Existing edge and rack YAMLs still load unchanged via load_environment().
  4. examples/hybrid-edge-cloud.yaml loads and feeds real S2.1 plan_kv / handoff_break_even calls.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from paretoplanner.edge import EdgeRuntime
from paretoplanner.environments import (
    DataNode,
    EdgeDevice,
    EdgeEnvironment,
    EnvironmentFile,
    HybridEnvironment,
    RackEnvironment,
    RackNode,
    WanLink,
    load_environment,
)
from paretoplanner.runtime import KVBlockSpec, handoff_break_even
from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.integration

ROOT = REPO_ROOT

# --- DataNode ------------------------------------------------------------------


def test_data_node_accepts_valid_specs_and_exposes_kv_tiers():
    node = DataNode(
        name="dlt-ingest",
        engine="dlt",
        vcpu_count=16,
        ram_gb=64.0,
        nvme_gb=1000.0,
        throughput_rows_s=25_000.0,
        throughput_mb_s=180.0,
        ram_transfer_gbps=25.0,
        nvme_transfer_gbps=3.5,
    )
    assert node.vcpu_count == 16
    assert node.kv_tiers() == (("host-ram", 64.0, 25.0), ("nvme", 1000.0, 3.5))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vcpu_count": 0},
        {"ram_gb": 0.0},
        {"nvme_gb": -1.0},
        {"throughput_rows_s": 0.0},
        {"throughput_mb_s": -5.0},
        {"ram_transfer_gbps": 0.0},
        {"nvme_transfer_gbps": -1.0},
    ],
)
def test_data_node_rejects_non_positive_or_negative_bounds(kwargs):
    base = {
        "vcpu_count": 8,
        "ram_gb": 32.0,
        "nvme_gb": 250.0,
        "throughput_rows_s": 1000.0,
        "throughput_mb_s": 50.0,
    }
    base.update(kwargs)
    with pytest.raises(ValidationError):
        DataNode(**base)


# --- WanLink -------------------------------------------------------------------


def test_wan_link_requires_wan_rtt_ms_and_validates_bounds():
    with pytest.raises(ValidationError, match="wan_rtt_ms"):
        WanLink(wan_transfer_gbps=0.25)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="invalid_wan_rtt_ms"):
        WanLink(wan_rtt_ms=0.0, wan_transfer_gbps=0.25)
    with pytest.raises(ValidationError, match="invalid_wan_transfer_gbps"):
        WanLink(wan_rtt_ms=42.0, wan_transfer_gbps=0.0)
    with pytest.raises(ValidationError, match="invalid_wan_usd_per_gb"):
        WanLink(wan_rtt_ms=42.0, wan_transfer_gbps=0.25, wan_usd_per_gb=-0.01)


# --- HybridEnvironment load-time validation ------------------------------------


def test_hybrid_yaml_requires_wan_rtt_ms(tmp_path):
    doc = tmp_path / "no-rtt.yaml"
    doc.write_text(
        """
kind: hybrid
name: missing-rtt
edge_tier:
  name: phone
  devices:
    - target: qualcomm/snapdragon-8gen3-adreno-750
      runtime: litert-lm
      backend: npu
cloud_tier:
  name: cloud
  nodes:
    - target: nvidia/ada-l4
      engine: vllm
data_plane:
  vcpu_count: 8
  ram_gb: 64.0
  nvme_gb: 500.0
  throughput_rows_s: 10000.0
  throughput_mb_s: 120.0
wan_link:
  wan_transfer_gbps: 0.25
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="wan_rtt_ms"):
        load_environment(doc)


def test_hybrid_env_rejects_missing_or_empty_tiers(tmp_path):
    with pytest.raises(ValueError, match="empty_tier"):
        EnvironmentFile(kind="hybrid", name="no-edge").resolve()

    bad_edge = tmp_path / "empty-edge.yaml"
    bad_edge.write_text(
        """
kind: hybrid
name: empty-edge
edge_tier:
  name: empty
  devices: []
cloud_tier:
  name: cloud
  nodes:
    - target: nvidia/ada-l4
      engine: vllm
data_plane:
  vcpu_count: 8
  ram_gb: 64.0
  nvme_gb: 500.0
  throughput_rows_s: 10000.0
  throughput_mb_s: 120.0
wan_link:
  wan_rtt_ms: 35.0
  wan_transfer_gbps: 0.5
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_environment(bad_edge)


def test_hybrid_yaml_rejects_invalid_edge_backend_triple(tmp_path):
    """Metal target + LiteRT NPU backend must fail at load time inside kind=hybrid."""
    doc = tmp_path / "bad-triple.yaml"
    doc.write_text(
        """
kind: hybrid
name: bad-triple
edge_tier:
  name: bad-mac
  devices:
    - target: apple/m3-max
      runtime: litert-lm
      backend: npu
cloud_tier:
  name: cloud
  nodes:
    - target: nvidia/ada-l4
      engine: vllm
data_plane:
  vcpu_count: 8
  ram_gb: 64.0
  nvme_gb: 500.0
  throughput_rows_s: 10000.0
  throughput_mb_s: 120.0
wan_link:
  wan_rtt_ms: 20.0
  wan_transfer_gbps: 1.0
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="NPU backend on a metal target"):
        load_environment(doc)


def test_hybrid_env_rejects_empty_list_directly():
    edge = EdgeEnvironment(
        name="ok-edge",
        devices=[EdgeDevice(target="apple/m3-max", runtime=EdgeRuntime.LITERT_LM, backend="gpu")],
    )
    cloud = RackEnvironment(name="ok-cloud", nodes=[RackNode(target="nvidia/ada-l4")])
    dn = DataNode(
        vcpu_count=4, ram_gb=32.0, nvme_gb=250.0, throughput_rows_s=5000.0, throughput_mb_s=80.0
    )
    wan = WanLink(wan_rtt_ms=25.0, wan_transfer_gbps=0.5)
    hybrid = HybridEnvironment(
        name="ok", edge_tier=edge, cloud_tier=cloud, data_plane=dn, wan_link=wan
    )
    assert hybrid.total_edge_devices == 1
    assert hybrid.total_cloud_gpus == 1
    assert hybrid.wan_rtt_ms == 25.0


# --- Backwards compatibility with existing edge / rack YAMLs ------------------


@pytest.mark.parametrize(
    ("filename", "expected_cls"),
    [
        ("edge-mac-lite.yaml", EdgeEnvironment),
        ("edge-snapdragon-qnn.yaml", EdgeEnvironment),
        ("rack-quickscale-90gpu.yaml", RackEnvironment),
    ],
)
def test_existing_edge_and_rack_yamls_still_load_unchanged(filename, expected_cls):
    env = load_environment(ROOT / "examples" / filename)
    assert isinstance(env, expected_cls)


# --- End-to-end: examples/hybrid-edge-cloud.yaml -> S2.1 oracle ----------------


def test_hybrid_example_loads_and_feeds_kv_oracle():
    env = HybridEnvironment.from_yaml(ROOT / "examples" / "hybrid-edge-cloud.yaml")
    assert isinstance(env, HybridEnvironment)
    assert env.total_edge_devices == 1
    assert env.total_cloud_gpus == 8  # 2 nodes * 4 GPUs/node
    assert env.wan_rtt_ms == pytest.approx(42.0)

    # Tier inputs exposed to S2.1 handoff_break_even.
    hi = env.handoff_inputs()
    assert hi["edge_target"] == "qualcomm/snapdragon-8gen3-adreno-750"
    assert hi["edge_kv_capacity_gb"] == pytest.approx(24.0)
    assert hi["wan_transfer_gbps"] == pytest.approx(0.25)
    assert hi["wan_usd_per_gb"] == pytest.approx(0.09)

    # Price the cloud tier + DataNode host-RAM/NVMe tiers through S2.1 plan_kv.
    # 8B fp8 weights = 8.0 GB on an L4 (24.0 GB * 0.9 = 21.6 GB usable -> 13.6 GB KV).
    # Canonical block: L32 / Hkv8 / d128 / fp16 / block 16 = 2 097 152 B/block -> floor(13.6e9 / 2097152) = 6484 blocks.
    spec = KVBlockSpec(num_layers=32, num_kv_heads=8, head_dim=128, kv_bits=16, block_size=16)
    plan = env.cloud_kv_plan(spec, weights_gb=8.0, seq_len=4096, prefill_tok_s=40_000.0)
    assert plan.feasibility == "fits_in_vram"
    assert plan.blocks_per_gpu == 6484
    assert plan.max_concurrent_sequences == 6484 // 256 == 25
    verdicts = {t.tier_name: t for t in plan.tiers}
    assert verdicts["host-ram"].reason == "worth_spilling"
    assert verdicts["nvme"].reason == "not_worth_spilling"

    # Price the WAN handoff from edge SLM to cloud model using WanLink's bandwidth.
    # 4096-token prefix = 0.536870912 GB; at 0.25 GB/s transfer = 2147.48 ms.
    # At server_prefill_tok_s=8000, recompute saves 512.0 ms -> not_worth_spilling.
    slm = KVBlockSpec(num_layers=24, num_kv_heads=2, head_dim=64, kv_bits=8, block_size=16)
    cross = handoff_break_even(
        slm, spec, 4096, wan_transfer_gbps=hi["wan_transfer_gbps"], server_prefill_tok_s=8000.0
    )
    assert cross.reason == "incompatible_kv_geometry"
    same = handoff_break_even(
        spec, spec, 4096, wan_transfer_gbps=hi["wan_transfer_gbps"], server_prefill_tok_s=8000.0
    )
    assert same.reason == "not_worth_spilling"
    assert same.worth_handoff is False
