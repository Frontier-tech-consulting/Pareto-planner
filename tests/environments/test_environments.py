"""Environment specs: edge and rack, with validation at load time.

The point of validating at load is that a typo in a hardware mix should fail with
a reason, not silently produce modelled numbers for a pairing that cannot exist.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from paretoplanner.edge import EdgeRuntime
from paretoplanner.environments import (
    EdgeDevice,
    EdgeEnvironment,
    EnvironmentCost,
    EnvironmentFile,
    RackEnvironment,
    RackNode,
    load_environment,
)
from paretoplanner.evidence.stack import DeviceKind
from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.unit

ROOT = REPO_ROOT


def test_edge_example_loads_and_counts_devices():
    env = load_environment(ROOT / "examples" / "edge-mac-lite.yaml")
    assert isinstance(env, EdgeEnvironment)
    assert env.kind == "edge"
    assert env.total_devices == 2
    assert env.cost is not None and env.cost.model == "sovereign_capex"


def test_qualcomm_example_loads_and_labels_the_proxy():
    env = load_environment(ROOT / "examples" / "edge-snapdragon-qnn.yaml")
    assert isinstance(env, EdgeEnvironment)
    stacks = {d.target: d.runtime_stack() for d in env.devices}
    proxy = next(s for s in stacks.values() if s.device_kind is DeviceKind.PROXY)
    # Auto-filled because Qualcomm always profiles proxies on the NPU.
    assert proxy.compute_unit == "npu"
    assert proxy.is_target_measurement is False
    assert sum(1 for s in stacks.values() if s.is_target_measurement) == 1


def test_litert_device_requires_an_explicit_backend():
    """The default is platform-dependent, so silence would be ambiguous."""
    with pytest.raises(ValidationError, match="requires an explicit backend"):
        EdgeDevice(target="apple/m3-max", runtime=EdgeRuntime.LITERT_LM)


def test_npu_backend_rejected_on_a_non_npu_target():
    with pytest.raises(ValidationError, match="NPU backend on a metal target"):
        EdgeDevice(
            target="apple/m3-max",
            runtime=EdgeRuntime.LITERT_LM,
            backend="npu",
        )


def test_declaring_an_unavailable_backend_is_rejected():
    """A probe result of False means the constructor would have raised.

    Uses an NPU target so the target/backend check passes and the host-capability
    check is the one under test.
    """
    with pytest.raises(ValidationError, match="not available on this host"):
        EdgeDevice(
            target="qualcomm/snapdragon-8gen3-adreno-750",
            runtime=EdgeRuntime.LITERT_LM,
            backend="npu",
            host_supports_backend=False,
        )


def test_qai_hub_device_requires_a_device_kind():
    with pytest.raises(ValidationError, match="requires device_kind"):
        EdgeDevice(target="qualcomm/snapdragon-8gen2-adreno-740", runtime=EdgeRuntime.QAI_HUB)


def test_rack_node_rejects_tp_beyond_available_gpus():
    with pytest.raises(ValidationError, match="exceeds"):
        RackNode(target="nvidia/hopper-h100-sxm", gpus_per_node=2, tp_degree=4)


def test_rack_node_rejects_arch_ready_target():
    """No silicon means no rack, however attractive the roadmap looks."""
    with pytest.raises(ValidationError, match="arch_ready"):
        RackNode(target="nvidia/rubin-cpx")


def test_sovereign_capex_requires_amortisable_fields():
    with pytest.raises(ValidationError, match="requires"):
        EnvironmentCost(model="sovereign_capex", power_kw=10.0)


def test_cloud_opex_needs_no_capex():
    cost = EnvironmentCost(model="cloud_opex")
    assert cost.capex_usd is None


def test_edge_kind_requires_devices():
    # resolve() raises ValueError, not a pydantic ValidationError: it is
    # cross-field document structure, not a single-field constraint.
    with pytest.raises(ValueError, match="requires a non-empty 'devices' list"):
        EnvironmentFile(kind="edge", name="empty").resolve()


def test_rack_kind_requires_nodes():
    with pytest.raises(ValueError, match="requires a non-empty 'nodes' list"):
        EnvironmentFile(kind="rack", name="empty").resolve()


def test_rack_counts_gpus_across_node_classes():
    env = RackEnvironment(
        name="mixed",
        nodes=[
            RackNode(target="nvidia/hopper-h100-sxm", count=2, gpus_per_node=8),
            RackNode(target="nvidia/ada-l4", count=4, gpus_per_node=1),
            RackNode(target="amd/cdna3-mi300x", count=1, gpus_per_node=8, engine="vllm"),
        ],
    )
    assert env.total_gpus == 2 * 8 + 4 * 1 + 1 * 8


def test_rack_yaml_roundtrips_through_the_loader(tmp_path):
    doc = tmp_path / "rack.yaml"
    doc.write_text(
        """
kind: rack
name: sovereign-test
nodes:
  - target: nvidia/hopper-h100-sxm
    count: 2
    gpus_per_node: 8
    tp_degree: 8
  - target: amd/cdna3-mi300x
    count: 1
    gpus_per_node: 8
cost:
  model: sovereign_capex
  capex_usd: 1000000
  amortization_months: 48
  power_kw: 40
""",
        encoding="utf-8",
    )
    env = load_environment(doc)
    assert isinstance(env, RackEnvironment)
    assert env.total_gpus == 24
    assert env.cost is not None
    assert env.cost.amortization_months == 48


def test_unknown_target_in_environment_fails_with_alternatives():
    with pytest.raises(KeyError, match="unknown target"):
        RackNode(target="nvidia/nonexistent")
