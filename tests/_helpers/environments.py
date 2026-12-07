"""Environment builders: canonical in-memory objects instead of repeated YAML reads.

Six modules currently re-load the same example YAML on every test. Loading a YAML is the *subject* of
``tests/environments/test_loader.py`` and nothing else: everywhere else, build the object here.
"""

from __future__ import annotations

from paretoplanner.environments import (
    DataNode,
    EdgeDevice,
    EdgeEnvironment,
    HybridEnvironment,
    RackEnvironment,
    RackNode,
    WanLink,
    load_environment,
)
from tests._helpers.paths import example_path

#: A canonical single-GPU L4 node, the shape most cloud tests want.
L4_NODE: dict[str, object] = {
    "target": "nvidia/ada-l4",
    "count": 1,
    "gpus_per_node": 1,
    "tp_degree": 1,
    "engine": "vllm",
}


def make_rack_environment(
    *nodes: RackNode | None,
    name: str = "test-rack",
    **overrides: object,
) -> RackEnvironment:
    """Build a :class:`RackEnvironment` in memory.

    Args:
        *nodes: Node definitions. When empty, a single ``nvidia/ada-l4`` vLLM node is used.
        name: Environment name recorded on records.
        **overrides: Extra ``RackEnvironment`` fields (``network``, ``cost``, ``host_power_overhead``).

    Returns:
        A validated :class:`RackEnvironment`.
    """
    built = [n for n in nodes if n is not None] or [RackNode(**L4_NODE)]  # type: ignore[arg-type]
    return RackEnvironment(name=name, nodes=built, **overrides)  # type: ignore[arg-type]


def make_edge_environment(
    *devices: EdgeDevice | None,
    name: str = "test-edge",
    **overrides: object,
) -> EdgeEnvironment:
    """Build an :class:`EdgeEnvironment` in memory.

    Args:
        *devices: Device definitions. When empty, one Apple M-series GPU device is used.
        name: Environment name.
        **overrides: Extra ``EdgeEnvironment`` fields (``cost``).

    Returns:
        A validated :class:`EdgeEnvironment`.
    """
    from paretoplanner.edge import EdgeRuntime

    built = [d for d in devices if d is not None] or [
        EdgeDevice(target="apple/m4-pro", runtime=EdgeRuntime.LITERT_LM, backend="gpu")
    ]
    return EdgeEnvironment(name=name, devices=built, **overrides)  # type: ignore[arg-type]


def make_hybrid_environment(
    *,
    cloud_nodes: tuple[RackNode, ...] | None = None,
    edge_devices: tuple[EdgeDevice, ...] | None = None,
    data_plane: DataNode | None = None,
    wan_link: WanLink | None = None,
    name: str = "test-hybrid",
    **overrides: object,
) -> HybridEnvironment:
    """Build a :class:`HybridEnvironment` in memory from sensible defaults.

    Args:
        cloud_nodes: Cloud tier nodes (default: one ``nvidia/ada-l4`` vLLM node).
        edge_devices: Edge tier devices (default: one Snapdragon NPU device via LiteRT).
        data_plane: Data-plane node (default: 4 vCPU / 64 GB RAM / 1 TB NVMe dlt worker).
        wan_link: WAN hop (default: 42 ms, 0.25 GB/s, USD 0.09/GB, ``vendor_claim``).
        name: Environment name.
        **overrides: Extra ``HybridEnvironment`` fields (``description``, ``cost``).

    Returns:
        A validated :class:`HybridEnvironment`.
    """
    from paretoplanner.edge import EdgeRuntime

    nodes = cloud_nodes or (RackNode(**L4_NODE),)  # type: ignore[arg-type]
    devices = edge_devices or (
        EdgeDevice(
            target="qualcomm/snapdragon-8gen3-adreno-750",
            runtime=EdgeRuntime.LITERT_LM,
            backend="npu",
        ),
    )
    plane = data_plane or DataNode(
        vcpu_count=4,
        ram_gb=64.0,
        nvme_gb=1000.0,
        throughput_rows_s=10_000.0,
        throughput_mb_s=120.0,
    )
    link = wan_link or WanLink(wan_rtt_ms=42.0, wan_transfer_gbps=0.25, wan_usd_per_gb=0.09)
    return HybridEnvironment(
        name=name,
        edge_tier=make_edge_environment(*devices, name="test-hybrid-edge"),
        cloud_tier=make_rack_environment(*nodes, name="test-hybrid-cloud"),
        data_plane=plane,
        wan_link=link,
        **overrides,  # type: ignore[arg-type]
    )


def example_environment(name: str):
    """Load a shipped example environment (only for tests that exercise the loader itself).

    Args:
        name: File name inside ``examples/``.

    Returns:
        ``EdgeEnvironment``, ``RackEnvironment`` or ``HybridEnvironment``, validated.

    Raises:
        FileNotFoundError: When the example does not exist.
    """
    return load_environment(example_path(name))


__all__ = [
    "L4_NODE",
    "example_environment",
    "make_edge_environment",
    "make_hybrid_environment",
    "make_rack_environment",
]
