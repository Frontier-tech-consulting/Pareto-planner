"""Environments: the hardware a workload is projected onto.

Three shapes, one schema, because the planner must treat "three Macs", "90 GPUs
in a rack", and "Galaxy S24 -> WAN -> fused L4 pool + dlt data plane" uniformly:

* ``EdgeEnvironment`` — one or more edge/mobile devices, each naming its SDK.
* ``RackEnvironment`` — server nodes, each naming its count and engine.
* ``HybridEnvironment`` — data plane + edge tier + cloud tier + single WAN hop.

The important property is that a typing mistake fails at *load* time, not at
simulation time. An environment that pairs a Metal target with a CUDA-only engine
is rejected by name with a reason, rather than silently producing a modelled
number for hardware that cannot run the workload.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, Field

from paretoplanner.environments._models import (
    EdgeDevice,
    EdgeEnvironment,
    EnvironmentCost,
    EnvironmentMode,
    RackEnvironment,
    RackNode,
)
from paretoplanner.environments.hybrid import DataNode, HybridEnvironment, WanLink
from paretoplanner.targets import ISA, TARGETS, QuantId  # noqa: F401 - re-exported

Environment = Annotated[
    EdgeEnvironment | RackEnvironment | HybridEnvironment,
    Field(discriminator="kind"),
]


class EnvironmentFile(BaseModel):
    """Top-level YAML document, discriminated on ``kind``."""

    kind: Literal["edge", "rack", "hybrid"]
    name: str
    description: str = ""
    devices: list[EdgeDevice] | None = None
    nodes: list[RackNode] | None = None
    network: dict[str, str] = Field(default_factory=dict)
    cost: EnvironmentCost | None = None
    # Hybrid-plane fields (kind == "hybrid").
    edge_tier: EdgeEnvironment | None = None
    cloud_tier: RackEnvironment | None = None
    data_plane: DataNode | None = None
    wan_link: dict[str, Any] | WanLink | None = None
    wan_rtt_ms: float | None = None

    def resolve(self) -> EdgeEnvironment | RackEnvironment | HybridEnvironment:
        if self.kind == "edge":
            if not self.devices:
                raise ValueError("kind=edge requires a non-empty 'devices' list")
            return EdgeEnvironment(
                name=self.name,
                description=self.description,
                devices=self.devices,
                cost=self.cost,
            )
        if self.kind == "rack":
            if not self.nodes:
                raise ValueError("kind=rack requires a non-empty 'nodes' list")
            return RackEnvironment(
                name=self.name,
                description=self.description,
                nodes=self.nodes,
                network=self.network,
                cost=self.cost,
            )
        if self.edge_tier is None:
            raise ValueError("empty_tier: kind=hybrid requires 'edge_tier'")
        if self.cloud_tier is None:
            raise ValueError("empty_tier: kind=hybrid requires 'cloud_tier'")
        if self.data_plane is None:
            raise ValueError("empty_tier: kind=hybrid requires 'data_plane'")
        if self.wan_link is None:
            raise ValueError(
                "missing_wan_rtt_ms: kind=hybrid requires 'wan_link' with 'wan_rtt_ms'"
            )
        if isinstance(self.wan_link, dict):
            link_data = dict(self.wan_link)
            if "wan_rtt_ms" not in link_data:
                if self.wan_rtt_ms is None:
                    raise ValueError(
                        "missing_wan_rtt_ms: kind=hybrid requires 'wan_rtt_ms' on wan_link"
                    )
                link_data["wan_rtt_ms"] = self.wan_rtt_ms
            wan = WanLink.model_validate(link_data)
        else:
            wan = self.wan_link
        return HybridEnvironment(
            name=self.name,
            description=self.description,
            cost=self.cost,
            edge_tier=self.edge_tier,
            cloud_tier=self.cloud_tier,
            data_plane=self.data_plane,
            wan_link=wan,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> EdgeEnvironment | RackEnvironment | HybridEnvironment:
        data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data).resolve()


def load_environment(
    path: str | Path,
) -> EdgeEnvironment | RackEnvironment | HybridEnvironment:
    """Load and validate an ``edge``, ``rack``, or ``hybrid`` environment YAML."""
    return EnvironmentFile.from_yaml(path)


__all__ = [
    "DataNode",
    "EdgeDevice",
    "EdgeEnvironment",
    "Environment",
    "EnvironmentCost",
    "EnvironmentFile",
    "EnvironmentMode",
    "HybridEnvironment",
    "RackEnvironment",
    "RackNode",
    "WanLink",
    "load_environment",
]
