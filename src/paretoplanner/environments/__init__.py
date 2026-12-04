"""Environments: the hardware a workload is projected onto.

Two shapes, one schema, because the planner must treat "three Macs" and "90 GPUs
in a rack" uniformly:

* ``EdgeEnvironment`` — one or more edge/mobile devices, each naming its SDK.
* ``RackEnvironment`` — server nodes, each naming its count and engine.

The important property is that a typing mistake fails at *load* time, not at
simulation time. An environment that pairs a Metal target with a CUDA-only engine
is rejected by name with a reason, rather than silently producing a modelled
number for hardware that cannot run the workload.

Edge entries additionally carry a ``runtime`` because on edge the SDK is part of
the system identity: the same Snapdragon through QNN/HTP and through a LiteRT GPU
delegate are different measurements.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from paretoplanner.edge.capabilities import EdgeRuntime
from paretoplanner.evidence.stack import DeviceKind, NumericsSpec, RuntimeStack
from paretoplanner.targets import ISA, TARGETS, QuantId  # noqa: F401 - re-exported
from paretoplanner.targets import get as get_target
from paretoplanner.targets.backends import resolve as resolve_backend


class EdgeDevice(BaseModel):
    """One edge/mobile device in an environment."""

    target: str = Field(description="targets key, e.g. apple/m3-max")
    count: int = Field(default=1, ge=1)
    runtime: EdgeRuntime = EdgeRuntime.LITERT_LM
    backend: str | None = Field(
        default=None, description="SDK backend name: cpu|gpu|npu (from Backend.get_name)"
    )
    #: The numerical recipe, recorded structurally. A bare "w4a16" string hid
    #: that an NPU and a GPU run *different functions* under the same label.
    numerics: NumericsSpec = Field(default_factory=NumericsSpec)
    device_kind: DeviceKind | None = None
    #: True only for an exact SKU. A ``family`` device may be a different OEM
    #: variant, so it cannot claim the target's identity.
    is_exact_target: bool = False
    #: Observed host capability. Left None when unknown; a simulator must not
    #: assume a backend works just because the datasheet lists it.
    host_supports_backend: bool | None = None

    @model_validator(mode="after")
    def _runtime_matches_target(self) -> EdgeDevice:
        target = get_target(self.target)
        if self.runtime is EdgeRuntime.LITERT_LM:
            if self.backend is None:
                raise ValueError(
                    f"{self.target}: runtime=litert-lm requires an explicit backend "
                    "(cpu|gpu|npu); the default is platform-dependent"
                )
            if self.backend.lower() == "npu" and target.isa is not ISA.NPU:
                raise ValueError(
                    f"{self.target}: NPU backend on a {target.isa.value} target. "
                    "LiteRT NPU is Android/Intel-OpenVINO only"
                )
        if self.runtime is EdgeRuntime.QAI_HUB and self.device_kind is None:
            raise ValueError(f"{self.target}: runtime=qai-hub requires device_kind")
        if self.host_supports_backend is False and self.backend is not None:
            raise ValueError(
                f"{self.target}: backend '{self.backend}' is not available on "
                "this host; probe it with edge.capabilities rather than declaring it"
            )
        return self

    def runtime_stack(self) -> RuntimeStack:
        # Qualcomm documents that proxy metrics are always collected on the NPU,
        # so the stack fills that in rather than making every caller remember a
        # rule the vendor already guarantees.
        compute_unit = None
        if self.device_kind is DeviceKind.PROXY:
            compute_unit = "npu"
        return RuntimeStack(
            runtime=self.runtime,
            litert_backend=self.backend,
            device_kind=self.device_kind,
            compute_unit=compute_unit,
            numerics=self.numerics,
            is_exact_target=self.is_exact_target,
        )


class RackNode(BaseModel):
    """One node class in a rack."""

    target: str
    count: int = Field(default=1, ge=1)
    engine: str = "vllm"
    quant: QuantId | None = None
    numerics: NumericsSpec = Field(default_factory=NumericsSpec)
    gpus_per_node: int = Field(default=1, ge=1)
    tp_degree: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _tp_fits(self) -> RackNode:
        target = get_target(self.target)
        if self.tp_degree > self.gpus_per_node:
            raise ValueError(
                f"{self.target}: tp_degree={self.tp_degree} exceeds "
                f"gpus_per_node={self.gpus_per_node}"
            )
        if not target.has_silicon:
            raise ValueError(
                f"{self.target}: target is arch_ready (no silicon), so it cannot be "
                "the basis of a rack node"
            )
        verdict = resolve_backend(target, self.engine, self.quant)
        if not verdict.compatible:
            raise ValueError(f"{self.target}: {verdict.reason}")
        return self


class EnvironmentCost(BaseModel):
    """Cost basis. The two models are not interchangeable."""

    model: Literal["cloud_opex", "sovereign_capex"]
    capex_usd: float | None = Field(default=None, ge=0)
    amortization_months: int | None = Field(default=None, ge=1)
    power_kw: float | None = Field(default=None, ge=0)
    pue: float = Field(default=1.2, ge=1.0)
    electricity_usd_per_kwh: float | None = Field(default=None, ge=0)
    utilization_pct: float = Field(default=70.0, ge=0, le=100)

    @model_validator(mode="after")
    def _capex_fields(self) -> EnvironmentCost:
        if self.model == "sovereign_capex":
            missing = [
                name
                for name, value in (
                    ("capex_usd", self.capex_usd),
                    ("amortization_months", self.amortization_months),
                )
                if value is None
            ]
            if missing:
                raise ValueError(
                    f"sovereign_capex requires {missing}; amortised hardware cost "
                    "cannot be derived from a per-hour rate"
                )
        return self


class _EnvironmentBase(BaseModel):
    name: str = Field(min_length=1)
    description: str = ""
    cost: EnvironmentCost | None = None


class EdgeEnvironment(_EnvironmentBase):
    kind: Literal["edge"] = "edge"
    devices: list[EdgeDevice] = Field(min_length=1)

    @property
    def total_devices(self) -> int:
        return sum(d.count for d in self.devices)


class RackEnvironment(_EnvironmentBase):
    kind: Literal["rack"] = "rack"
    nodes: list[RackNode] = Field(min_length=1)
    network: dict[str, str] = Field(default_factory=dict)
    #: Host CPU/memory/NIC overhead multiplier on top of accelerator TDP.
    host_power_overhead: float = Field(default=1.15, ge=1.0, le=2.0)

    @property
    def total_gpus(self) -> int:
        return sum(n.count * n.gpus_per_node for n in self.nodes)

    @property
    def derived_it_power_kw(self) -> float:
        """Derived IT power (kW): sum(node_gpus * target.power_w) * host_overhead."""
        accel_w = sum(
            n.count * n.gpus_per_node * get_target(n.target).power_w for n in self.nodes
        )
        return (accel_w / 1000.0) * self.host_power_overhead

    @property
    def effective_power_kw(self) -> float:
        """Declared power_kw if supplied, otherwise derived IT power."""
        if self.cost is not None and self.cost.power_kw is not None:
            return self.cost.power_kw
        return self.derived_it_power_kw

    def power_warnings(self, *, tolerance_pct: float = 25.0) -> list[str]:
        """Warn if a manual ``cost.power_kw`` deviates >25% from derived TDP power.

        Guards Gemini review finding #8 (where a hand-typed 92 kW rack was ~2x
        above the sum of its GPU TDPs).
        """
        if self.cost is None or self.cost.power_kw is None:
            return []
        derived = self.derived_it_power_kw
        if derived <= 0:
            return []
        delta_pct = abs(self.cost.power_kw - derived) / derived * 100.0
        if delta_pct > tolerance_pct:
            return [
                f"declared power_kw={self.cost.power_kw:.1f} kW deviates "
                f"{delta_pct:.1f}% from derived IT power ({derived:.1f} kW)"
            ]
        return []


Environment = Annotated[
    EdgeEnvironment | RackEnvironment, Field(discriminator="kind")
]


class EnvironmentFile(BaseModel):
    """Top-level YAML document, discriminated on ``kind``."""

    kind: Literal["edge", "rack"]
    name: str
    description: str = ""
    devices: list[EdgeDevice] | None = None
    nodes: list[RackNode] | None = None
    network: dict[str, str] = Field(default_factory=dict)
    cost: EnvironmentCost | None = None

    def resolve(self) -> EdgeEnvironment | RackEnvironment:
        if self.kind == "edge":
            if not self.devices:
                raise ValueError("kind=edge requires a non-empty 'devices' list")
            return EdgeEnvironment(
                name=self.name,
                description=self.description,
                devices=self.devices,
                cost=self.cost,
            )
        if not self.nodes:
            raise ValueError("kind=rack requires a non-empty 'nodes' list")
        return RackEnvironment(
            name=self.name,
            description=self.description,
            nodes=self.nodes,
            network=self.network,
            cost=self.cost,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> EdgeEnvironment | RackEnvironment:
        data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data).resolve()


def load_environment(path: str | Path) -> EdgeEnvironment | RackEnvironment:
    return EnvironmentFile.from_yaml(path)


__all__ = [
    "EdgeDevice",
    "EdgeEnvironment",
    "Environment",
    "EnvironmentCost",
    "EnvironmentFile",
    "RackEnvironment",
    "RackNode",
    "load_environment",
]
