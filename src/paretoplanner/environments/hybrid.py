"""Hybrid environment spec: data plane + edge tier + cloud tier + WAN hop (Spec 13, ticket #4).

Composes the three execution planes that an edge-to-cloud delegation product spans:

* ``edge_tier`` (:class:`EdgeEnvironment`) — on-device small specialised model (SLM) or draft tier.
* ``cloud_tier`` (:class:`RackEnvironment`) — server reasoning-model tier (HBM + host RAM + NVMe).
* ``data_plane`` (:class:`DataNode`) — CPU / RAM / NVMe tier carrying ETL / feature ingestion and
  acting as the host/disk spill tiers priced by :mod:`paretoplanner.runtime.kv_cache`.
* ``wan_link`` (:class:`WanLink`) — the single WAN hop between edge and cloud, supplying
  ``wan_rtt_ms``, ``wan_transfer_gbps``, and ``wan_usd_per_gb`` to :func:`handoff_break_even`.

Every numeric field carries its unit in its name and uses SI gigabytes (``1 GB = 1e9 B``).
Invalid configurations fail at load time with a named reason — never silently at simulation time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from paretoplanner.environments._models import (
    EdgeEnvironment,
    RackEnvironment,
    _EnvironmentBase,
)
from paretoplanner.runtime.kv_cache import (
    USABLE_VRAM_FRACTION,
    KVBlockSpec,
    KVPlan,
    Provenance,
    plan_kv,
)
from paretoplanner.targets import get as get_target


class DataNode(BaseModel):
    """Data-plane compute and memory/storage hierarchy (CPU, RAM, NVMe, ETL throughput).

    Supplies both the ingestion/ETL throughput for Amdahl staging and the host-RAM / NVMe tier
    capacities and sustained transfer rates that S2.1's :func:`tier_break_even` prices.

    Attributes:
        name: Human-readable node label (for example ``"dlt-ingest"``).
        engine: Data-pipeline tool label (for example ``"dlt"``).
        vcpu_count: Allocated virtual CPUs (``>= 1``).
        ram_gb: Host RAM capacity in decimal GB (``> 0``).
        nvme_gb: Local NVMe storage capacity in decimal GB (``>= 0``).
        throughput_rows_s: Sustained ETL throughput in rows/s (``> 0``).
        throughput_mb_s: Sustained ETL payload throughput in MB/s (``> 0``).
        ram_transfer_gbps: Sustained GPU↔host-RAM link bandwidth in GB/s (``> 0``; default 25.0).
        nvme_transfer_gbps: Sustained NVMe read bandwidth in GB/s (``> 0``; default 3.5).
        pipelines: The declared ETL pipelines this node runs
            (:class:`paretoplanner.dataplane.spec.PipelineSpec`). This is where "which corpus, from
            where, in which format" lives, so a different model or post-training benchmark is a
            declaration change rather than a code change.
        provenance: Trust tier of the hardware/throughput figures (default ``"modelled"``).
    """

    name: str = Field(default="data-plane", min_length=1)
    engine: str = Field(default="dlt", min_length=1)
    vcpu_count: int = Field(ge=1)
    ram_gb: float = Field(gt=0.0)
    nvme_gb: float = Field(ge=0.0)
    throughput_rows_s: float = Field(gt=0.0)
    throughput_mb_s: float = Field(gt=0.0)
    ram_transfer_gbps: float = Field(default=25.0, gt=0.0)
    nvme_transfer_gbps: float = Field(default=3.5, gt=0.0)
    pipelines: tuple[Any, ...] = ()
    provenance: Provenance = "modelled"

    @model_validator(mode="after")
    def _validate_pipelines(self) -> DataNode:
        """Coerce each declaration to a ``PipelineSpec`` and reject duplicate destination tables.

        The coercion is a *local* import so ``environments`` does not depend on the data-plane package
        at module load: a bare install prices the ETL stage from this node alone.
        """
        from paretoplanner.dataplane.spec import PipelineSpec

        coerced = tuple(
            PipelineSpec.model_validate(spec) if isinstance(spec, dict) else spec
            for spec in self.pipelines
        )
        for spec in coerced:
            if not isinstance(spec, PipelineSpec):
                raise ValueError(
                    f"invalid_pipeline_declaration: expected a pipeline mapping, got {type(spec).__name__}"
                )
        tables = [spec.table_name for spec in coerced]
        duplicates = sorted({name for name in tables if tables.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"duplicate_pipeline_table: several pipelines write {duplicates}; "
                "declare one table per pipeline"
            )
        self.pipelines = coerced
        return self

    def pipeline_specs(self) -> tuple[Any, ...]:
        """The declared pipelines, as :class:`~paretoplanner.dataplane.spec.PipelineSpec` objects."""
        return tuple(self.pipelines)

    def describe_pipelines(self) -> tuple[str, ...]:
        """One audit string per declared pipeline, or empty when the node declares none."""
        return tuple(
            spec.describe() if hasattr(spec, "describe") else repr(spec) for spec in self.pipelines
        )

    def kv_tiers(self) -> tuple[tuple[str, float, float], ...]:
        """Return ``(tier_name, capacity_gb, transfer_gbps)`` tuples for :func:`plan_kv`."""
        return (
            ("host-ram", self.ram_gb, self.ram_transfer_gbps),
            ("nvme", self.nvme_gb, self.nvme_transfer_gbps),
        )

    def etl_lowered_plan(self, *, run: Any | None = None) -> Any:
        """Price this node's ``StageIntent.ETL`` (S2.3 step 6).

        The ETL stage is not lowered through the ISA registry — no GPU capability answers "how fast can
        this host ingest a corpus" — so it resolves through
        :data:`paretoplanner.dataplane.lowering.DATA_PLANE_REGISTRY`, which returns the same
        :class:`~paretoplanner.targets.dsl_lowering.LoweredPlan` type the kernel seams produce.

        Args:
            run: An optional measured
                :class:`~paretoplanner.dataplane.run.EtlRun`. Supplying one prices the plan from the
                measurement (``provenance="measured"``, real ``eff_bw``/``eff_flops``); omitting it
                labels the plan ``modelled`` and assumes the declared throughput is achieved.

        Returns:
            A :class:`LoweredPlan` for ``StageIntent.ETL``.

        Raises:
            LoweringMissError: When the node declares no sustained throughput, so no data-plane plugin
                can price it.
        """
        from paretoplanner.dataplane.lowering import etl_lowered_plan

        return etl_lowered_plan(self, run=run)


class WanLink(BaseModel):
    """Single WAN hop connecting the edge tier and the cloud tier.

    ``wan_rtt_ms`` is required and never silently defaulted: an unpriced network hop makes
    edge-to-cloud latency and handoff break-even estimates meaningless.

    Attributes:
        wan_rtt_ms: One-way/round-trip network latency floor in ms (``> 0``, required).
        wan_transfer_gbps: Sustained WAN bandwidth in GB/s (``> 0``, required).
        wan_usd_per_gb: Egress/transfer cost in USD per GB (``>= 0``, default 0.0).
        provenance: Trust tier of the link figures (default ``"vendor_claim"``).
    """

    wan_rtt_ms: float
    wan_transfer_gbps: float
    wan_usd_per_gb: float = 0.0
    provenance: Provenance = "vendor_claim"

    @model_validator(mode="after")
    def _validate_link(self) -> WanLink:
        if self.wan_rtt_ms <= 0:
            raise ValueError(f"invalid_wan_rtt_ms: wan_rtt_ms must be > 0, got {self.wan_rtt_ms!r}")
        if self.wan_transfer_gbps <= 0:
            raise ValueError(
                "invalid_wan_transfer_gbps: wan_transfer_gbps must be > 0, "
                f"got {self.wan_transfer_gbps!r}"
            )
        if self.wan_usd_per_gb < 0:
            raise ValueError(
                f"invalid_wan_usd_per_gb: wan_usd_per_gb must be >= 0, got {self.wan_usd_per_gb!r}"
            )
        return self


class HybridEnvironment(_EnvironmentBase):
    """Validated composition of edge tier + cloud tier + data plane + single WAN hop.

    Exposes the tier capacities and link bandwidths that :mod:`paretoplanner.runtime.kv_cache`
    prices, while keeping ``simulate/`` free of hybrid or deployment branches.
    """

    kind: Literal["hybrid"] = "hybrid"
    edge_tier: EdgeEnvironment
    cloud_tier: RackEnvironment
    data_plane: DataNode
    wan_link: WanLink

    @model_validator(mode="after")
    def _validate_planes(self) -> HybridEnvironment:
        if self.kind != "hybrid":
            raise ValueError(f"invalid_hybrid_kind: expected 'hybrid', got {self.kind!r}")
        if not self.edge_tier.devices:
            raise ValueError("empty_tier: edge_tier must contain at least one device")
        if not self.cloud_tier.nodes:
            raise ValueError("empty_tier: cloud_tier must contain at least one node")
        return self

    @property
    def total_edge_devices(self) -> int:
        """Total edge device count across ``edge_tier``."""
        return self.edge_tier.total_devices

    @property
    def total_cloud_gpus(self) -> int:
        """Total GPU count across ``cloud_tier``."""
        return self.cloud_tier.total_gpus

    @property
    def wan_rtt_ms(self) -> float:
        """WAN round-trip latency in ms (shortcut to ``wan_link.wan_rtt_ms``)."""
        return self.wan_link.wan_rtt_ms

    def kv_tiers(self) -> tuple[tuple[str, float, float], ...]:
        """Memory tiers (host RAM + NVMe) exposed by ``data_plane`` for :func:`plan_kv`."""
        return self.data_plane.kv_tiers()

    def edge_kv_capacity_gb(self, device_index: int = 0) -> float:
        """Total memory capacity (decimal GB) of the selected edge device target."""
        dev = self.edge_tier.devices[device_index]
        return get_target(dev.target).mem_capacity_gb

    def handoff_inputs(self, device_index: int = 0) -> dict[str, Any]:
        """Expose the exact tier & WAN inputs that :func:`handoff_break_even` consumes."""
        return {
            "edge_target": self.edge_tier.devices[device_index].target,
            "edge_kv_capacity_gb": self.edge_kv_capacity_gb(device_index),
            "wan_rtt_ms": self.wan_link.wan_rtt_ms,
            "wan_transfer_gbps": self.wan_link.wan_transfer_gbps,
            "wan_usd_per_gb": self.wan_link.wan_usd_per_gb,
            "provenance": self.wan_link.provenance,
        }

    def cloud_kv_plan(
        self,
        spec: KVBlockSpec,
        weights_gb: float,
        seq_len: int,
        *,
        batch: int = 1,
        prefill_tok_s: float | None = None,
        node_index: int = 0,
        usable_vram_fraction: float = USABLE_VRAM_FRACTION,
        safety_margin: float = 1.0,
        provenance: Provenance = "modelled",
    ) -> KVPlan:
        """Price a cloud node's KV residency and ``data_plane`` spill tiers using S2.1."""
        node = self.cloud_tier.nodes[node_index]
        target = get_target(node.target)
        return plan_kv(
            spec,
            vram_capacity_gb=target.mem_capacity_gb,
            weights_gb=weights_gb,
            seq_len=seq_len,
            batch=batch,
            tiers=self.kv_tiers(),
            prefill_tok_s=prefill_tok_s,
            usable_vram_fraction=usable_vram_fraction,
            safety_margin=safety_margin,
            provenance=provenance,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> HybridEnvironment:
        """Load and validate a ``kind: hybrid`` YAML file (delegates to ``EnvironmentFile``)."""
        from paretoplanner.environments import load_environment

        env = load_environment(path)
        if not isinstance(env, cls):
            raise ValueError(f"{path}: expected kind='hybrid', got kind={env.kind!r}")
        return env


__all__ = [
    "DataNode",
    "HybridEnvironment",
    "WanLink",
]
