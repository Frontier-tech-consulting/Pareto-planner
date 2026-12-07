"""Pure Qovery deployment renderer from a validated :class:`HybridEnvironment` (Spec 13, ticket #4).

Qovery has **no repository manifest** (``qovery.yaml`` does not exist). Configuration lives in
Qovery itself via OpenTofu / Terraform (``qovery/qovery``) or CLI/API/SDK. This module is the pure
projection seam: it maps ``HybridEnvironment`` (+ optional S2.1 ``KVPlan`` / ``HandoffBreakEven``)
into a declarative :class:`QoveryDeploymentSpec` (subclass of :class:`BaseDeploymentSpec`) using
typed definitions from :mod:`paretoplanner.deploy.catalogue` and
:mod:`paretoplanner.deploy.runtimes`.

Zero I/O, zero vendor branches in ``simulate/`` or ``planner/``, and fail-closed on named reasons.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from paretoplanner.deploy.base import BaseDeploymentSpec
from paretoplanner.deploy.catalogue import (
    MachineSpec,
    derive_host_resources_per_gpu,
    lookup_gpu_catalogue,
)
from paretoplanner.deploy.runtimes import (
    DEFAULT_DATA_PLANE_RUNTIME,
    KEDA_DEMAND_SIGNALS,
    resolve_serving_runtime,
)
from paretoplanner.environments import EnvironmentMode, HybridEnvironment
from paretoplanner.runtime.kv_cache import HandoffBreakEven, KVPlan, Provenance
from paretoplanner.targets import get as get_target

WorkloadProfile = Literal["general", "prefix_heavy", "max_throughput"]


class QoveryRenderError(ValueError):
    """Named fail-closed rejection when an environment cannot be deployed safely."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {message}")


class QoveryGpuPoolSpec(BaseModel):
    """One Qovery cluster GPU node-pool entry derived from a :class:`RackNode`."""

    model_config = ConfigDict(frozen=True)

    node_pool_name: str
    target_key: str
    gpu_vendor: str
    gpu_resource_key: str
    cloud_instance_families: tuple[str, ...]
    gpus_per_node: int = Field(ge=1)
    total_gpus: int = Field(ge=1)
    spot_enabled: bool
    provenance: Provenance = "vendor_claim"


class QoveryServiceSpec(BaseModel):
    """One Qovery container service (serving pool or data-plane service)."""

    model_config = ConfigDict(frozen=True)

    name: str
    role: Literal["prefill", "decode", "collocated", "data_plane"]
    node_pool: Literal["gpu", "stable"]
    image_name: str
    image_tag: str
    arguments: tuple[str, ...] = ()
    cpu_millicores: int = Field(ge=100)
    memory_mb: int = Field(ge=128)
    gpu_count: int = Field(ge=0)
    ephemeral_storage_gib: int = Field(default=30, ge=1)
    min_running_instances: int = Field(ge=0)
    max_running_instances: int = Field(ge=1)
    health_check_path: str
    health_check_port: int = Field(ge=1)
    openai_endpoints: tuple[str, ...] = ()
    env_aliases: dict[str, str] = Field(default_factory=dict)
    autoscaling_signals: tuple[str, ...] = ()
    provenance: Provenance = "modelled"


class QoveryJobSpec(BaseModel):
    """One scheduled Qovery job (runs on the tainted ``cronjob`` node pool)."""

    model_config = ConfigDict(frozen=True)

    name: str
    node_pool: Literal["cronjob"] = "cronjob"
    schedule_cron: str
    image_name: str
    image_tag: str = DEFAULT_DATA_PLANE_RUNTIME.pinned_tag
    vcpu_count: int = Field(ge=1)
    ram_gb: float = Field(gt=0.0)
    nvme_gb: float = Field(ge=0.0)


class QoveryEdgeCascadeSpec(BaseModel):
    """Client-side edge delegation metadata + WAN gateway alias (not deployed as a pod)."""

    model_config = ConfigDict(frozen=True)

    edge_target: str
    runtime: str
    backend: str | None
    wan_rtt_ms: float = Field(gt=0.0)
    wan_transfer_gbps: float = Field(gt=0.0)
    wan_usd_per_gb: float = Field(ge=0.0)
    handoff_worth_it: bool | None = None
    handoff_reason: str | None = None
    gateway_alias: str = "CLOUD_GATEWAY_URL"


class QoveryDeploymentSpec(BaseDeploymentSpec):
    """Complete declarative Qovery deployment plan projected from :class:`HybridEnvironment`."""

    gpu_pools: tuple[QoveryGpuPoolSpec, ...]
    services: tuple[QoveryServiceSpec, ...]
    jobs: tuple[QoveryJobSpec, ...]
    edge_cascade: QoveryEdgeCascadeSpec

    @property
    def gpu_services(self) -> tuple[QoveryServiceSpec, ...]:
        """Return only the GPU-scheduled serving services in this plan."""
        return tuple(s for s in self.services if s.node_pool == "gpu")


def render_qovery_spec(
    env: HybridEnvironment,
    *,
    kv_plan: KVPlan | None = None,
    handoff: HandoffBreakEven | None = None,
    workload_profile: WorkloadProfile = "general",
    environment_mode: EnvironmentMode = EnvironmentMode.PRODUCTION,
    byok: bool | None = None,
    require_kv_handoff: bool = False,
    model_id: str | None = None,
    machine_override: MachineSpec | None = None,
) -> QoveryDeploymentSpec:
    """Pure, deterministic projection from a validated :class:`HybridEnvironment` to Qovery.

    Args:
        env: Validated hybrid environment (edge tier + cloud tier + data plane + WAN link).
        kv_plan: Optional S2.1 :class:`KVPlan` for the cloud tier; ``vram_oom`` fails closed.
        handoff: Optional S2.1 :class:`HandoffBreakEven`; ``incompatible_kv_geometry`` fails closed
            when ``require_kv_handoff=True``, otherwise switches the cascade to raw-token re-prefill.
        workload_profile: Workload hint (``general`` | ``prefix_heavy`` | ``max_throughput``).
        environment_mode: Lifecycle mode from :class:`~paretoplanner.environments.EnvironmentMode`.
        byok: Force BYOK cluster mode; inferred ``True`` for ``sovereign_capex`` environments.
        require_kv_handoff: Fail closed on ``incompatible_kv_geometry`` instead of falling back.
        model_id: Optional served HuggingFace model ID appended as ``--model <id>``.
        machine_override: Optional :class:`MachineSpec` overriding the default catalogue VM shape.

    Returns:
        A :class:`QoveryDeploymentSpec` ready for Qovery SDK/CLI/Helm/OpenTofu emission.

    Raises:
        QoveryRenderError: On ``vram_oom``, ``unsupported_managed_gpu_vendor``,
            ``incompatible_kv_geometry`` (when required), or ``unsupported_runtime_target``.
    """
    if kv_plan is not None and kv_plan.feasibility == "vram_oom":
        raise QoveryRenderError(
            "vram_oom",
            f"cloud tier {env.cloud_tier.name!r} cannot fit weights + >=1 KV block; "
            "refusing to emit an unschedulable Qovery spec",
        )

    warnings: list[str] = []
    if handoff is not None and handoff.reason == "incompatible_kv_geometry":
        if require_kv_handoff:
            raise QoveryRenderError(
                "incompatible_kv_geometry",
                "edge SLM and server reasoning model have incompatible KV geometry/kv_bits",
            )
        warnings.append(
            "incompatible_kv_geometry: cascade configured for raw-token re-prefill (no KV reuse)"
        )

    is_byok = (
        byok if byok is not None else (env.cost is not None and env.cost.model == "sovereign_capex")
    )
    spot_ok = env.cost is None or env.cost.model == "cloud_opex"

    gpu_pools: list[QoveryGpuPoolSpec] = []
    services: list[QoveryServiceSpec] = []

    data_svc_name = f"{env.name}-data-plane"
    dp_runtime = DEFAULT_DATA_PLANE_RUNTIME
    services.append(
        QoveryServiceSpec(
            name=data_svc_name,
            role="data_plane",
            node_pool="stable",
            image_name=dp_runtime.image_name,
            image_tag=dp_runtime.pinned_tag,
            cpu_millicores=min(int(env.data_plane.vcpu_count * 1000), 2000),
            memory_mb=min(int(env.data_plane.ram_gb * 1000), 4096),
            gpu_count=0,
            ephemeral_storage_gib=10,
            min_running_instances=1,
            max_running_instances=2,
            health_check_path=dp_runtime.health_check_path,
            health_check_port=dp_runtime.default_port,
            provenance=env.data_plane.provenance,
        )
    )

    multi_node = len(env.cloud_tier.nodes) > 1
    for idx, node in enumerate(env.cloud_tier.nodes):
        target = get_target(node.target)
        if target.vendor != "nvidia" and not is_byok:
            raise QoveryRenderError(
                "unsupported_managed_gpu_vendor",
                f"{node.target} (vendor={target.vendor!r}) requires a BYOK Qovery cluster "
                "(set byok=True or cost.model=sovereign_capex); managed EKS/AKS pools target nvidia.com/gpu",
            )

        catalogue_entry = lookup_gpu_catalogue(node.target)
        total_node_gpus = node.count * node.gpus_per_node
        max_replicas = math.floor(total_node_gpus / node.tp_degree)

        gpu_pools.append(
            QoveryGpuPoolSpec(
                node_pool_name=f"gpu-{target.slug}-{idx}",
                target_key=node.target,
                gpu_vendor=catalogue_entry.gpu_vendor,
                gpu_resource_key=catalogue_entry.gpu_resource_key,
                cloud_instance_families=catalogue_entry.instance_families,
                gpus_per_node=node.gpus_per_node,
                total_gpus=total_node_gpus,
                spot_enabled=spot_ok,
                provenance=catalogue_entry.provenance,
            )
        )

        try:
            rt_spec = resolve_serving_runtime(node.engine, target.vendor)
        except ValueError as exc:
            reason = str(exc).split(":", 1)[0]
            raise QoveryRenderError(reason, str(exc)) from exc

        if workload_profile == "prefix_heavy" and node.engine == "vllm":
            warnings.append(
                f"node {node.target}: workload_profile=prefix_heavy favours sglang RadixAttention over vllm"
            )
        if node.engine == "sglang" and kv_plan is not None and kv_plan.max_concurrent_sequences > 0:
            warnings.append(
                f"node {node.target}: verify SGLang state-cache cap >= max_concurrent_sequences={kv_plan.max_concurrent_sequences}"
            )

        role: Literal["prefill", "decode", "collocated"]
        if not multi_node:
            role = "collocated"
        elif idx == 0:
            role = "prefill"
        else:
            role = "decode"

        args: list[str] = [
            "--tensor-parallel-size",
            str(node.tp_degree),
            "--port",
            str(rt_spec.default_port),
        ]
        if model_id:
            args = ["--model", model_id, *args]
        if kv_plan is not None:
            args.extend(["--block-size", str(kv_plan.spec.block_size)])
            if kv_plan.spec.kv_bits == 8:
                args.extend(["--kv-cache-dtype", "fp8"])

        cpu_per_gpu, mem_per_gpu = derive_host_resources_per_gpu(
            node.target, machine=machine_override
        )
        services.append(
            QoveryServiceSpec(
                name=f"{env.name}-{role}-{idx}",
                role=role,
                node_pool="gpu",
                image_name=rt_spec.image_for_vendor(target.vendor),
                image_tag=rt_spec.pinned_tag,
                arguments=tuple(args),
                cpu_millicores=cpu_per_gpu * node.tp_degree,
                memory_mb=mem_per_gpu * node.tp_degree,
                gpu_count=node.tp_degree,
                ephemeral_storage_gib=40,
                min_running_instances=1,
                max_running_instances=max_replicas,
                health_check_path=rt_spec.health_check_path,
                health_check_port=rt_spec.default_port,
                openai_endpoints=rt_spec.openai_endpoints,
                env_aliases={"DATA_PLANE_ENDPOINT": f"{data_svc_name}.internal"},
                autoscaling_signals=KEDA_DEMAND_SIGNALS,
                provenance=kv_plan.provenance if kv_plan is not None else "modelled",
            )
        )

    jobs = (
        QoveryJobSpec(
            name=f"{env.name}-dlt-sync",
            schedule_cron="0 */6 * * *",
            image_name=dp_runtime.image_name,
            image_tag=dp_runtime.pinned_tag,
            vcpu_count=env.data_plane.vcpu_count,
            ram_gb=env.data_plane.ram_gb,
            nvme_gb=env.data_plane.nvme_gb,
        ),
    )

    primary_edge = env.edge_tier.devices[0]
    cascade = QoveryEdgeCascadeSpec(
        edge_target=primary_edge.target,
        runtime=primary_edge.runtime.value,
        backend=primary_edge.backend,
        wan_rtt_ms=env.wan_link.wan_rtt_ms,
        wan_transfer_gbps=env.wan_link.wan_transfer_gbps,
        wan_usd_per_gb=env.wan_link.wan_usd_per_gb,
        handoff_worth_it=handoff.worth_handoff if handoff is not None else None,
        handoff_reason=handoff.reason if handoff is not None else None,
    )

    return QoveryDeploymentSpec(
        project_name=env.name,
        environment_name=f"{env.name}-{environment_mode.value.lower()}",
        environment_mode=environment_mode,
        cluster_name=env.cloud_tier.name,
        byok_required=is_byok,
        gpu_pools=tuple(gpu_pools),
        services=tuple(services),
        jobs=jobs,
        edge_cascade=cascade,
        warnings=tuple(warnings),
        provenance=kv_plan.provenance if kv_plan is not None else "modelled",
    )


__all__ = [
    "QoveryDeploymentSpec",
    "QoveryEdgeCascadeSpec",
    "QoveryGpuPoolSpec",
    "QoveryJobSpec",
    "QoveryRenderError",
    "QoveryServiceSpec",
    "WorkloadProfile",
    "render_qovery_spec",
]
