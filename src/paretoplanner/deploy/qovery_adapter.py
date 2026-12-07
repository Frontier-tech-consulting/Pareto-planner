"""Qovery execution & IaC adapters built on official SDKs and :class:`BaseOrchestratorAdapter`.

Turns the pure :class:`QoveryDeploymentSpec` into:

1. **Qovery REST API payloads** (:func:`to_qovery_api_payloads`) matching ``api.qovery.com``
   using :class:`~paretoplanner.environments.EnvironmentMode`.
2. **Qovery Helm payloads** (:func:`to_qovery_helm_payload`) serialized through the official
   Kubernetes Python SDK wrapper (:mod:`paretoplanner.deploy.k8s_wrapper`).
3. **OpenTofu HCL** (:func:`render_qovery_terraform` / :func:`render_opentofu_qovery_hcl`)
   delegated to :mod:`paretoplanner.deploy.opentofu`.
4. **KEDA ScaledObject YAML** (:func:`render_keda_scaled_objects`) delegated to
   :mod:`paretoplanner.deploy.k8s_wrapper`.
5. **Orchestrator adapters** inheriting :class:`BaseOrchestratorAdapter`:
   * :class:`QoverySdkAdapter` — wraps the official ``qovery`` Python SDK
     (``Qovery/qovery-client-python``) when ``paretoplanner[deploy]`` is installed.
   * :class:`QoveryCliAdapter` — wraps ``qovery api`` using the CLI's locally stored session.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from paretoplanner.deploy.base import BaseOrchestratorAdapter
from paretoplanner.deploy.k8s_wrapper import (
    build_keda_scaled_objects_yaml,
    build_vllm_stack_values_yaml,
)
from paretoplanner.deploy.opentofu import render_opentofu_qovery_hcl
from paretoplanner.deploy.qovery import (
    QoveryDeploymentSpec,
    QoveryJobSpec,
    QoveryRenderError,
    QoveryServiceSpec,
    render_qovery_spec,
)
from paretoplanner.environments import EnvironmentMode, HybridEnvironment
from paretoplanner.runtime.kv_cache import HandoffBreakEven, KVPlan

try:
    import qovery as qovery_sdk
    from qovery.api import clusters_api as qovery_clusters_api
    from qovery.api import organization_main_calls_api as qovery_org_api

    QOVERY_SDK_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - exercised by bare CI job
    qovery_sdk = None  # type: ignore[assignment]
    qovery_clusters_api = None  # type: ignore[assignment]
    qovery_org_api = None  # type: ignore[assignment]
    QOVERY_SDK_AVAILABLE = False


def _probe_payload(service: QoveryServiceSpec) -> dict[str, Any]:
    probe = {
        "type": {
            "http": {
                "port": service.health_check_port,
                "scheme": "HTTP",
                "path": service.health_check_path,
            }
        },
        "initial_delay_seconds": 240 if service.node_pool == "gpu" else 15,
        "period_seconds": 15,
        "timeout_seconds": 5,
        "success_threshold": 1,
        "failure_threshold": 10 if service.node_pool == "gpu" else 3,
    }
    return {"readiness_probe": probe, "liveness_probe": probe}


def _container_payload(service: QoveryServiceSpec, *, registry_id: str) -> dict[str, Any]:
    if service.image_tag == "latest":
        raise QoveryRenderError(
            "unpinned_image_tag",
            f"service {service.name!r} uses tag='latest'; Qovery API requires a pinned tag",
        )
    payload: dict[str, Any] = {
        "name": service.name,
        "registry_id": registry_id,
        "image_name": service.image_name,
        "tag": service.image_tag,
        "arguments": list(service.arguments),
        "cpu": service.cpu_millicores,
        "memory": service.memory_mb,
        "min_running_instances": service.min_running_instances,
        "max_running_instances": service.max_running_instances,
        "ports": [
            {
                "internal_port": service.health_check_port,
                "external_port": 443,
                "protocol": "HTTP",
                "publicly_accessible": service.node_pool == "gpu",
                "name": "http",
            }
        ],
        "healthchecks": _probe_payload(service),
    }
    if service.gpu_count > 0:
        payload["gpu"] = service.gpu_count
        payload["ephemeral_storage_in_gib"] = service.ephemeral_storage_gib
    return payload


def _job_payload(job: QoveryJobSpec, *, registry_id: str) -> dict[str, Any]:
    if job.image_tag == "latest":
        raise QoveryRenderError(
            "unpinned_image_tag",
            f"job {job.name!r} uses tag='latest'; Qovery API requires a pinned tag",
        )
    return {
        "name": job.name,
        "cpu": int(job.vcpu_count * 1000),
        "memory": int(job.ram_gb * 1000),
        "max_nb_restart": 1,
        "max_duration_seconds": 1800,
        "schedule": {
            "cronjob": {
                "scheduled_at": job.schedule_cron,
                "arguments": [],
            }
        },
        "source": {
            "image": {
                "registry_id": registry_id,
                "image_name": job.image_name,
                "tag": job.image_tag,
            }
        },
    }


def to_qovery_helm_payload(
    service: QoveryServiceSpec,
    *,
    helm_repository_id: str,
    model_id: str,
    helm_service_id_prefix: str = "helm-z00000000",
    chart_version: str = "0.1.14",
    gpu_resource_key: str = "nvidia.com/gpu",
) -> dict[str, Any]:
    """Build a ``POST /environment/{envId}/helm`` payload using ``vllm-stack`` + Kubernetes SDK.

    Uses :func:`build_vllm_stack_values_yaml` (backed by ``kubernetes.client.V1Toleration`` +
    ``yaml.safe_dump``) and names the override ``override-values.yaml`` so Qovery Engine merges
    rather than replaces the chart's default ``values.yaml``.
    """
    if service.gpu_count < 1:
        raise QoveryRenderError("helm_requires_gpu_service", f"{service.name!r} has gpu_count=0")
    if not helm_repository_id.strip():
        raise QoveryRenderError(
            "missing_helm_repository_id", "helm_repository_id must be non-empty"
        )

    model_slug = "model"
    short_name = "".join(ch for ch in service.name.lower() if ch.isalnum() or ch == "-")[:15].strip(
        "-"
    )
    release_prefix = f"{helm_service_id_prefix}-{short_name}".rstrip("-")
    svc_name = f"{release_prefix}-{model_slug}-engine-service"

    values_yaml = build_vllm_stack_values_yaml(
        service,
        model_id=model_id,
        model_slug=model_slug,
        gpu_resource_key=gpu_resource_key,
    )

    return {
        "name": service.name,
        "description": f"vLLM GPU serving via vllm-stack ({model_id})",
        "timeout_sec": 900,
        "auto_preview": False,
        "auto_deploy": False,
        "source": {
            "helm_repository": {
                "repository": helm_repository_id,
                "chart_name": "vllm-stack",
                "chart_version": chart_version,
            }
        },
        "arguments": [],
        "allow_cluster_wide_resources": False,
        "values_override": {
            "file": {
                "raw": {
                    "values": [
                        {"name": "override-values.yaml", "content": values_yaml},
                    ]
                }
            }
        },
        "ports": [
            {
                "name": "http",
                "internal_port": 80,
                "external_port": 443,
                "protocol": "HTTP",
                "is_default": True,
                "service_name": svc_name,
            }
        ],
    }


@dataclass(frozen=True)
class QoveryApiPlan:
    """Ordered REST API payloads to create and deploy a hybrid environment on Qovery."""

    organization_id: str
    cluster_id: str
    project_payload: dict[str, Any]
    environment_payload: dict[str, Any]
    container_payloads: tuple[dict[str, Any], ...]
    job_payloads: tuple[dict[str, Any], ...]
    env_aliases: tuple[tuple[str, str, str], ...]
    deploy_note: str


def to_qovery_api_payloads(
    spec: QoveryDeploymentSpec,
    *,
    organization_id: str,
    cluster_id: str,
    registry_id: str,
    mode: EnvironmentMode | None = None,
) -> QoveryApiPlan:
    """Translate :class:`QoveryDeploymentSpec` into exact ``api.qovery.com`` JSON payloads."""
    if not organization_id.strip():
        raise QoveryRenderError("missing_organization_id", "organization_id must be non-empty")
    if not cluster_id.strip():
        raise QoveryRenderError("missing_cluster_id", "cluster_id must be non-empty")
    if not registry_id.strip():
        raise QoveryRenderError("missing_registry_id", "registry_id must be non-empty")

    resolved_mode = mode or spec.environment_mode
    containers = tuple(_container_payload(svc, registry_id=registry_id) for svc in spec.services)
    jobs = tuple(_job_payload(job, registry_id=registry_id) for job in spec.jobs)
    aliases: list[tuple[str, str, str]] = []
    for svc in spec.services:
        for key, target_ref in svc.env_aliases.items():
            aliases.append((svc.name, key, target_ref))

    return QoveryApiPlan(
        organization_id=organization_id,
        cluster_id=cluster_id,
        project_payload={
            "name": spec.project_name,
            "description": f"ParetoPlanner hybrid environment ({spec.cluster_name})",
        },
        environment_payload={
            "name": spec.environment_name,
            "mode": resolved_mode.value,
            "cluster": cluster_id,
        },
        container_payloads=containers,
        job_payloads=jobs,
        env_aliases=tuple(aliases),
        deploy_note=(
            f"Deploy order: data_plane -> prefill/collocated -> decode; "
            f"gateway alias={spec.edge_cascade.gateway_alias} "
            f"(wan_rtt_ms={spec.edge_cascade.wan_rtt_ms})"
        ),
    )


def render_qovery_terraform(spec: QoveryDeploymentSpec) -> str:
    """Render OpenTofu-compatible HCL (``>= 1.6``) via :func:`render_opentofu_qovery_hcl`."""
    return render_opentofu_qovery_hcl(spec)


def render_keda_scaled_objects(
    spec: QoveryDeploymentSpec,
    *,
    namespace: str = "default",
    prometheus_address: str = "http://kube-prometheus-stack-prometheus.monitoring:9090",
) -> str:
    """Render KEDA ``ScaledObject`` YAML via :func:`build_keda_scaled_objects_yaml`."""
    return build_keda_scaled_objects_yaml(
        spec.services,
        namespace=namespace,
        prometheus_address=prometheus_address,
    )


def _to_plain_dict(item: Any) -> dict[str, Any]:
    """Convert a ``qovery`` SDK model instance or dict to a plain dictionary."""
    if isinstance(item, dict):
        return item
    if hasattr(item, "to_dict"):
        return dict(item.to_dict())
    return dict(vars(item))


class QoverySdkAdapter(BaseOrchestratorAdapter):
    """Qovery adapter backed by the official ``qovery`` Python SDK (``qovery-client-python``).

    Inherits :class:`BaseOrchestratorAdapter` so callers can swap between Qovery SDK, Qovery CLI,
    AWS, GCP, or On-Premise adapters uniformly. Accepts an injected ``api_client`` or API
    instances for deterministic offline unit testing.
    """

    provider_name: str = "qovery-sdk"

    def __init__(
        self,
        *,
        api_token: str | None = None,
        host: str = "https://api.qovery.com",
        org_api: Any | None = None,
        clusters_api: Any | None = None,
    ) -> None:
        if org_api is not None and clusters_api is not None:
            self._org_api = org_api
            self._clusters_api = clusters_api
            return

        if not QOVERY_SDK_AVAILABLE or qovery_sdk is None:
            raise QoveryRenderError(
                "qovery_sdk_not_installed",
                "qovery Python SDK is not installed; install paretoplanner[deploy]",
            )
        if not api_token:
            raise QoveryRenderError(
                "qovery_missing_token",
                "api_token is required for QoverySdkAdapter (never hardcode tokens in source)",
            )

        cfg = qovery_sdk.Configuration(host=host)
        cfg.api_key["ApiKeyAuth"] = f"Token {api_token}"
        client = qovery_sdk.ApiClient(cfg)
        self._org_api = org_api or qovery_org_api.OrganizationMainCallsApi(client)
        self._clusters_api = clusters_api or qovery_clusters_api.ClustersApi(client)

    def list_organizations(self) -> list[dict[str, Any]]:
        try:
            resp = self._org_api.list_organization()
        except Exception as exc:
            raise QoveryRenderError("qovery_no_organization", str(exc)) from exc
        results = getattr(resp, "results", None)
        if results is None and isinstance(resp, dict):
            results = resp.get("results", [])
        orgs = [_to_plain_dict(item) for item in (results or [])]
        if not orgs:
            raise QoveryRenderError("qovery_no_organization", "no Qovery organizations found")
        return orgs

    def list_ready_clusters(self, organization_id: str) -> list[dict[str, Any]]:
        try:
            resp = self._clusters_api.list_organization_cluster(organization_id)
        except Exception as exc:
            raise QoveryRenderError("qovery_cluster_list_failed", str(exc)) from exc
        results = getattr(resp, "results", None)
        if results is None and isinstance(resp, dict):
            results = resp.get("results", [])
        clusters = [_to_plain_dict(item) for item in (results or [])]
        ready = [c for c in clusters if str(c.get("status", "")).upper() in ("DEPLOYED", "READY")]
        if not ready:
            raise QoveryRenderError(
                "qovery_no_ready_cluster",
                f"organization {organization_id} has no DEPLOYED/READY cluster",
            )
        return ready

    def render_spec(
        self,
        env: HybridEnvironment,
        *,
        kv_plan: KVPlan | None = None,
        handoff: HandoffBreakEven | None = None,
        model_id: str | None = None,
    ) -> QoveryDeploymentSpec:
        return render_qovery_spec(env, kv_plan=kv_plan, handoff=handoff, model_id=model_id)


class QoveryCliAdapter(BaseOrchestratorAdapter):
    """CLI-backed Qovery adapter using ``qovery api`` (no raw token handling).

    Inherits :class:`BaseOrchestratorAdapter` alongside :class:`QoverySdkAdapter`. Uses the
    locally authenticated Qovery CLI session so no credentials ever flow through Python variables.
    """

    provider_name: str = "qovery-cli"

    def __init__(
        self, runner: Callable[[list[str], str | None], tuple[int, str, str]] | None = None
    ) -> None:
        self._runner = runner or self._default_runner

    @staticmethod
    def _default_runner(args: list[str], stdin_data: str | None = None) -> tuple[int, str, str]:
        proc = subprocess.run(
            ["qovery", *args],
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return proc.returncode, proc.stdout, proc.stderr

    def list_organizations(self) -> list[dict[str, Any]]:
        rc, out, err = self._runner(["api", "organization"], None)
        if rc != 0:
            raise QoveryRenderError(
                "qovery_no_organization",
                (err or out).strip() or "qovery api organization failed",
            )
        data = json.loads(out)
        return list(data.get("results", []))

    def list_ready_clusters(self, organization_id: str) -> list[dict[str, Any]]:
        rc, out, err = self._runner(["api", f"organization/{organization_id}/cluster"], None)
        if rc != 0:
            raise QoveryRenderError("qovery_cluster_list_failed", (err or out).strip())
        clusters = json.loads(out).get("results", [])
        ready = [c for c in clusters if c.get("status") in ("DEPLOYED", "READY")]
        if not ready:
            raise QoveryRenderError(
                "qovery_no_ready_cluster",
                f"organization {organization_id} has no DEPLOYED/READY cluster "
                "(create one via qovery demo up or Console)",
            )
        return ready

    def render_spec(
        self,
        env: HybridEnvironment,
        *,
        kv_plan: KVPlan | None = None,
        handoff: HandoffBreakEven | None = None,
        model_id: str | None = None,
    ) -> QoveryDeploymentSpec:
        return render_qovery_spec(env, kv_plan=kv_plan, handoff=handoff, model_id=model_id)


__all__ = [
    "EnvironmentMode",
    "QOVERY_SDK_AVAILABLE",
    "QoveryApiPlan",
    "QoveryCliAdapter",
    "QoverySdkAdapter",
    "render_keda_scaled_objects",
    "render_qovery_terraform",
    "to_qovery_api_payloads",
    "to_qovery_helm_payload",
]
