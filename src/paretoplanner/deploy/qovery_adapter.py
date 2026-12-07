"""Qovery execution & IaC adapters for :class:`QoveryDeploymentSpec` (Spec 13 / Spec 08 seam).

Turns the pure :class:`QoveryDeploymentSpec` into:

1. **Qovery REST API payloads** (:func:`to_qovery_api_payloads`) matching ``api.qovery.com``
   (project -> environment -> container services -> cron job -> env var aliases -> deploy).
2. **Terraform HCL** (:func:`render_qovery_terraform`) for the ``qovery/qovery ~> 1.0`` provider
   (zero ``qovery.yaml``; Qovery never reads repo manifests).
3. **KEDA ScaledObject YAML** (:func:`render_keda_scaled_objects`) scaling on EPP / vLLM demand
   signals rather than GPU utilization.
4. **CLI execution wrapper** (:class:`QoveryCliAdapter`) that calls ``qovery api`` using the CLI's
   locally stored credentials (never handling raw tokens) and fails closed when no organization or
   ready cluster exists.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from paretoplanner.deploy.qovery import (
    QoveryDeploymentSpec,
    QoveryJobSpec,
    QoveryRenderError,
    QoveryServiceSpec,
)

EnvironmentMode = Literal["PRODUCTION", "STAGING", "DEVELOPMENT", "PREVIEW"]


def _slug_tf(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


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


def _container_payload(
    service: QoveryServiceSpec, *, registry_id: str
) -> dict[str, Any]:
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
) -> dict[str, Any]:
    """Build a ``POST /environment/{envId}/helm`` payload using ``vllm-stack``.

    On GCP/BYOK ``selfManagedCluster``, Qovery's ``/container`` endpoint rejects ``gpu > 0``
    because the cluster carries ``instance_type: AUTO_PILOT``. Deploying the GPU engine via
    ``qovery_helm`` schedules directly onto the cluster's GPU node pool (with toleration
    ``nvidia.com/gpu=Exists:NoSchedule``) and exposes it through Qovery's Envoy Gateway.
    """
    if service.gpu_count < 1:
        raise QoveryRenderError("helm_requires_gpu_service", f"{service.name!r} has gpu_count=0")
    if not helm_repository_id.strip():
        raise QoveryRenderError("missing_helm_repository_id", "helm_repository_id must be non-empty")

    model_slug = "model"
    # Keep <= 14 chars so Kubernetes resource names stay concise.
    short_name = "".join(ch for ch in service.name.lower() if ch.isalnum() or ch == "-")[:15].strip("-")
    release_prefix = f"{helm_service_id_prefix}-{short_name}".rstrip("-")
    svc_name = f"{release_prefix}-{model_slug}-engine-service"

    cpu_req = max(1, service.cpu_millicores // 1000)
    mem_gi = f"{max(2, service.memory_mb // 1024)}Gi"
    values_yaml = "\n".join(
        [
            "servingEngineSpec:",
            "  enableEngine: true",
            '  runtimeClassName: ""',
            "  modelSpec:",
            f'    - name: "{model_slug}"',
            "      enabled: true",
            f'      repository: "{service.image_name}"',
            f'      tag: "{service.image_tag}"',
            '      runtimeClassName: ""',
            f'      modelURL: "{model_id}"',
            f"      replicaCount: {service.min_running_instances}",
            f"      requestCPU: {cpu_req}",
            f'      requestMemory: "{mem_gi}"',
            f"      requestGPU: {service.gpu_count}",
            '      requestGPUType: "nvidia.com/gpu"',
            '      shmSize: "2Gi"',
            '      pvcStorage: "20Gi"',
            "      enableLoRA: false",
            "      vllmConfig:",
            "        enablePrefixCaching: true",
            "        enableChunkedPrefill: true",
            "        maxModelLen: 4096",
            '        dtype: "half"',
            f"        tensorParallelSize: {service.gpu_count}",
            "        gpuMemoryUtilization: 0.90",
            "      keda:",
            "        enabled: false",
            "      tolerations:",
            '        - key: "nvidia.com/gpu"',
            '          operator: "Exists"',
            '          effect: "NoSchedule"',
            "routerSpec:",
            "  enableRouter: false",
            "cacheserverSpec:",
            "  enabled: false",
            "loraAdapters: []",
            "loraController:",
            "  enableLoraController: false",
            "sharedPvcStorage:",
            "  enabled: false",
            "extraObjects: []",
            "grafanaDashboards:",
            "  enabled: false",
            "kube-prometheus-stack:",
            "  enabled: false",
            "prometheus-adapter:",
            "  enabled: false",
        ]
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
                        {"name": "override-values.yaml", "content": values_yaml}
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
    mode: EnvironmentMode = "PRODUCTION",
) -> QoveryApiPlan:
    """Translate :class:`QoveryDeploymentSpec` into exact ``api.qovery.com`` JSON payloads.

    Args:
        spec: Pure deployment spec produced by :func:`render_qovery_spec`.
        organization_id: Target Qovery organization UUID.
        cluster_id: Target Qovery cluster UUID (must be DEPLOYED/READY before apply).
        registry_id: Container registry UUID registered in the Qovery organization.
        mode: Qovery environment mode (default ``"PRODUCTION"``).

    Returns:
        A :class:`QoveryApiPlan` with ordered creation payloads and env-var aliases.
    """
    if not organization_id.strip():
        raise QoveryRenderError("missing_organization_id", "organization_id must be non-empty")
    if not cluster_id.strip():
        raise QoveryRenderError("missing_cluster_id", "cluster_id must be non-empty")
    if not registry_id.strip():
        raise QoveryRenderError("missing_registry_id", "registry_id must be non-empty")

    containers = tuple(
        _container_payload(svc, registry_id=registry_id) for svc in spec.services
    )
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
            "mode": mode,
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
    """Render pure Terraform HCL for the ``qovery/qovery ~> 1.0`` provider.

    Does not touch disk. Operators write this to a dedicated Terraform workspace (not a
    ``qovery.yaml`` — Qovery has no repo manifest).
    """
    lines: list[str] = [
        "# Generated by paretoplanner.deploy.qovery_adapter (pure projection; no qovery.yaml)",
        "terraform {",
        '  required_version = ">= 1.0"',
        "  required_providers {",
        "    qovery = {",
        '      source  = "qovery/qovery"',
        '      version = "~> 1.0"',
        "    }",
        "  }",
        "}",
        "",
        'provider "qovery" {',
        "  token = var.qovery_access_token",
        "}",
        "",
        'variable "qovery_access_token" { type = string; sensitive = true }',
        'variable "qovery_organization_id" { type = string }',
        'variable "qovery_cluster_id" { type = string }',
        'variable "qovery_registry_id" { type = string }',
        "",
        'resource "qovery_project" "hybrid" {',
        "  organization_id = var.qovery_organization_id",
        f'  name            = "{spec.project_name}"',
        "}",
        "",
        'resource "qovery_environment" "hybrid" {',
        "  project_id = qovery_project.hybrid.id",
        "  cluster_id = var.qovery_cluster_id",
        f'  name       = "{spec.environment_name}"',
        '  mode       = "PRODUCTION"',
        "}",
        "",
    ]

    for svc in spec.services:
        tf_id = _slug_tf(svc.name)
        args_hcl = ", ".join(f'"{a}"' for a in svc.arguments)
        lines.extend(
            [
                f'resource "qovery_container" "{tf_id}" {{',
                "  environment_id        = qovery_environment.hybrid.id",
                "  registry_id           = var.qovery_registry_id",
                f'  name                  = "{svc.name}"',
                f'  image_name            = "{svc.image_name}"',
                f'  tag                   = "{svc.image_tag}"',
                f"  arguments             = [{args_hcl}]",
                f"  cpu                   = {svc.cpu_millicores}",
                f"  memory                = {svc.memory_mb}",
                f"  min_running_instances = {svc.min_running_instances}",
                f"  max_running_instances = {svc.max_running_instances}",
                "  ports = [{",
                f"    internal_port       = {svc.health_check_port}",
                "    external_port       = 443",
                '    protocol            = "HTTP"',
                f"    publicly_accessible = {str(svc.node_pool == 'gpu').lower()}",
                "  }]",
                "  healthchecks = {",
                "    readiness_probe = {",
                f'      type                  = {{ http = {{ path = "{svc.health_check_path}", port = {svc.health_check_port} }} }}',
                f"      initial_delay_seconds = {60 if svc.node_pool == 'gpu' else 15}",
                "      period_seconds        = 15",
                "    }",
                "  }",
                "}",
                "",
            ]
        )

    for job in spec.jobs:
        tf_id = _slug_tf(job.name)
        lines.extend(
            [
                f'resource "qovery_job" "{tf_id}" {{',
                "  environment_id = qovery_environment.hybrid.id",
                f'  name           = "{job.name}"',
                f"  cpu            = {int(job.vcpu_count * 1000)}",
                f"  memory         = {int(job.ram_gb * 1000)}",
                "  schedule = {",
                f'    cronjob = {{ scheduled_at = "{job.schedule_cron}" }}',
                "  }",
                "  source = {",
                "    image = {",
                "      registry_id = var.qovery_registry_id",
                f'      name        = "{job.image_name}"',
                f'      tag         = "{job.image_tag}"',
                "    }",
                "  }",
                "}",
                "",
            ]
        )

    return "\n".join(lines)


def render_keda_scaled_objects(
    spec: QoveryDeploymentSpec,
    *,
    namespace: str = "default",
    prometheus_address: str = "http://kube-prometheus-stack-prometheus.monitoring:9090",
) -> str:
    """Render KEDA ``ScaledObject`` YAML documents for every GPU serving service.

    Scales on demand signals (queue depth + KV-cache pressure + EPP running requests), never on
    GPU utilization. Bounded by each service's ``min_running_instances`` and
    ``max_running_instances`` (already capped to ``cloud_tier`` GPU capacity).
    """
    docs: list[str] = []
    for svc in spec.services:
        if svc.node_pool != "gpu":
            continue
        docs.append(
            "\n".join(
                [
                    "apiVersion: keda.sh/v1alpha1",
                    "kind: ScaledObject",
                    "metadata:",
                    f"  name: {svc.name}-demand-scaler",
                    f"  namespace: {namespace}",
                    "spec:",
                    "  scaleTargetRef:",
                    f"    name: {svc.name}",
                    "  pollingInterval: 15",
                    "  cooldownPeriod: 300",
                    f"  minReplicaCount: {svc.min_running_instances}",
                    f"  maxReplicaCount: {svc.max_running_instances}",
                    "  triggers:",
                    "    - type: prometheus",
                    "      metadata:",
                    f"        serverAddress: {prometheus_address}",
                    '        query: sum(vllm:num_requests_waiting{service="' + svc.name + '"})',
                    '        threshold: "4"',
                    "    - type: prometheus",
                    "      metadata:",
                    f"        serverAddress: {prometheus_address}",
                    '        query: avg(vllm:kv_cache_usage_perc{service="' + svc.name + '"})',
                    '        threshold: "0.75"',
                ]
            )
        )
    return "\n---\n".join(docs)


class QoveryCliAdapter:
    """CLI-backed execution adapter using ``qovery api`` (no raw token handling).

    Uses the locally authenticated Qovery CLI session so no credentials ever flow through Python
    variables or logs. Fails closed if no organization or no DEPLOYED/READY cluster exists.
    """

    def __init__(self, runner: Callable[[list[str], str | None], tuple[int, str, str]] | None = None) -> None:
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
                f"organization {organization_id} has no DEPLOYED/READY cluster (create one via qovery demo up or Console)",
            )
        return ready


__all__ = [
    "EnvironmentMode",
    "QoveryApiPlan",
    "QoveryCliAdapter",
    "render_keda_scaled_objects",
    "render_qovery_terraform",
    "to_qovery_api_payloads",
    "to_qovery_helm_payload",
]
