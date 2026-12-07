"""Kubernetes Python SDK wrapper for Helm values and KEDA ``ScaledObject`` YAML (PR #29).

Replaces hand-concatenated YAML string lists with structured ``kubernetes.client`` models
(:class:`V1Toleration`, :class:`V1ObjectMeta`, :meth:`ApiClient.sanitize_for_serialization`)
emitted via :func:`yaml.safe_dump` / :func:`yaml.safe_dump_all`.

Degrades gracefully when the optional ``[deploy]`` extra is not installed
(``KUBERNETES_SDK_AVAILABLE = False``) so bare CI remains green.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import yaml

try:
    from kubernetes import client as k8s_client

    KUBERNETES_SDK_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - exercised by bare CI job
    k8s_client = None  # type: ignore[assignment]
    KUBERNETES_SDK_AVAILABLE = False

if TYPE_CHECKING:
    from paretoplanner.deploy.qovery import QoveryServiceSpec


def _serialize_k8s_obj(obj: Any) -> dict[str, Any]:
    """Serialize a ``kubernetes.client`` model into a plain YAML-safe dict."""
    if KUBERNETES_SDK_AVAILABLE and k8s_client is not None:
        return dict(k8s_client.ApiClient().sanitize_for_serialization(obj))
    raise RuntimeError("kubernetes Python client is not installed; install paretoplanner[deploy]")


def build_gpu_toleration(gpu_resource_key: str = "nvidia.com/gpu") -> dict[str, Any]:
    """Build a Kubernetes ``Toleration`` dict for a GPU-tainted node pool via ``V1Toleration``."""
    if KUBERNETES_SDK_AVAILABLE and k8s_client is not None:
        tol = k8s_client.V1Toleration(
            key=gpu_resource_key,
            operator="Exists",
            effect="NoSchedule",
        )
        return _serialize_k8s_obj(tol)
    return {
        "key": gpu_resource_key,
        "operator": "Exists",
        "effect": "NoSchedule",
    }


def build_object_meta(name: str, *, namespace: str = "default") -> dict[str, Any]:
    """Build a Kubernetes ``ObjectMeta`` dict via ``kubernetes.client.V1ObjectMeta``."""
    if KUBERNETES_SDK_AVAILABLE and k8s_client is not None:
        meta = k8s_client.V1ObjectMeta(name=name, namespace=namespace)
        return _serialize_k8s_obj(meta)
    return {"name": name, "namespace": namespace}


def build_vllm_stack_values_yaml(
    service: QoveryServiceSpec,
    *,
    model_id: str,
    model_slug: str = "model",
    gpu_resource_key: str = "nvidia.com/gpu",
    max_model_len: int = 4096,
) -> str:
    """Serialize ``vllm-stack`` Helm ``override-values.yaml`` using Kubernetes SDK objects + YAML.

    Args:
        service: GPU serving :class:`QoveryServiceSpec`.
        model_id: HuggingFace / vLLM model identifier.
        model_slug: Short Kubernetes-safe model name inside ``servingEngineSpec.modelSpec``.
        gpu_resource_key: Extended resource key (default ``nvidia.com/gpu``).
        max_model_len: Maximum context length passed to vLLM.

    Returns:
        YAML string serialized via :func:`yaml.safe_dump`.
    """
    cpu_req = max(1, service.cpu_millicores // 1000)
    mem_gi = f"{max(2, service.memory_mb // 1024)}Gi"
    toleration = build_gpu_toleration(gpu_resource_key)

    values: dict[str, Any] = {
        "servingEngineSpec": {
            "enableEngine": True,
            "runtimeClassName": "",
            "modelSpec": [
                {
                    "name": model_slug,
                    "enabled": True,
                    "repository": service.image_name,
                    "tag": service.image_tag,
                    "runtimeClassName": "",
                    "modelURL": model_id,
                    "replicaCount": service.min_running_instances,
                    "requestCPU": cpu_req,
                    "requestMemory": mem_gi,
                    "requestGPU": service.gpu_count,
                    "requestGPUType": gpu_resource_key,
                    "shmSize": "2Gi",
                    "pvcStorage": "20Gi",
                    "enableLoRA": False,
                    "vllmConfig": {
                        "enablePrefixCaching": True,
                        "enableChunkedPrefill": True,
                        "maxModelLen": max_model_len,
                        "dtype": "half",
                        "tensorParallelSize": service.gpu_count,
                        "gpuMemoryUtilization": 0.90,
                    },
                    "keda": {"enabled": False},
                    "tolerations": [toleration],
                }
            ],
        },
        "routerSpec": {"enableRouter": False},
        "cacheserverSpec": {"enabled": False},
        "loraAdapters": [],
        "loraController": {"enableLoraController": False},
        "sharedPvcStorage": {"enabled": False},
        "extraObjects": [],
        "grafanaDashboards": {"enabled": False},
        "kube-prometheus-stack": {"enabled": False},
        "prometheus-adapter": {"enabled": False},
    }
    return yaml.safe_dump(values, sort_keys=False)


def build_keda_scaled_objects_yaml(
    services: tuple[QoveryServiceSpec, ...],
    *,
    namespace: str = "default",
    prometheus_address: str = "http://kube-prometheus-stack-prometheus.monitoring:9090",
) -> str:
    """Serialize KEDA ``ScaledObject`` manifests for GPU services using Kubernetes ``V1ObjectMeta``."""
    docs: list[dict[str, Any]] = []
    for svc in services:
        if svc.node_pool != "gpu":
            continue
        docs.append(
            {
                "apiVersion": "keda.sh/v1alpha1",
                "kind": "ScaledObject",
                "metadata": build_object_meta(f"{svc.name}-demand-scaler", namespace=namespace),
                "spec": {
                    "scaleTargetRef": {"name": svc.name},
                    "pollingInterval": 15,
                    "cooldownPeriod": 300,
                    "minReplicaCount": svc.min_running_instances,
                    "maxReplicaCount": svc.max_running_instances,
                    "triggers": [
                        {
                            "type": "prometheus",
                            "metadata": {
                                "serverAddress": prometheus_address,
                                "query": f'sum(vllm:num_requests_waiting{{service="{svc.name}"}})',
                                "threshold": "4",
                            },
                        },
                        {
                            "type": "prometheus",
                            "metadata": {
                                "serverAddress": prometheus_address,
                                "query": f'avg(vllm:kv_cache_usage_perc{{service="{svc.name}"}})',
                                "threshold": "0.75",
                            },
                        },
                    ],
                },
            }
        )
    if not docs:
        return ""
    return yaml.safe_dump_all(docs, sort_keys=False).strip()


__all__ = [
    "KUBERNETES_SDK_AVAILABLE",
    "build_gpu_toleration",
    "build_keda_scaled_objects_yaml",
    "build_object_meta",
    "build_vllm_stack_values_yaml",
]
