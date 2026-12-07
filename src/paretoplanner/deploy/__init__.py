"""Pure deployment renderers, typed GPU/runtime catalogues, and orchestrator adapters.

Renderers sit downstream of ``environments/``, ``runtime/``, and ``simulate/``. They never add
vendor or orchestrator branches inside ``simulate/`` or ``planner/``.
"""

from __future__ import annotations

from paretoplanner.deploy.base import BaseDeploymentSpec, BaseOrchestratorAdapter
from paretoplanner.deploy.catalogue import (
    GPU_CATALOGUE,
    SKYPILOT_CATALOG_V8_DIR,
    SKYPILOT_SUBMODULE_AVAILABLE,
    GpuCatalogueEntry,
    MachineSpec,
    derive_host_resources_per_gpu,
    load_skypilot_catalog_csv,
    load_skypilot_v8_machines,
    lookup_gpu_catalogue,
)
from paretoplanner.deploy.k8s_wrapper import (
    KUBERNETES_SDK_AVAILABLE,
    build_gpu_toleration,
    build_keda_scaled_objects_yaml,
    build_object_meta,
    build_vllm_stack_values_yaml,
)
from paretoplanner.deploy.opentofu import (
    OPENTOFU_AVAILABLE,
    OpenTofuError,
    OpenTofuRunner,
    render_opentofu_qovery_hcl,
)
from paretoplanner.deploy.qovery import (
    QoveryDeploymentSpec,
    QoveryEdgeCascadeSpec,
    QoveryGpuPoolSpec,
    QoveryJobSpec,
    QoveryRenderError,
    QoveryServiceSpec,
    render_qovery_spec,
)
from paretoplanner.deploy.qovery_adapter import (
    QOVERY_SDK_AVAILABLE,
    QoveryApiPlan,
    QoveryCliAdapter,
    QoverySdkAdapter,
    render_keda_scaled_objects,
    render_qovery_terraform,
    to_qovery_api_payloads,
    to_qovery_helm_payload,
)
from paretoplanner.deploy.runtimes import (
    DEFAULT_DATA_PLANE_RUNTIME,
    KEDA_DEMAND_SIGNALS,
    SERVING_RUNTIMES,
    DataPlaneRuntimeSpec,
    ServingRuntimeSpec,
    resolve_serving_runtime,
)

__all__ = [
    "BaseDeploymentSpec",
    "BaseOrchestratorAdapter",
    "DEFAULT_DATA_PLANE_RUNTIME",
    "DataPlaneRuntimeSpec",
    "GPU_CATALOGUE",
    "GpuCatalogueEntry",
    "KEDA_DEMAND_SIGNALS",
    "KUBERNETES_SDK_AVAILABLE",
    "MachineSpec",
    "OPENTOFU_AVAILABLE",
    "OpenTofuError",
    "OpenTofuRunner",
    "QOVERY_SDK_AVAILABLE",
    "QoveryApiPlan",
    "QoveryCliAdapter",
    "QoveryDeploymentSpec",
    "QoveryEdgeCascadeSpec",
    "QoveryGpuPoolSpec",
    "QoveryJobSpec",
    "QoveryRenderError",
    "QoverySdkAdapter",
    "QoveryServiceSpec",
    "SERVING_RUNTIMES",
    "SKYPILOT_CATALOG_V8_DIR",
    "SKYPILOT_SUBMODULE_AVAILABLE",
    "ServingRuntimeSpec",
    "build_gpu_toleration",
    "build_keda_scaled_objects_yaml",
    "build_object_meta",
    "build_vllm_stack_values_yaml",
    "derive_host_resources_per_gpu",
    "load_skypilot_catalog_csv",
    "load_skypilot_v8_machines",
    "lookup_gpu_catalogue",
    "render_keda_scaled_objects",
    "render_opentofu_qovery_hcl",
    "render_qovery_spec",
    "render_qovery_terraform",
    "resolve_serving_runtime",
    "to_qovery_api_payloads",
    "to_qovery_helm_payload",
]
