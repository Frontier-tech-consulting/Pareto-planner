"""Edge: mobile and embedded execution, modelled without needing the hardware.

Two SDKs are wrapped here, both verified against their live documentation and
their installed packages (see ``docs/research/edge-sdk-notes.md``):

* **LiteRT-LM** (``litert-lm-api``) — Google AI Edge's on-device LLM runtime.
  Backend availability is platform-gated at construction (``Backend.NPU()``
  raises on darwin), so capability is *probed*, never declared.
* **Qualcomm AI Hub Workbench** (``qai-hub``) — cloud-hosted device profiling
  through QAIRT/QNN, LiteRT or ONNX Runtime. Its device kinds matter: a *Proxy*
  device is a stand-in, so its numbers are not a measurement of the target.

The layer is deliberately split into capability probing and metric mapping, both
pure and hardware-free, so the whole edge environment can be tested offline
without a 2 GB model download or a phone on the desk.

Capability is reported at an explicit :class:`ProbeLayer`. Construction proves
only that the SDK accepted the arguments — ``GPU()`` builds fine with no driver —
so a record from this module says ``sdk_constructible`` and never claims verified
hardware until :func:`probe_target_device` can execute a real op.
"""

from __future__ import annotations

from paretoplanner.edge.capabilities import (
    DOCUMENTED_BACKENDS,
    LITERT_LM_AVAILABLE,
    QAI_HUB_AVAILABLE,
    BackendProbe,
    CapabilityMatrix,
    EdgeRuntime,
    ExecutionAudit,
    FailureReason,
    HostProfile,
    ProbeLayer,
    backend_name,
    documented_support,
    litert_backend_classes,
    probe_host,
    probe_sdk_constructible,
    probe_target_device,
    qai_hub_compute_units,
    qai_hub_job_types,
)
from paretoplanner.edge.metrics import (
    GraphRole,
    bytes_to_mb,
    metrics_from_litert_benchmark_info,
    metrics_from_litert_published,
    metrics_from_litert_session,
    metrics_from_qai_hub,
    us_to_ms,
)

_SESSION_EXPORTS = frozenset(
    {
        "EnvironmentState",
        "LiteRTSessionConfig",
        "LiteRTSessionResult",
        "TimingSource",
        "capture_environment_state",
        "run_litert_session",
        "verify_target_backend",
    }
)

_QAI_HUB_EXPORTS = frozenset(
    {
        "EdgeToCloudPoint",
        "QaiHubProfileConfig",
        "QaiHubProfileResult",
        "SplitS24ProfileConfig",
        "SplitS24ProfileResult",
        "audit_from_qai_hub_profile",
        "classify_device_kind",
        "edge_to_cloud_strategy",
        "load_qai_hub_token",
        "run_qai_hub_profile",
        "run_split_s24_profile",
    }
)

_DDP_EXPORTS = frozenset(
    {
        "CommandOutput",
        "CommandRunner",
        "DdpDeviceSpec",
        "DdpEdgeConfig",
        "DdpEdgeResult",
        "DdpError",
        "DdpParsedMetrics",
        "SubprocessCommandRunner",
        "build_ddp_submit_command",
        "estimated_ddp_cost_usd",
        "metrics_from_ddp",
        "parse_ddp_benchmark_output",
        "run_ddp_edge_bench",
    }
)


#: QNN artefact symbols, exported lazily for the same reason as the other three groups.
_QNN_EXPORTS: frozenset[str] = frozenset(
    {
        "DEVICE_PROFILES",
        "EDGE_MODELS",
        "MeasuredEdgeRate",
        "QnnAsset",
        "QnnAssetError",
        "QnnDeviceProfile",
        "QnnDlcLoweringPlugin",
        "QnnPreparationReport",
        "device_profile",
        "edge_lowered_plan",
        "edge_models_for",
        "edge_registry",
        "find_edge_model",
        "prepare_onnx_for_qnn",
        "probe_qnn_asset",
    }
)


def __getattr__(name: str):
    """Lazily expose session, QAI Hub, DDP and QNN symbols to avoid an evidence<->edge import cycle."""
    if name in _SESSION_EXPORTS:
        from paretoplanner.edge import session

        return getattr(session, name)
    if name in _QAI_HUB_EXPORTS:
        from paretoplanner.edge import qai_hub_runner

        return getattr(qai_hub_runner, name)
    if name in _QNN_EXPORTS:
        from paretoplanner.edge import qnn_dlc

        return getattr(qnn_dlc, name)
    if name in _DDP_EXPORTS:
        from paretoplanner.edge import ddp_runner

        return getattr(ddp_runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "backend_name",
    "BackendProbe",
    "bytes_to_mb",
    "CapabilityMatrix",
    "device_profile",
    "DEVICE_PROFILES",
    "DOCUMENTED_BACKENDS",
    "documented_support",
    "edge_lowered_plan",
    "EDGE_MODELS",
    "edge_models_for",
    "edge_registry",
    "EdgeRuntime",
    "ExecutionAudit",
    "FailureReason",
    "find_edge_model",
    "GraphRole",
    "HostProfile",
    "litert_backend_classes",
    "LITERT_LM_AVAILABLE",
    "MeasuredEdgeRate",
    "metrics_from_litert_benchmark_info",
    "metrics_from_litert_published",
    "metrics_from_litert_session",
    "metrics_from_qai_hub",
    "prepare_onnx_for_qnn",
    "probe_host",
    "probe_qnn_asset",
    "probe_sdk_constructible",
    "probe_target_device",
    "ProbeLayer",
    "QAI_HUB_AVAILABLE",
    "qai_hub_compute_units",
    "qai_hub_job_types",
    "QnnAsset",
    "QnnAssetError",
    "QnnDeviceProfile",
    "QnnDlcLoweringPlugin",
    "QnnPreparationReport",
    "us_to_ms",
]
