"""Typed ports: the seam every backend adapter plugs into.

One Protocol per layer, a small plugin registry, and a reference mock adapter
that runs the whole pipeline offline — the CI contract is that the mock path
executes end-to-end in under 2 seconds with no GPU and no network.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from paretoplanner.pipeline.data_adapters import DataPipelinePort


class LaunchSpec(BaseModel):
    """Runtime-agnostic serving launch blueprint returned by :meth:`ServingPort.launch`.

    Separates L2 engine knowledge (container image, validated CLI flags, ports, environment
    variables, GPU count, and cache volumes) from L3 process/container spawning, which belongs
    exclusively to an :class:`ExecutionPlane`. Contains zero process or subprocess logic.

    Attributes:
        engine: Serving engine identifier (for example, ``"vllm"`` or ``"sglang"``).
        image: OCI container image reference used by container/cloud planes.
        argv: Ordered, non-empty command-line argument tuple passed to the engine.
        env: Environment variables required by the serving process.
        ports: Unique TCP ports exposed by the server (each in ``1..65535``).
        gpu_request: Number of accelerators requested (``>= 0``; ``0`` for CPU/mock engines).
        volumes: Mapping of host/named volume source to container mount path.
        target_key: Optional L0 ``paretoplanner.targets.TARGETS`` key (e.g.,
            ``"nvidia/hopper-h100-sxm"``) carried as data without vendor conditionals.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    engine: str = Field(min_length=1)
    image: str = Field(min_length=1)
    argv: tuple[str, ...] = Field(min_length=1)
    env: dict[str, str] = Field(default_factory=dict)
    ports: tuple[int, ...] = ()
    gpu_request: int = Field(default=1, ge=0)
    volumes: dict[str, str] = Field(default_factory=dict)
    target_key: str | None = None

    @field_validator("engine", "image")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be a non-empty, non-whitespace string")
        return stripped

    @field_validator("target_key")
    @classmethod
    def _validate_target_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("target_key must be non-empty when supplied")
        return stripped

    @field_validator("argv", mode="before")
    @classmethod
    def _reject_bare_string_argv(cls, value: Any) -> Any:
        if isinstance(value, (str, bytes)):
            raise ValueError("argv must be a sequence of argument strings, not a bare string")
        return value

    @field_validator("argv")
    @classmethod
    def _validate_argv(cls, argv: tuple[str, ...]) -> tuple[str, ...]:
        if any(not isinstance(arg, str) or not arg.strip() for arg in argv):
            raise ValueError("every argv element must be a non-empty string")
        return argv

    @field_validator("ports")
    @classmethod
    def _validate_ports(cls, ports: tuple[int, ...]) -> tuple[int, ...]:
        seen: set[int] = set()
        for port in ports:
            if isinstance(port, bool) or not (1 <= port <= 65535):
                raise ValueError(f"port must be an integer in 1..65535, got {port!r}")
            if port in seen:
                raise ValueError(f"duplicate port {port}")
            seen.add(port)
        return ports

    @field_validator("volumes")
    @classmethod
    def _validate_volumes(cls, volumes: dict[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for src, dst in volumes.items():
            s, d = src.strip(), dst.strip()
            if not s or not d:
                raise ValueError("volume source and mount destination must be non-empty strings")
            cleaned[s] = d
        return cleaned


@runtime_checkable
class ServingPort(Protocol):
    """L2: launch/serve a model behind an engine (vLLM, SGLang, TRT-LLM)."""

    engine: str

    def launch(self, config: dict[str, Any]) -> LaunchSpec | Any: ...

    def run(self, workload: Any) -> dict[str, Any]: ...

    def shutdown(self) -> None: ...


@runtime_checkable
class RuntimePort(Protocol):
    """L1: in-process runtime levers (KV tiering, grammar decode, spec decode, quant)."""

    name: str

    def apply(self, serving_config: dict[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class KernelPort(Protocol):
    """L0: kernel-level execution + measurement (Triton, torch reference)."""

    name: str

    def parity(self) -> dict[str, Any]: ...

    def bench(self) -> dict[str, Any]: ...


@runtime_checkable
class ClusterPort(Protocol):
    """L3: cluster manifests and scaling policy (KEDA, kagent, Terraform)."""

    name: str

    def render(self, plan: dict[str, Any]) -> dict[str, str]: ...


@runtime_checkable
class EdgePort(Protocol):
    """L4: edge export (ONNX, LiteRT, MLX, Vulkan)."""

    name: str

    def export(self, model_ref: str, out_dir: str) -> dict[str, Any]: ...


@runtime_checkable
class ExecutionPlane(Protocol):
    """Where adapters actually run: Modal (GPU), local (mock/CI), kind (emulated)."""

    name: str

    def execute(self, adapter: Callable[[], dict[str, Any]]) -> dict[str, Any]: ...


class AdapterRegistry:
    """Registry keyed by (kind, engine). Adapters register; callers resolve."""

    def __init__(self) -> None:
        self._adapters: dict[tuple[str, str], Any] = {}

    def register(self, kind: str, engine: str, adapter: Any) -> None:
        key = (kind, engine)
        if key in self._adapters:
            raise ValueError(f"adapter {key} already registered")
        self._adapters[key] = adapter

    def resolve(self, kind: str, engine: str) -> Any:
        key = (kind, engine)
        if key not in self._adapters:
            available = sorted(k for k in self._adapters if k[0] == kind)
            raise KeyError(f"no adapter for {key}; available {kind} adapters: {available}")
        return self._adapters[key]

    def kinds(self) -> list[str]:
        return sorted({kind for kind, _ in self._adapters})


class MockServingAdapter:
    """Reference adapter: deterministic synthetic metrics, no GPU, no network.

    Exists so the planner pipeline is testable offline and so a new adapter
    author can diff against the minimal working implementation. Its outputs
    carry ``measured=False`` end to end; they can never be mistaken for real
    evidence because the EvidenceRecord verdict path requires a real device.
    """

    engine = "mock"

    def __init__(self, tokens_per_s: float = 1200.0, ttft_p50_ms: float = 45.0):
        self.tokens_per_s = tokens_per_s
        self.ttft_p50_ms = ttft_p50_ms

    def launch(self, config: dict[str, Any]) -> Any:
        return {"status": "launched", "engine": self.engine, "config": config}

    def run(self, workload: Any) -> dict[str, Any]:
        concurrency = getattr(workload, "traffic", None)
        scale = concurrency.concurrency if concurrency else 1
        return {
            "engine": self.engine,
            "measured": False,
            "metrics": {
                "ttft_p50_ms": self.ttft_p50_ms,
                "ttft_p95_ms": self.ttft_p50_ms * 1.6,
                "itl_p50_ms": 1000.0 * scale / max(self.tokens_per_s, 1.0),
                "tok_s_per_gpu": self.tokens_per_s,
            },
        }

    def shutdown(self) -> None:
        return None


def _rfc1123_label(raw: str, *, fallback: str = "workload") -> str:
    """Sanitize a string into a valid lowercase Kubernetes RFC-1123 DNS label."""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    return (cleaned or fallback)[:63].rstrip("-") or fallback


class K8sClusterRenderer:
    """Thin ``ClusterPort`` renderer producing a deterministic Kubernetes manifest YAML.

    Consumes the dossier dict from ``cmd_plan.build_document()`` and emits a deployment
    manifest carrying the winning configuration and provenance metadata. Performs no live
    cluster mutation.
    """

    name: str = "k8s"

    def render(self, plan: dict[str, Any]) -> dict[str, str]:
        """Render a Kubernetes Deployment YAML string keyed by filename."""
        import yaml

        raw_workload = str(plan.get("workload") or "workload")
        workload = _rfc1123_label(raw_workload)
        rec = plan.get("recommendation") or {}
        provenance = str(rec.get("provenance") or "unrecommended")
        record_id = str(rec.get("record_id") or "none")
        deploy_name = _rfc1123_label(f"paretoplanner-{workload}", fallback="paretoplanner-workload")
        manifest: dict[str, Any] = {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {
                "name": deploy_name,
                "labels": {
                    "app.kubernetes.io/managed-by": "paretoplanner",
                    "paretoplanner.io/provenance": _rfc1123_label(provenance, fallback="unknown"),
                    "paretoplanner.io/record-id": _rfc1123_label(record_id, fallback="none"),
                },
            },
            "spec": {
                "replicas": 1,
                "selector": {"matchLabels": {"app": deploy_name}},
                "template": {
                    "metadata": {"labels": {"app": deploy_name}},
                    "spec": {
                        "containers": [
                            {
                                "name": "inference-server",
                                "image": "vllm/vllm-openai:latest",
                                "ports": [{"containerPort": 8000}],
                                "env": [
                                    {"name": "PARETO_WORKLOAD", "value": raw_workload},
                                    {"name": "PARETO_RECORD_ID", "value": record_id},
                                    {"name": "PARETO_PROVENANCE", "value": provenance},
                                ],
                            }
                        ]
                    },
                },
            },
        }
        return {"deployment.yaml": yaml.safe_dump(manifest, sort_keys=False)}


class TerraformClusterRenderer:
    """Thin ``ClusterPort`` renderer producing a deterministic OpenTofu/Terraform HCL file.

    Consumes the dossier dict from ``cmd_plan.build_document()`` and emits an HCL module
    stub carrying the winning configuration and provenance tags. Executes no ``apply``.
    """

    name: str = "terraform"

    def render(self, plan: dict[str, Any]) -> dict[str, str]:
        """Render an OpenTofu/Terraform HCL configuration keyed by filename."""
        workload = json.dumps(str(plan.get("workload") or "workload"))
        environment = json.dumps(str(plan.get("environment") or "default"))
        rec = plan.get("recommendation") or {}
        raw_prov = str(rec.get("provenance") or "unrecommended")
        raw_id = str(rec.get("record_id") or "none")
        provenance = json.dumps(raw_prov)
        record_id = json.dumps(raw_id)
        hcl = (
            f"# Generated by paretoplanner (provenance={raw_prov}, record_id={raw_id})\n"
            "terraform {\n"
            '  required_version = ">= 1.6.0"\n'
            "}\n\n"
            "locals {\n"
            f"  pareto_workload    = {workload}\n"
            f"  pareto_environment = {environment}\n"
            f"  pareto_record_id   = {record_id}\n"
            f"  pareto_provenance  = {provenance}\n"
            "}\n"
        )
        return {"main.tf": hcl}


def default_registry() -> AdapterRegistry:
    registry = AdapterRegistry()
    registry.register("serving", "mock", MockServingAdapter())
    registry.register("cluster", "k8s", K8sClusterRenderer())
    registry.register("cluster", "terraform", TerraformClusterRenderer())
    return registry


__all__ = [
    "AdapterRegistry",
    "ClusterPort",
    "DataPipelinePort",
    "EdgePort",
    "ExecutionPlane",
    "K8sClusterRenderer",
    "KernelPort",
    "LaunchSpec",
    "MockServingAdapter",
    "RuntimePort",
    "ServingPort",
    "TerraformClusterRenderer",
    "default_registry",
]
