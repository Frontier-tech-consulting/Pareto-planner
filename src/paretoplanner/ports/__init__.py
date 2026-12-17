"""Typed ports: the seam every backend adapter plugs into.

One Protocol per layer, a small plugin registry, and a reference mock adapter
that runs the whole pipeline offline — the CI contract is that the mock path
executes end-to-end in under 2 seconds with no GPU and no network.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from paretoplanner.pipeline.data_adapters import DataPipelinePort


@runtime_checkable
class ServingPort(Protocol):
    """L2: launch/serve a model behind an engine (vLLM, SGLang, TRT-LLM)."""

    engine: str

    def launch(self, config: dict[str, Any]) -> Any: ...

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


def default_registry() -> AdapterRegistry:
    registry = AdapterRegistry()
    registry.register("serving", "mock", MockServingAdapter())
    return registry


__all__ = [
    "AdapterRegistry",
    "ClusterPort",
    "DataPipelinePort",
    "EdgePort",
    "ExecutionPlane",
    "KernelPort",
    "MockServingAdapter",
    "RuntimePort",
    "ServingPort",
    "default_registry",
]
