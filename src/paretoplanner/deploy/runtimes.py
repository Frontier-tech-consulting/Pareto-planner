"""Typed serving-runtime registry (images, pinned tags, health probes, API endpoints).

Extracted out of ``deploy/qovery.py`` per PR #29 review so serving runtimes (``vllm``, ``sglang``,
``llmd``, ``tensorrt-llm``) and data-plane images are declared once as typed Pydantic models and
shared across Qovery, Helm, Kubernetes, and OpenTofu renderers.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from paretoplanner.runtime.kv_cache import Provenance


class ServingRuntimeSpec(BaseModel):
    """Typed container specification for one LLM serving engine."""

    model_config = ConfigDict(frozen=True)

    engine: str = Field(min_length=1)
    image_name: str = Field(min_length=1)
    amd_image_name: str | None = None
    pinned_tag: str = Field(min_length=1)
    health_check_path: str = Field(min_length=1)
    default_port: int = Field(default=8000, ge=1)
    openai_endpoints: tuple[str, ...] = ()
    supported_vendors: tuple[str, ...] = ("nvidia", "amd")
    provenance: Provenance = "vendor_claim"

    def image_for_vendor(self, vendor: str) -> str:
        """Return the vendor-matched container repository (for example ``rocm/vllm`` on AMD)."""
        if vendor == "amd" and self.amd_image_name is not None:
            return self.amd_image_name
        return self.image_name


class DataPlaneRuntimeSpec(BaseModel):
    """Typed container specification for the ``DataNode`` ETL / gateway service."""

    model_config = ConfigDict(frozen=True)

    engine: str = Field(default="dlt", min_length=1)
    image_name: str = Field(default="ghcr.io/dlt-hub/dlt-worker", min_length=1)
    pinned_tag: str = Field(default="1.6.1", min_length=1)
    health_check_path: str = Field(default="/healthz", min_length=1)
    default_port: int = Field(default=8080, ge=1)
    provenance: Provenance = "vendor_claim"


#: Default data-plane worker image (pinned tag; Qovery API rejects ``latest``).
DEFAULT_DATA_PLANE_RUNTIME = DataPlaneRuntimeSpec()

#: Serving runtime registry keyed by ``RackNode.engine`` (vendor_claim, 2026-12).
SERVING_RUNTIMES: dict[str, ServingRuntimeSpec] = {
    "vllm": ServingRuntimeSpec(
        engine="vllm",
        image_name="vllm/vllm-openai",
        amd_image_name="rocm/vllm",
        pinned_tag="v0.34.0",
        health_check_path="/health",
        openai_endpoints=("/v1/completions", "/v1/chat/completions", "/v1/models"),
        supported_vendors=("nvidia", "amd"),
    ),
    "sglang": ServingRuntimeSpec(
        engine="sglang",
        image_name="lmsysorg/sglang",
        pinned_tag="v0.4.3",
        health_check_path="/health_generate",
        openai_endpoints=("/v1/completions", "/v1/chat/completions", "/v1/models"),
        supported_vendors=("nvidia", "amd"),
    ),
    "llmd": ServingRuntimeSpec(
        engine="llmd",
        image_name="ghcr.io/llm-d/llm-d",
        pinned_tag="v1.0.0",
        health_check_path="/health",
        openai_endpoints=("/v1/completions", "/v1/chat/completions", "/v1/models"),
        supported_vendors=("nvidia", "amd"),
    ),
    "tensorrt-llm": ServingRuntimeSpec(
        engine="tensorrt-llm",
        image_name="nvcr.io/nvidia/tritonserver",
        pinned_tag="25.01-trtllm-python-py3",
        health_check_path="/v2/health/ready",
        openai_endpoints=("/v1/chat/completions", "/v2/models"),
        supported_vendors=("nvidia",),
    ),
}

#: Demand-side KEDA + EPP autoscaling signals (GPU utilization excluded: active batching pins ~100%).
KEDA_DEMAND_SIGNALS: tuple[str, ...] = (
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "llm_d_epp_request_running",
)


def resolve_serving_runtime(engine: str, vendor: str) -> ServingRuntimeSpec:
    """Resolve a :class:`ServingRuntimeSpec` for ``(engine, vendor)``, failing closed on mismatch."""
    if engine not in SERVING_RUNTIMES:
        raise ValueError(
            f"unsupported_serving_engine: engine {engine!r} has no runtime mapping; "
            f"supported: {sorted(SERVING_RUNTIMES)}"
        )
    spec = SERVING_RUNTIMES[engine]
    if vendor not in spec.supported_vendors:
        raise ValueError(
            f"unsupported_runtime_target: engine {engine!r} supports {spec.supported_vendors}, "
            f"cannot deploy onto vendor={vendor!r}"
        )
    return spec


__all__ = [
    "DEFAULT_DATA_PLANE_RUNTIME",
    "DataPlaneRuntimeSpec",
    "KEDA_DEMAND_SIGNALS",
    "SERVING_RUNTIMES",
    "ServingRuntimeSpec",
    "resolve_serving_runtime",
]
