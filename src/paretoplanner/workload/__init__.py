"""Workload descriptions: what is being measured.

A workload is either a single-model prompt distribution or a multi-stage agent
DAG. Both share one schema so the planner, evidence store, and gates never
branch on the shape: a DAG workload is a list of stages, each stage carrying
its own serving/runtime knobs, and a single-model workload is a DAG with one
stage. Downstream code iterates ``spec.stages`` uniformly.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator


class WorkloadProfile(StrEnum):
    """Coarse shape of the workload. Kept for provenance; the stage list is authoritative."""

    SINGLE_MODEL = "single"
    AGENT_DAG = "dag"


class Stage(BaseModel):
    """One node of a workload graph.

    ``kind`` selects which port adapter executes the stage (serving, runtime,
    kernel, cluster, edge). ``config`` holds the exact knobs the adapter
    sweeps; free-form by design because each adapter validates its own keys.
    """

    name: str = Field(min_length=1)
    kind: str = Field(min_length=1, description="port kind: serving|runtime|kernel|cluster|edge")
    engine: str | None = Field(default=None, description="adapter id, e.g. vllm, sglang")
    model: str | None = None
    weight_fraction: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="share of stage traffic this node handles when the DAG fans out",
    )
    config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("kind")
    @classmethod
    def _known_kind(cls, value: str) -> str:
        allowed = {"serving", "runtime", "kernel", "cluster", "edge"}
        if value not in allowed:
            raise ValueError(f"stage kind {value!r} not in {sorted(allowed)}")
        return value


class ModelArchSpec(BaseModel):
    """Minimal transformer architecture numbers needed for roofline simulation."""

    params_b: float = Field(gt=0, description="total parameters in billions")
    active_params_b: float | None = Field(
        default=None, gt=0, description="active params per token (MoE); defaults to params_b"
    )
    num_layers: int = Field(ge=1)
    num_heads: int = Field(ge=1)
    num_kv_heads: int = Field(ge=1)
    head_dim: int = Field(ge=1)
    kv_bits: int = Field(default=16, ge=4, le=32)

    @property
    def effective_active_params(self) -> float:
        """Active parameters as an exact count (not billions)."""
        return (self.active_params_b or self.params_b) * 1e9

    @property
    def kv_bytes_per_token(self) -> float:
        """KV cache bytes per token across all layers (K + V)."""
        return 2.0 * self.num_layers * self.num_kv_heads * self.head_dim * (self.kv_bits / 8.0)


class TrafficProfile(BaseModel):
    """Statistical shape of requests against one model.

    ``unique_prefix_ratio`` drives prefix-cache behavior: 0.0 means every
    request shares one long system prefix, 1.0 means fully unique prompts.
    """

    input_tokens_min: int = Field(default=1, ge=1)
    input_tokens_max: int = Field(default=512, ge=1)
    output_tokens: int = Field(default=128, ge=1)
    concurrency: int = Field(default=1, ge=1)
    requests: int = Field(default=100, ge=1)
    unique_prefix_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    arrival_rate_rps: float | None = Field(
        default=None, ge=0.0, description="optional Poisson arrival rate (req/s) for M/D/1 queueing"
    )
    seed: int = 0

    @field_validator("input_tokens_max")
    @classmethod
    def _ordered_range(cls, value: int, info) -> int:
        low = info.data.get("input_tokens_min", 1)
        if value < low:
            raise ValueError(f"input_tokens_max {value} < input_tokens_min {low}")
        return value


class WorkloadConstraints(BaseModel):
    """Service-level constraints the planner must respect when recommending."""

    ttft_p95_ms_max: float | None = Field(default=None, ge=0)
    itl_p95_ms_max: float | None = Field(default=None, ge=0)
    quality_score_min: float | None = Field(default=None, ge=0, le=1)
    budget_usd_per_1m_tokens_max: float | None = Field(default=None, ge=0)


class WorkloadSpec(BaseModel):
    """The unit every adapter, gate, and planner call consumes."""

    name: str = Field(min_length=1)
    profile: WorkloadProfile = WorkloadProfile.SINGLE_MODEL
    description: str = ""
    stages: list[Stage] = Field(min_length=1)
    traffic: TrafficProfile = Field(default_factory=TrafficProfile)
    constraints: WorkloadConstraints = Field(default_factory=WorkloadConstraints)
    model_arch: ModelArchSpec | None = None

    @field_validator("stages")
    @classmethod
    def _unique_stage_names(cls, stages: list[Stage]) -> list[Stage]:
        names = [stage.name for stage in stages]
        if len(names) != len(set(names)):
            raise ValueError(f"stage names must be unique, got {names}")
        return stages

    @property
    def is_dag(self) -> bool:
        return len(self.stages) > 1

    def stages_of_kind(self, kind: str) -> list[Stage]:
        return [stage for stage in self.stages if stage.kind == kind]

    @classmethod
    def from_yaml(cls, path: str | Path) -> WorkloadSpec:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    @classmethod
    def single_model(
        cls,
        name: str,
        model: str,
        *,
        engine: str = "vllm",
        config: dict[str, Any] | None = None,
        traffic: TrafficProfile | None = None,
        constraints: WorkloadConstraints | None = None,
    ) -> WorkloadSpec:
        """Convenience constructor for the dominant case: one serving stage."""
        return cls(
            name=name,
            profile=WorkloadProfile.SINGLE_MODEL,
            stages=[
                Stage(name="serve", kind="serving", engine=engine, model=model, config=config or {})
            ],
            traffic=traffic or TrafficProfile(),
            constraints=constraints or WorkloadConstraints(),
        )


__all__ = [
    "ModelArchSpec",
    "Stage",
    "TrafficProfile",
    "WorkloadConstraints",
    "WorkloadProfile",
    "WorkloadSpec",
]
