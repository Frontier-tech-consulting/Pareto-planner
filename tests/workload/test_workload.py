"""Workload schema tests: single-model, DAG, YAML round-trip."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from paretoplanner.workload import Stage, TrafficProfile, WorkloadSpec


def test_single_model_constructor():
    spec = WorkloadSpec.single_model("rag", "Qwen/Qwen2.5-0.5B", config={"max_num_seqs": 16})
    assert not spec.is_dag
    assert spec.stages[0].kind == "serving"
    assert spec.stages[0].engine == "vllm"


def test_dag_workload():
    spec = WorkloadSpec(
        name="sarthi-voice",
        profile="dag",
        stages=[
            Stage(name="asr", kind="runtime", engine="whisper"),
            Stage(name="route", kind="cluster", engine="router"),
            Stage(name="serve", kind="serving", engine="vllm", model="Qwen/Qwen2.5-7B"),
            Stage(name="tts", kind="edge", engine="pocket-tts"),
        ],
    )
    assert spec.is_dag
    assert len(spec.stages_of_kind("serving")) == 1


def test_stage_kinds_validated():
    with pytest.raises(ValidationError):
        Stage(name="x", kind="quantum")


def test_duplicate_stage_names_rejected():
    with pytest.raises(ValidationError):
        WorkloadSpec(
            name="bad",
            stages=[
                Stage(name="serve", kind="serving"),
                Stage(name="serve", kind="serving"),
            ],
        )


def test_traffic_range_ordered():
    with pytest.raises(ValidationError):
        TrafficProfile(input_tokens_min=512, input_tokens_max=8)


def test_yaml_roundtrip(tmp_path):
    path = tmp_path / "w.yaml"
    path.write_text(
        """
name: quickscale-rag
profile: single
stages:
  - name: serve
    kind: serving
    engine: vllm
    model: Qwen/Qwen2.5-7B
    config:
      max_num_seqs: 64
      gpu_memory_utilization: 0.92
traffic:
  input_tokens_min: 128
  input_tokens_max: 4096
  output_tokens: 512
  concurrency: 32
  unique_prefix_ratio: 0.2
constraints:
  ttft_p95_ms_max: 900
  budget_usd_per_1m_tokens_max: 1.0
""",
        encoding="utf-8",
    )
    spec = WorkloadSpec.from_yaml(path)
    assert spec.stages[0].config["gpu_memory_utilization"] == 0.92
    assert spec.constraints.ttft_p95_ms_max == 900
