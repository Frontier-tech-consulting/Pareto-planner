"""Gate ``G-ir-compile`` and contract tests for ``compile_workload`` — Spec 16 §4–5."""

from __future__ import annotations

import pytest

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    PipelineStageIR,
    PortKind,
    compile_workload,
    format_mlir_op,
    verify_operation,
)
from paretoplanner.standards import StageIntent
from paretoplanner.workload import ModelArchSpec, Stage, TrafficProfile, WorkloadSpec
from tests._helpers.workloads import example_workload

pytestmark = pytest.mark.unit


def test_canonical_chain_no_invented_latency() -> None:
    """G-ir-compile: shipped example compiles to canonical chain with expected_ms=None throughout."""
    workload = example_workload("quickscale-rag.yaml")
    chain = compile_workload(workload)

    assert [stage.id for stage in chain] == ["preprocess", "prefill", "decode", "postprocess"]
    assert [stage.intent for stage in chain] == [
        StageIntent.PREPROCESS,
        StageIntent.PREFILL,
        StageIntent.DECODE,
        StageIntent.POSTPROCESS,
    ]

    for stage in chain:
        assert stage.expected_ms is None
        assert stage.meta.expected_ms is None
        assert stage.provenance is E.MODELLED
        assert stage.meta.provenance is E.MODELLED
        assert "test_compile.py" in stage.meta.stack_trace
        verify_operation(stage, regions=0)
        assert PipelineStageIR.model_validate_json(stage.model_dump_json()) == stage

    # Model architecture is absent on quickscale-rag.yaml — never invent KV tensor dimensions.
    prefill = next(s for s in chain if s.id == "prefill")
    assert prefill.result.size is None
    assert prefill.result.dtype is None

    # Decode narrows PortKind.ANY via input_ports (kv + tokens) rather than leaving a blind spot.
    decode = next(s for s in chain if s.id == "decode")
    assert decode.effective_accepted_input_kinds == frozenset(
        {PortKind.KV_CACHE, PortKind.TOKEN_IDS}
    )
    assert [op.port_name for op in decode.operands] == ["kv", "tokens"]


def test_compile_workload_includes_etl_when_declared_or_requested() -> None:
    """Optional leading ``etl`` stage appears when requested or declared on a workload stage."""
    base = example_workload("quickscale-rag.yaml")
    with_etl = compile_workload(base, include_etl=True)
    assert [s.id for s in with_etl] == ["etl", "preprocess", "prefill", "decode", "postprocess"]
    assert with_etl[0].intent is StageIntent.ETL
    assert with_etl[1].upstream_ids == ("etl",)
    assert all(s.expected_ms is None for s in with_etl)

    etl_workload = WorkloadSpec(
        name="rag-with-etl",
        stages=[
            Stage(name="etl", kind="runtime", config={"corpus": "docs-v1"}),
            Stage(name="serve", kind="serving", model="Qwen/Qwen2.5-7B"),
        ],
    )
    auto_chain = compile_workload(etl_workload)
    assert [s.id for s in auto_chain] == ["etl", "preprocess", "prefill", "decode", "postprocess"]
    assert compile_workload(etl_workload, include_etl=False)[0].id == "preprocess"


def test_compile_workload_populates_kv_meta_only_when_model_arch_present() -> None:
    """When ``model_arch`` is supplied, prefill carries symbolic KV shape and declared kv_bits."""
    wl = WorkloadSpec(
        name="arch-aware",
        stages=[Stage(name="serve", kind="serving", model="Qwen/Qwen2.5-7B")],
        traffic=TrafficProfile(
            input_tokens_min=128,
            input_tokens_max=2048,
            output_tokens=256,
            concurrency=8,
        ),
        model_arch=ModelArchSpec(
            params_b=7.6,
            num_layers=28,
            num_heads=28,
            num_kv_heads=4,
            head_dim=128,
            kv_bits=8,
        ),
    )
    chain = compile_workload(wl)
    prefill = next(s for s in chain if s.id == "prefill")
    assert prefill.result.size == (28, 2, 8, "seq_len", 128)
    assert prefill.result.dtype == "int8"
    assert prefill.range_constraints["seq_len"].lower == 128
    assert prefill.range_constraints["seq_len"].upper == 2048
    assert format_mlir_op(prefill).endswith("-> !pipeline.kv_cache")
