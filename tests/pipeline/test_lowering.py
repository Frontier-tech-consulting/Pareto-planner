"""Gate ``G-ir-lowering`` and contract tests for progressive pipeline lowering — Spec 16 §4–5."""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    MLIR_SDK_AVAILABLE,
    ConversionRegistry,
    ConversionTarget,
    DefaultConversionLegalizer,
    LoweredStage,
    LoweringError,
    PipelineBuilder,
    PipelineLoweringPass,
    PipelineStageIR,
    PortKind,
    RangeConstraint,
    StageLegalizer,
    compile_workload,
    legalize_stage,
    lower_pipeline,
    reason_of,
)
from paretoplanner.standards import StageIntent
from tests._helpers.workloads import example_workload


def _all_port_kinds() -> frozenset[PortKind]:
    return frozenset(PortKind)


@pytest.mark.unit
def test_conversion_target_legalization_named_failure(caplog: pytest.LogCaptureFixture) -> None:
    """G-ir-lowering: legal stages lower; unsupported ops/ports/missing source_ref fail by name."""
    caplog.set_level(logging.INFO, logger="paretoplanner.pipeline.lowering")
    stages = compile_workload(example_workload("quickscale-rag.yaml"))

    target = ConversionTarget(
        dialect="cuda_vllm",
        legal_ops=frozenset({"pipeline.stage"}),
        legal_types=_all_port_kinds(),
        required_attrs=frozenset({"intent", "bound", "provenance", "meta"}),
        provenance=E.MEASURED,
    )
    lowered = lower_pipeline(stages, target)
    assert lowered.target_dialect == "cuda_vllm"
    assert [s.target_op for s in lowered.stages] == [
        "cuda_vllm.preprocess",
        "cuda_vllm.prefill",
        "cuda_vllm.decode",
        "cuda_vllm.postprocess",
    ]
    # compile_workload emits synthetic MODELLED topology; min_trust preserves weakest trust.
    assert lowered.overall_provenance is E.MODELLED
    assert all(s.expected_ms is None for s in lowered.stages)
    assert "lowered pipeline to target=cuda_vllm" in caplog.text

    # 1. Disallowed operation (e.g. pipeline.infer excluded from legal_ops) -> illegal_stage_for_target
    restrictive_target = ConversionTarget(
        dialect="edge_npu",
        legal_ops=frozenset({"pipeline.stage"}),
        legal_types=frozenset({PortKind.TOKEN_IDS, PortKind.KV_CACHE}),
        required_attrs=frozenset({"provenance"}),
        provenance=E.MODELLED,
    )
    with pytest.raises(LoweringError) as exc_port:
        lower_pipeline(stages, restrictive_target)
    assert reason_of(exc_port.value) == "unsupported_port_kind"
    assert "edge_npu" in str(exc_port.value)

    # 2. Missing required attribute (e.g. expected_ms required on a latency-calibrated target)
    latency_target = ConversionTarget(
        dialect="calibrated_gpu",
        legal_ops=frozenset({"pipeline.stage"}),
        legal_types=_all_port_kinds(),
        required_attrs=frozenset({"expected_ms"}),
        provenance=E.MEASURED,
    )
    with pytest.raises(LoweringError) as exc_attr:
        legalize_stage(stages[0], latency_target)
    assert reason_of(exc_attr.value) == "illegal_stage_for_target"
    assert "expected_ms" in str(exc_attr.value)

    # 3. Missing ExportedProgram source_ref when target requires peer graph -> missing_source_graph
    export_target = ConversionTarget(
        dialect="torch_inductor",
        legal_ops=frozenset({"pipeline.stage"}),
        legal_types=_all_port_kinds(),
        required_attrs=frozenset({"source_ref"}),
        provenance=E.MODELLED,
    )
    with pytest.raises(LoweringError) as exc_src:
        legalize_stage(stages[1], export_target)
    assert reason_of(exc_src.value) == "missing_source_graph"

    # When source_ref is attached, the same stage legalizes cleanly.
    prefill_with_ref = (
        PipelineBuilder("export-ref")
        .preprocess()
        .prefill(source_ref="exported_program:qwen25_7b_prefill")
        .build()[1]
    )
    ok = legalize_stage(prefill_with_ref, export_target)
    assert ok.source_ref == "exported_program:qwen25_7b_prefill"
    assert ok.target_op == "torch_inductor.prefill"


@pytest.mark.unit
def test_conversion_registry_custom_adapter_legalizer_and_totality() -> None:
    """Adapter-injected StageLegalizer overrides default op naming without branching in pipeline/."""

    class _CustomEdgePrefillLegalizer(StageLegalizer):
        def supports(self, stage: PipelineStageIR, target: ConversionTarget) -> bool:
            return target.dialect == "qnn_dlc" and stage.intent is StageIntent.PREFILL

        def lower_stage(self, stage: PipelineStageIR, target: ConversionTarget) -> LoweredStage:
            return LoweredStage(
                stage_id=stage.id,
                source_op=stage.op,
                target_dialect=target.dialect,
                target_op="qnn_dlc.context_binary_prefill",
                intent=stage.intent,
                input_kinds=stage.effective_accepted_input_kinds,
                output_kind=stage.output_kind,
                expected_ms=stage.effective_ms,
                provenance=E.MEASURED,
                source_ref=stage.meta.source_ref,
                attrs_carried=("provenance",),
                legalizer=type(self).__name__,
            )

    registry = ConversionRegistry()
    legalizer = _CustomEdgePrefillLegalizer()
    registry.register("qnn_dlc", StageIntent.PREFILL, legalizer)

    seq_rc = {"seq_len": RangeConstraint(lower=1, upper=128, provenance=E.MEASURED)}
    chain = (
        PipelineBuilder("qnn")
        .preprocess(provenance=E.MEASURED, range_constraints=seq_rc)
        .prefill(expected_ms=4.612, provenance=E.MEASURED)
        .build()
    )
    target = ConversionTarget(
        dialect="qnn_dlc",
        legal_ops=frozenset({"pipeline.stage"}),
        legal_types=frozenset({PortKind.BYTES, PortKind.TOKEN_IDS, PortKind.KV_CACHE}),
        required_attrs=frozenset({"provenance"}),
        provenance=E.MEASURED,
    )

    assert legalizer.supports(chain[0], target) is False
    assert legalizer.supports(chain[1], target) is True
    assert DefaultConversionLegalizer().supports(chain[0], target) is True

    lowered = lower_pipeline(chain, target, registry=registry)
    assert lowered.stages[0].legalizer == "DefaultConversionLegalizer"
    assert lowered.stages[1].legalizer == "_CustomEdgePrefillLegalizer"
    assert lowered.stages[1].target_op == "qnn_dlc.context_binary_prefill"
    assert lowered.overall_provenance is E.MEASURED


@pytest.mark.unit
def test_lowering_refuses_unlabelled_target_empty_pipeline_and_bad_op() -> None:
    """Unlabelled ConversionTarget, empty pipeline, and illegal op fail closed with named reasons."""
    with pytest.raises(ValidationError) as exc_unlabelled:
        ConversionTarget(
            dialect="mystery",
            legal_ops=frozenset({"pipeline.stage"}),
            legal_types=_all_port_kinds(),
            required_attrs=frozenset(),
            provenance=E.UNVERIFIED,
        )
    assert reason_of(exc_unlabelled.value) == "unlabelled_target"

    target = ConversionTarget(
        dialect="strict",
        legal_ops=frozenset({"pipeline.infer"}),
        legal_types=_all_port_kinds(),
        required_attrs=frozenset(),
        provenance=E.MODELLED,
    )
    with pytest.raises(LoweringError) as exc_empty:
        lower_pipeline((), target)
    assert reason_of(exc_empty.value) == "illegal_stage_for_target"

    stage = PipelineBuilder().preprocess().build()[0]
    with pytest.raises(LoweringError) as exc_op:
        legalize_stage(stage, target)
    assert reason_of(exc_op.value) == "illegal_stage_for_target"
    assert "pipeline.stage" in str(exc_op.value)


@pytest.mark.integration
@pytest.mark.skipif(not MLIR_SDK_AVAILABLE, reason="optional [mlir] extra (xdsl) not installed")
def test_xdsl_module_pass_rewrites_and_verifies_lowered_ops() -> None:
    """When [mlir] is installed, PipelineLoweringPass inherits xdsl ModulePass and rewrites IR."""
    from xdsl.passes import ModulePass

    stages = compile_workload(example_workload("quickscale-rag.yaml"))
    target = ConversionTarget(
        dialect="rocm_aiter",
        legal_ops=frozenset({"pipeline.stage"}),
        legal_types=_all_port_kinds(),
        required_attrs=frozenset({"intent", "bound", "provenance"}),
        provenance=E.MODELLED,
    )
    mlir_pass = PipelineLoweringPass(stages, target)
    assert isinstance(mlir_pass, ModulePass)

    lowered, module = mlir_pass.run_on_stages()
    assert lowered.target_dialect == "rocm_aiter"
    ops = list(module.body.block.ops)
    assert len(ops) == 4
    assert [op.attributes["target_op"].data for op in ops] == [
        "rocm_aiter.preprocess",
        "rocm_aiter.prefill",
        "rocm_aiter.decode",
        "rocm_aiter.postprocess",
    ]


@pytest.mark.integration
@pytest.mark.skipif(not MLIR_SDK_AVAILABLE, reason="optional [mlir] extra (xdsl) not installed")
def test_xdsl_module_pass_disambiguates_duplicate_intents_by_stage_id() -> None:
    """Two stages with identical intent receive distinct target_ops matched by stage_id."""
    class _StageBOnlyLegalizer(StageLegalizer):
        def supports(self, stage: PipelineStageIR, target: ConversionTarget) -> bool:
            return stage.id == "prep_b"

        def lower_stage(self, stage: PipelineStageIR, target: ConversionTarget) -> LoweredStage:
            return LoweredStage(
                stage_id=stage.id,
                source_op=stage.op,
                target_dialect=target.dialect,
                target_op="rocm_aiter.custom_prep_b",
                intent=stage.intent,
                input_kinds=stage.effective_accepted_input_kinds,
                output_kind=stage.output_kind,
                expected_ms=stage.effective_ms,
                provenance=stage.effective_provenance,
                source_ref=stage.meta.source_ref,
                attrs_carried=("provenance",),
                legalizer=type(self).__name__,
            )

    registry = ConversionRegistry()
    registry.register("rocm_aiter", StageIntent.PREPROCESS, _StageBOnlyLegalizer())
    stages = (
        PipelineBuilder("two-prep")
        .preprocess("prep_a", input_kind=PortKind.BYTES, output_kind=PortKind.BYTES)
        .preprocess("prep_b", input_kind=PortKind.BYTES, output_kind=PortKind.TOKEN_IDS)
        .build()
    )
    target = ConversionTarget(
        dialect="rocm_aiter",
        legal_ops=frozenset({"pipeline.stage"}),
        legal_types=_all_port_kinds(),
        required_attrs=frozenset({"provenance"}),
        provenance=E.MODELLED,
    )
    _, module = PipelineLoweringPass(stages, target, registry=registry).run_on_stages()
    ops = list(module.body.block.ops)
    assert [op.attributes["target_op"].data for op in ops] == [
        "rocm_aiter.preprocess",
        "rocm_aiter.custom_prep_b",
    ]
