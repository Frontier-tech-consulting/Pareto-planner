"""Gate G-ir-dialect: ``pipeline`` MLIR dialect namespace, types, attributes, and region rules.

Holds the contract defined in ``specs/16-pipeline-ir/SPEC.md`` §3.1 and §5.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    DIALECT_NAMESPACE,
    MLIR_SDK_AVAILABLE,
    PIPELINE_DIALECT,
    Arbitration,
    DialectError,
    FederationMember,
    FederationSpec,
    PipelineNodeMeta,
    PipelineOperand,
    PipelineStageIR,
    PipelineValueMeta,
    PortKind,
    format_mlir_op,
    mlir_type,
    port_kind_for,
    print_mlir_module,
    reason_of,
    to_mlir_module,
    verify_operation,
)
from paretoplanner.standards import StageBound, StageIntent
from tests._helpers.live import live_gate
from tests._helpers.paths import REPO_ROOT
from tests.pipeline.test_federation_measured import FIXTURE, as_member, per_token_ms


def _sample_stage() -> PipelineStageIR:
    return PipelineStageIR(
        id="preprocess",
        op="pipeline.stage",
        intent=StageIntent.PREPROCESS,
        bound=StageBound.HOST_THROUGHPUT,
        input_kind=PortKind.BYTES,
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=PipelineNodeMeta(stack_trace="test:dialect", provenance=E.MODELLED),
    )


def _sample_infer() -> PipelineStageIR:
    fed = FederationSpec(
        members=(
            FederationMember(
                domain_id="m4-metal",
                target_key="apple/m4-pro",
                share_pct=60.0,
                expected_ms=0.8,
                provenance=E.MEASURED,
            ),
            FederationMember(
                domain_id="l4-cloud",
                target_key="nvidia/ada-l4",
                share_pct=40.0,
                expected_ms=1.2,
                provenance=E.MEASURED,
            ),
        ),
        aggregation="max",
        derived_ms=1.2,
    )
    return PipelineStageIR(
        id="prefill",
        op="pipeline.infer",
        intent=StageIntent.PREFILL,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=PortKind.KV_CACHE,
        provenance=E.MEASURED,
        expected_ms=1.2,
        arbitration=Arbitration.STATIC_SPLIT,
        operands=(PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS),),
        result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
        meta=PipelineNodeMeta(stack_trace="test:dialect", provenance=E.MEASURED, expected_ms=1.2),
        federation=fed,
    )


def test_pipeline_namespace_types_attrs_one_result_zero_regions():
    """G-ir-dialect: namespace, ops, !pipeline.* types, attributes, 1 result / 0 regions."""
    assert PIPELINE_DIALECT.namespace == DIALECT_NAMESPACE == "pipeline"

    # Ops: module, stage, infer
    assert set(PIPELINE_DIALECT.ops) == {"pipeline.module", "pipeline.stage", "pipeline.infer"}
    assert PIPELINE_DIALECT.ops["pipeline.module"].num_regions == 1
    assert PIPELINE_DIALECT.ops["pipeline.module"].num_results == 0

    for op_name in ("pipeline.stage", "pipeline.infer"):
        spec = PIPELINE_DIALECT.ops[op_name]
        assert spec.num_results == 1, op_name
        assert spec.num_regions == 0, op_name

    # Types: exact 1:1 with PortKind under !pipeline.*
    expected_types = {f"!pipeline.{kind.value}" for kind in PortKind}
    assert set(PIPELINE_DIALECT.types) == expected_types
    for kind in PortKind:
        tname = mlir_type(kind)
        assert tname == f"!pipeline.{kind.value}"
        assert port_kind_for(tname) is kind

    # Attributes: all 9 declared in Spec 16 §3.1
    assert set(PIPELINE_DIALECT.attributes) == {
        "expected_ms",
        "provenance",
        "arbitration",
        "federation",
        "intent",
        "bound",
        "range_constraints",
        "source_ref",
        "meta",
    }

    # Federation is an attribute on pipeline.infer, never a region
    assert "federation" in PIPELINE_DIALECT.ops["pipeline.infer"].required_attrs
    assert "arbitration" in PIPELINE_DIALECT.ops["pipeline.infer"].required_attrs
    assert "federation" in PIPELINE_DIALECT.ops["pipeline.stage"].forbidden_attrs

    # Both real operations verify cleanly with 0 regions
    verify_operation(_sample_stage(), regions=0)
    verify_operation(_sample_infer(), regions=0)


def test_stage_and_infer_reject_nested_regions():
    """Adding a region to pipeline.stage or pipeline.infer raises operation_has_regions."""
    for op in (_sample_stage(), _sample_infer()):
        with pytest.raises(DialectError) as exc:
            verify_operation(op, regions=1)
        assert reason_of(exc.value) == "operation_has_regions"


def test_unknown_operation_and_type_fail_with_named_reasons():
    with pytest.raises(DialectError) as exc:
        PIPELINE_DIALECT.get_op("custom.unknown")
    assert reason_of(exc.value) == "illegal_operation"

    with pytest.raises(DialectError) as exc:
        port_kind_for("!other.tensor")
    assert reason_of(exc.value) == "port_kind_mismatch"


def test_dialect_registries_are_immutable():
    with pytest.raises(TypeError):
        PIPELINE_DIALECT.ops["pipeline.hack"] = PIPELINE_DIALECT.ops["pipeline.stage"]  # type: ignore[index]


def test_format_mlir_op_renders_readable_one_line_ir():
    line = format_mlir_op(_sample_infer())
    assert line.startswith("%prefill = pipeline.infer(%preprocess : !pipeline.token_ids)")
    assert 'arbitration = "static_split"' in line
    assert "expected_ms = 1.2" in line
    assert line.endswith("-> !pipeline.kv_cache")


@pytest.mark.skipif(not MLIR_SDK_AVAILABLE, reason="optional [mlir] extra (xdsl) not installed")
def test_xdsl_mlir_sdk_dialect_ops_types_and_verified_printer():
    """Real MLIR SDK classes inherit xdsl IRDLOperation / TypeAttribute and verify cleanly."""
    from xdsl.ir import Dialect, ParametrizedAttribute, TypeAttribute
    from xdsl.irdl import IRDLOperation

    from paretoplanner.pipeline.dialect import (
        MLIR_TYPE_MAP,
        XDSL_PIPELINE_DIALECT,
        PipelineInferOp,
        PipelineModuleOp,
        PipelineStageOp,
    )

    assert isinstance(XDSL_PIPELINE_DIALECT, Dialect)
    assert XDSL_PIPELINE_DIALECT.name == "pipeline"

    for op_cls in (PipelineModuleOp, PipelineStageOp, PipelineInferOp):
        assert issubclass(op_cls, IRDLOperation)
    assert set(MLIR_TYPE_MAP) == set(PortKind)
    for type_cls in MLIR_TYPE_MAP.values():
        assert issubclass(type_cls, ParametrizedAttribute)
        assert issubclass(type_cls, TypeAttribute)

    module = to_mlir_module([_sample_infer(), _sample_stage()])
    assert isinstance(module, PipelineModuleOp)
    assert len(module.regions) == 1
    body_ops = list(module.regions[0].blocks[0].ops)
    assert [op.name for op in body_ops] == ["pipeline.stage", "pipeline.infer"]
    assert all(len(op.regions) == 0 and len(op.results) == 1 for op in body_ops)

    text = print_mlir_module([_sample_infer(), _sample_stage()])
    assert '"pipeline.module"' in text
    assert '"pipeline.stage"' in text
    assert '"pipeline.infer"' in text
    assert "!pipeline.token_ids" in text
    assert "!pipeline.kv_cache" in text


@pytest.mark.skipif(not MLIR_SDK_AVAILABLE, reason="optional [mlir] extra (xdsl) not installed")
def test_dialect_lowers_measured_hf_models_mlx_modal_qualcomm():
    """Lower the measured HF fixture (LFM2-350M on M4+L4, SmolLM2-135M on S24) to verified MLIR."""
    members = json.loads(FIXTURE.read_text())["members"]
    m4, l4, qc = members["apple-m4-metal"], members["nvidia-l4"], members["qualcomm-s24-htp"]

    prefill_ms_m4 = per_token_ms(m4, "prefill")
    prefill_ms_l4 = per_token_ms(l4, "prefill")
    prefill_derived = max(prefill_ms_m4, prefill_ms_l4)
    prefill_fed = FederationSpec(
        members=(
            as_member("m4-metal", m4, 60.0, prefill_ms_m4),
            as_member("l4-cloud", l4, 40.0, prefill_ms_l4),
        ),
        aggregation="max",
        derived_ms=prefill_derived,
    )

    qc_per_tok = round(qc["graph_exec_ms"] / qc["seq_len"], 6)
    decode_ms_m4 = per_token_ms(m4, "decode")
    decode_derived = max(decode_ms_m4, qc_per_tok)
    decode_fed = FederationSpec(
        members=(
            as_member("m4-metal", m4, 60.0, decode_ms_m4),
            as_member("s24-htp", qc, 40.0, qc_per_tok),
        ),
        aggregation="max",
        derived_ms=decode_derived,
    )

    stages = [
        _sample_stage(),
        PipelineStageIR(
            id="prefill_m4_l4",
            op="pipeline.infer",
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.TOKEN_IDS,
            output_kind=PortKind.KV_CACHE,
            provenance=E.MEASURED,
            expected_ms=prefill_derived,
            arbitration=Arbitration.STATIC_SPLIT,
            operands=(PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS),),
            result=PipelineValueMeta(port_kind=PortKind.KV_CACHE, dtype="fp16"),
            meta=PipelineNodeMeta(
                stack_trace="measured:prefill", provenance=E.MEASURED, expected_ms=prefill_derived
            ),
            federation=prefill_fed,
        ),
        PipelineStageIR(
            id="decode_m4_s24",
            op="pipeline.infer",
            intent=StageIntent.DECODE,
            bound=StageBound.MEMORY_BANDWIDTH,
            input_kind=PortKind.KV_CACHE,
            output_kind=PortKind.TOKEN_IDS,
            provenance=E.MEASURED,
            expected_ms=decode_derived,
            arbitration=Arbitration.STATIC_SPLIT,
            operands=(PipelineOperand(producer_id="prefill_m4_l4", kind=PortKind.KV_CACHE),),
            result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS, dtype="fp16"),
            meta=PipelineNodeMeta(
                stack_trace="measured:decode", provenance=E.MEASURED, expected_ms=decode_derived
            ),
            federation=decode_fed,
        ),
    ]

    mlir_text = print_mlir_module(stages)
    assert '"pipeline.module"' in mlir_text
    assert "apple/m4-pro" in mlir_text
    assert "nvidia/ada-l4" in mlir_text
    assert "qualcomm/snapdragon-8gen3-adreno-750" in mlir_text
    assert "2081/2081" in mlir_text


@live_gate("host-probe")
@live_gate("modal-l4")
@live_gate("qai-hub")
@pytest.mark.skipif(not MLIR_SDK_AVAILABLE, reason="optional [mlir] extra (xdsl) not installed")
def test_live_dialect_benchmark_mlx_modal_qualcomm():
    """Live E2E: run predefined MLX + Modal probes and fetch Qualcomm AI Hub job, lower to MLIR."""
    import qai_hub

    # 1. Predefined MLX probe on local Apple Silicon (LiquidAI/LFM2-350M)
    mlx_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "probe_ir_mlx.py"),
            "--model",
            "LiquidAI/LFM2-350M",
            "--target",
            "apple/m4-pro",
            "--max-tokens",
            "32",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    mlx_json = json.loads(mlx_proc.stdout[mlx_proc.stdout.index("{") :])
    assert mlx_json["provenance"] == "measured"
    m4_ms = round(1000.0 / mlx_json["prefill_tok_s"], 6)

    # 2. Predefined ModalProbe on NVIDIA L4 (LiquidAI/LFM2-350M)
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "probe_modal.py"), "real_llm"],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    modal_json = json.loads(pathlib.Path("/tmp/paretoplanner-probes/real_llm.json").read_text())
    assert modal_json["provenance"] == "measured"
    l4_ms = round(1000.0 / modal_json["prefill_tok_s"], 6)

    # 3. Predefined Qualcomm AI Hub Workbench job (HuggingFaceTB/SmolLM2-135M on S24 HTP)
    qc_job = qai_hub.get_job("j5qj2nw4g")
    qc_prof = qc_job.download_profile()
    qc_exec_ms = round(qc_prof["execution_summary"]["estimated_inference_time"] / 1000.0, 4)
    assert qc_exec_ms > 0.0

    derived = max(m4_ms, l4_ms)
    fed = FederationSpec(
        members=(
            FederationMember(
                domain_id="m4-live",
                target_key="apple/m4-pro",
                share_pct=60.0,
                expected_ms=m4_ms,
                provenance=E.MEASURED,
                model=mlx_json["model"],
                notes=f"live MLX {mlx_json['device']} ({mlx_json['prefill_tok_s']} tok/s)",
            ),
            FederationMember(
                domain_id="l4-live",
                target_key="nvidia/ada-l4",
                share_pct=40.0,
                expected_ms=l4_ms,
                provenance=E.MEASURED,
                model=modal_json["model"],
                notes=f"live Modal {modal_json['device_name']} ({modal_json['prefill_tok_s']} tok/s)",
            ),
        ),
        aggregation="max",
        derived_ms=derived,
    )
    infer = PipelineStageIR(
        id="prefill_live",
        op="pipeline.infer",
        intent=StageIntent.PREFILL,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=PortKind.KV_CACHE,
        provenance=E.MEASURED,
        expected_ms=derived,
        arbitration=Arbitration.STATIC_SPLIT,
        operands=(PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS),),
        result=PipelineValueMeta(port_kind=PortKind.KV_CACHE, dtype="fp16"),
        meta=PipelineNodeMeta(
            stack_trace="live:mlx+modal+qai", provenance=E.MEASURED, expected_ms=derived
        ),
        federation=fed,
    )
    mlir_text = print_mlir_module([_sample_stage(), infer])
    assert '"pipeline.module"' in mlir_text
    assert "LiquidAI/LFM2-350M" in mlir_text
    assert "apple/m4-pro" in mlir_text
    assert "nvidia/ada-l4" in mlir_text
