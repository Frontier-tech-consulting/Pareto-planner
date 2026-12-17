"""Gate ``G-ir-dossier`` and integration tests for ``cmd_plan.build_document`` — Spec 16 §4–5."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    Arbitration,
    ConversionTarget,
    FederationMember,
    LoweringError,
    PipelineBuilder,
    PipelineNodeMeta,
    PipelineOperand,
    PipelineStageIR,
    PipelineValueMeta,
    PortContractError,
    PortKind,
    RangeConstraint,
    TopologyError,
    reason_of,
)
from paretoplanner.planner.cli_support import ExitCode
from paretoplanner.planner.cmd_plan import (
    HostVsAcceleratorBreakdown,
    PipelineIRDossier,
    build_document,
    run_plan,
)
from paretoplanner.planner.core import build_plan_dossier
from paretoplanner.planner.render import render_dossier_markdown
from paretoplanner.standards import StageBound, StageIntent
from tests._helpers.records import record_factory

pytestmark = pytest.mark.integration


def _measured_apple_amd_pipeline() -> tuple[PipelineStageIR, ...]:
    """Build a realistic Apple MLX + AMD MI355X pipeline with host and accelerator latencies."""
    seq_rc = {"seq_len": RangeConstraint(lower=1, upper=4096, provenance=E.MEASURED)}
    members = (
        FederationMember(
            domain_id="edge-apple-mlx",
            target_key="apple/m4-pro",
            share_pct=30.0,
            expected_ms=0.5,
            provenance=E.MEASURED,
        ),
        FederationMember(
            domain_id="cloud-amd-mi355x",
            target_key="amd/cdna4-mi355x",
            share_pct=70.0,
            expected_ms=0.2,
            provenance=E.VENDOR_CLAIM,
        ),
    )
    return (
        PipelineBuilder("dossier-demo")
        .preprocess(
            expected_ms=1.5,
            provenance=E.MEASURED,
            result_meta=PipelineValueMeta(
                size=(1, "seq_len"), dtype="int64", port_kind=PortKind.TOKEN_IDS
            ),
            range_constraints=seq_rc,
        )
        .infer(
            id="prefill",
            intent=StageIntent.PREFILL,
            members=members,
            arbitration=Arbitration.STATIC_SPLIT,
            derived_ms=0.5,
        )
        .decode(expected_ms=8.0, provenance=E.MEASURED)
        .postprocess(expected_ms=0.5, provenance=E.MEASURED)
        .build()
    )


def test_dossier_ir_and_breakdown_refuses_defective(tmp_path: Path) -> None:
    """G-ir-dossier: emits pipeline_ir + host-vs-accel ms breakdown and refuses defective IR."""
    records = [record_factory(provenance="measured")]
    dossier = build_plan_dossier(records, workload_name="dossier-demo")
    stages = _measured_apple_amd_pipeline()

    target = ConversionTarget(
        dialect="rocm_mlx_hybrid",
        legal_ops=frozenset({"pipeline.stage", "pipeline.infer"}),
        legal_types=frozenset(PortKind),
        required_attrs=frozenset({"intent", "bound", "provenance", "meta"}),
        provenance=E.MEASURED,
    )
    doc = build_document(
        workload_name="dossier-demo",
        records=records,
        dossier=dossier,
        amdahl=None,
        environment_name="hybrid-mlx-mi355x",
        pipeline_ir=stages,
        lowering_target=target,
    )

    # Verify required pipeline_ir keys from Spec 16 §5 G-ir-dossier.
    ir_block = doc["pipeline_ir"]
    assert {
        "dialect",
        "ops",
        "types",
        "attributes",
        "meta",
        "nodes",
        "edges",
        "port_kinds",
        "provenance",
        "range_constraints",
        "lowered",
    } <= set(ir_block)
    assert ir_block["dialect"] == "pipeline"
    assert ir_block["ops"] == ["pipeline.infer", "pipeline.stage"]
    assert ir_block["provenance"]["overall"] == "vendor_claim"
    assert PipelineIRDossier.model_validate(ir_block).dialect == "pipeline"

    # Verify host-vs-accelerator ms breakdown:
    # host = preprocess (1.5) + postprocess (0.5) = 2.0 ms
    # accelerator = prefill (0.5) + decode (8.0) = 8.5 ms
    # total = 10.5 ms -> host_share_pct = round(100 * 2.0 / 10.5, 2) = 19.05
    bd = doc["pipeline_latency_breakdown"]
    assert HostVsAcceleratorBreakdown.model_validate(bd).total_ms == pytest.approx(10.5)
    assert bd["host_ms"] == pytest.approx(2.0)
    assert bd["accelerator_ms"] == pytest.approx(8.5)
    assert bd["total_ms"] == pytest.approx(10.5)
    assert bd["host_share_pct"] == pytest.approx(19.05)
    assert bd["unrecorded_stage_ids"] == []

    # Markdown memo renders the Pipeline IR section cleanly.
    md_path = render_dossier_markdown(doc, tmp_path / "dossier.md")
    md_text = md_path.read_text()
    assert "## Pipeline IR (`pipeline`)" in md_text
    assert "host ms: **2.0**" in md_text

    # Unrecorded latencies stay None (never 0.0).
    unrecorded_stages = PipelineBuilder("unrecorded").preprocess().prefill().decode().build()
    doc_unrecorded = build_document(
        workload_name="unrecorded",
        records=records,
        dossier=dossier,
        amdahl=None,
        environment_name=None,
        pipeline_ir=unrecorded_stages,
    )
    bd_unrec = doc_unrecorded["pipeline_latency_breakdown"]
    assert bd_unrec["host_ms"] is None
    assert bd_unrec["accelerator_ms"] is None
    assert bd_unrec["total_ms"] is None
    assert bd_unrec["unrecorded_stage_ids"] == ["preprocess", "prefill", "decode"]

    # Defective IR 1: cycle -> TopologyError("cycle_detected")
    a = PipelineStageIR(
        id="a",
        intent=StageIntent.PREPROCESS,
        bound=StageBound.HOST_THROUGHPUT,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(PipelineOperand(producer_id="b", kind=PortKind.TOKEN_IDS),),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=PipelineNodeMeta(stack_trace="test:a", provenance=E.MODELLED),
    )
    b = PipelineStageIR(
        id="b",
        intent=StageIntent.PREFILL,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(PipelineOperand(producer_id="a", kind=PortKind.TOKEN_IDS),),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=PipelineNodeMeta(stack_trace="test:b", provenance=E.MODELLED),
    )
    with pytest.raises(TopologyError) as exc_cycle:
        build_document(
            workload_name="cyclic",
            records=records,
            dossier=dossier,
            amdahl=None,
            environment_name=None,
            pipeline_ir=[a, b],
        )
    assert reason_of(exc_cycle.value) == "cycle_detected"

    # Defective IR 2: model_construct bypassing init with unlabelled latency -> ValidationError("unlabelled_latency")
    mangled = PipelineStageIR.model_construct(
        id="mangled",
        op="pipeline.stage",
        intent=StageIntent.PREFILL,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.TOKEN_IDS,
        accepted_input_kinds=None,
        input_ports=(),
        output_kind=PortKind.KV_CACHE,
        expected_ms=1.23,
        provenance=E.UNVERIFIED,
        arbitration=None,
        operands=(),
        result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
        meta=PipelineNodeMeta(stack_trace="test:mangled", provenance=E.UNVERIFIED, expected_ms=1.23),
        federation=None,
        range_constraints={},
    )
    with pytest.raises(ValidationError) as exc_mangled:
        build_document(
            workload_name="mangled",
            records=records,
            dossier=dossier,
            amdahl=None,
            environment_name=None,
            pipeline_ir=[mangled],
        )
    assert reason_of(exc_mangled.value) == "unlabelled_latency"

    # Defective IR 3: operand_mismatch -> PortContractError("operand_mismatch")
    lying_decode = PipelineStageIR(
        id="decode",
        intent=StageIntent.DECODE,
        bound=StageBound.MEMORY_BANDWIDTH,
        input_kind=PortKind.ANY,
        accepted_input_kinds=frozenset({PortKind.KV_CACHE, PortKind.TOKEN_IDS}),
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(PipelineOperand(producer_id="prefill", kind=PortKind.TOKEN_IDS),),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=PipelineNodeMeta(stack_trace="test:decode", provenance=E.MODELLED),
    )
    with pytest.raises(PortContractError) as exc_op:
        build_document(
            workload_name="lying",
            records=records,
            dossier=dossier,
            amdahl=None,
            environment_name=None,
            pipeline_ir=[stages[0], stages[1], lying_decode],
        )
    assert reason_of(exc_op.value) == "operand_mismatch"

    # Defective IR 4: lowering failure -> LoweringError("unsupported_port_kind")
    narrow_target = ConversionTarget(
        dialect="npu_only",
        legal_ops=frozenset({"pipeline.stage", "pipeline.infer"}),
        legal_types=frozenset({PortKind.TOKEN_IDS}),
        required_attrs=frozenset({"provenance"}),
        provenance=E.MODELLED,
    )
    with pytest.raises(LoweringError) as exc_lower:
        build_document(
            workload_name="narrow",
            records=records,
            dossier=dossier,
            amdahl=None,
            environment_name=None,
            pipeline_ir=stages,
            lowering_target=narrow_target,
        )
    assert reason_of(exc_lower.value) == "unsupported_port_kind"


def test_run_plan_emits_pipeline_ir_and_breakdown_for_shipped_workload(tmp_path: Path) -> None:
    """run_plan automatically attaches pipeline_ir and pipeline_latency_breakdown."""
    out_json = tmp_path / "plan.json"
    out_md = tmp_path / "plan.md"
    empty_store = tmp_path / "empty.jsonl"
    empty_store.touch()

    code = run_plan(
        workload_path="examples/quickscale-rag.yaml",
        evidence_path=str(empty_store),
        environment_path="examples/fleet-qualcomm-edge-cloud.yaml",
        allow_modelled=True,
        out_path=str(out_json),
        render_path=str(out_md),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert code is ExitCode.OK

    payload = json.loads(out_json.read_text())
    assert [n["id"] for n in payload["pipeline_ir"]["nodes"]] == [
        "preprocess",
        "prefill",
        "decode",
        "postprocess",
    ]
    bd = payload["pipeline_latency_breakdown"]
    assert bd["host_ms"] is None
    assert bd["accelerator_ms"] is None
    assert bd["unrecorded_stage_ids"] == ["preprocess", "prefill", "decode", "postprocess"]
    assert "## Pipeline IR (`pipeline`)" in out_md.read_text()
