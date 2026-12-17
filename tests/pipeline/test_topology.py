"""Gate ``G-ir-edges``: topology validation, error messages, and branching DAG ordering — Spec 16 §5."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    PipelineNodeMeta,
    PipelineOperand,
    PipelineStageIR,
    PipelineValueMeta,
    PortConstraint,
    PortContractError,
    PortKind,
    TopologyError,
    reason_of,
    topological_order,
)
from paretoplanner.standards import StageBound, StageIntent

pytestmark = pytest.mark.unit


def _node(
    sid: str,
    intent: StageIntent = StageIntent.PREFILL,
    ik: PortKind = PortKind.TOKEN_IDS,
    ok: PortKind = PortKind.TOKEN_IDS,
    ups: tuple[str, ...] = (),
    operand_kind: PortKind | None = None,
) -> PipelineStageIR:
    return PipelineStageIR(
        id=sid,
        intent=intent,
        bound=StageBound.COMPUTE,
        input_kind=ik,
        output_kind=ok,
        provenance=E.MODELLED,
        operands=tuple(PipelineOperand(producer_id=u, kind=operand_kind or ik) for u in ups),
        result=PipelineValueMeta(port_kind=ok),
        meta=PipelineNodeMeta(stack_trace=f"test_topology:{sid}", provenance=E.MODELLED),
    )


def test_duplicate_dangling_cycle_port_mismatch() -> None:
    """G-ir-edges: duplicate id, dangling edge, cycle path, port mismatch, and branching DAG."""
    with pytest.raises(TopologyError) as exc_dup:
        topological_order([_node("dup"), _node("dup")])
    assert reason_of(exc_dup.value) == "duplicate_stage_id"
    assert "dup" in str(exc_dup.value)

    with pytest.raises(TopologyError) as exc_dang:
        topological_order([_node("consumer", ups=("missing_prod",))])
    assert reason_of(exc_dang.value) == "dangling_edge"
    assert "consumer" in str(exc_dang.value) and "missing_prod" in str(exc_dang.value)

    with pytest.raises(TopologyError) as exc_cyc:
        topological_order([_node("a", ups=("b",)), _node("b", ups=("a",))])
    assert reason_of(exc_cyc.value) == "cycle_detected"
    assert "a -> b -> a" in str(exc_cyc.value)

    with pytest.raises(ValidationError) as exc_port:
        _node("bad_port", ik=PortKind.TOKEN_IDS, ups=("src",), operand_kind=PortKind.BYTES)
    assert reason_of(exc_port.value) == "port_kind_mismatch"

    with pytest.raises(PortContractError) as exc_op:
        topological_order(
            [
                _node("src", ik=PortKind.BYTES, ok=PortKind.BYTES),
                _node("dst", ik=PortKind.ANY, ok=PortKind.TOKEN_IDS, ups=("src",), operand_kind=PortKind.TOKEN_IDS),
            ]
        )
    assert reason_of(exc_op.value) == "operand_mismatch"

    # Valid branching DAG: preprocess -> prefill -> decode (kv + tokens) -> postprocess.
    prep = _node("preprocess", StageIntent.PREPROCESS, PortKind.BYTES, PortKind.TOKEN_IDS)
    prefill = _node("prefill", StageIntent.PREFILL, PortKind.TOKEN_IDS, PortKind.KV_CACHE, ups=("preprocess",))
    decode = PipelineStageIR(
        id="decode",
        intent=StageIntent.DECODE,
        bound=StageBound.MEMORY_BANDWIDTH,
        input_kind=PortKind.ANY,
        input_ports=(
            PortConstraint(name="kv", allowed_kinds=frozenset({PortKind.KV_CACHE})),
            PortConstraint(name="tokens", allowed_kinds=frozenset({PortKind.TOKEN_IDS})),
        ),
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        operands=(
            PipelineOperand(producer_id="prefill", kind=PortKind.KV_CACHE, port_name="kv"),
            PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS, port_name="tokens"),
        ),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=PipelineNodeMeta(stack_trace="test_topology:decode", provenance=E.MODELLED),
    )
    post = _node("postprocess", StageIntent.POSTPROCESS, PortKind.TOKEN_IDS, PortKind.STRUCTURED, ups=("decode",))

    ordered = topological_order([post, decode, prefill, prep])
    assert [s.id for s in ordered] == ["preprocess", "prefill", "decode", "postprocess"]
