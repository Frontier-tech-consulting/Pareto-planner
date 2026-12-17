"""Gate ``G-ir-export``: torch.export Node.meta, FakeTensor, SymInt, and Pytree mapping — Spec 16 §5."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    PYTREE_PORT_TABLE,
    ExportAlignmentError,
    PipelineNodeMeta,
    PipelineStageIR,
    PipelineValueMeta,
    PortKind,
    RangeConstraint,
    port_kind_for_pytree,
    reason_of,
)
from paretoplanner.standards import StageBound, StageIntent

pytestmark = pytest.mark.unit


def test_node_meta_fake_tensor_symint_pytree_mapping() -> None:
    """G-ir-export: guaranteed meta keys, FakeTensor metadata, SymInt bounds, and Pytree rules."""
    seq_rc = RangeConstraint(lower=1, upper=4096, provenance=E.MODELLED)
    val = PipelineValueMeta(
        size=(24, 2, 1, "seq_len", 64),
        dtype="fp16",
        device="metal",
        port_kind=port_kind_for_pytree("Tuple", declared=PortKind.KV_CACHE),
    )
    meta = PipelineNodeMeta(
        stack_trace="test_export_alignment.py:prefill",
        val=val,
        provenance=E.MODELLED,
        source_ref="exported_program:lfm2_350m",
    )
    stage = PipelineStageIR(
        id="prefill",
        intent=StageIntent.PREFILL,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=PortKind.KV_CACHE,
        provenance=E.MODELLED,
        result=val,
        meta=meta,
        range_constraints={"seq_len": seq_rc},
    )

    assert set(stage.meta.model_dump()) == {
        "stack_trace",
        "val",
        "nn_module_stack",
        "provenance",
        "expected_ms",
        "source_ref",
    }
    assert "test_export_alignment.py" in stage.meta.stack_trace
    assert stage.result.symbols() == frozenset({"seq_len"})

    # Pytree table covers all 15 torch.export types and never guesses token_ids / kv_cache.
    assert len(PYTREE_PORT_TABLE) == 15
    assert port_kind_for_pytree("Tensor") is PortKind.TENSOR
    assert port_kind_for_pytree("Dict") is PortKind.STRUCTURED
    assert port_kind_for_pytree("Tensor", declared=PortKind.TOKEN_IDS) is PortKind.TOKEN_IDS

    with pytest.raises(ExportAlignmentError) as exc_pytree:
        port_kind_for_pytree("int", declared=PortKind.KV_CACHE)
    assert reason_of(exc_pytree.value) == "port_kind_mismatch"

    # Unknown SymInt symbol fails with unknown_symint.
    with pytest.raises(ValidationError) as exc_sym:
        PipelineStageIR(
            id="unbounded",
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.TOKEN_IDS,
            output_kind=PortKind.KV_CACHE,
            provenance=E.MODELLED,
            result=val,
            meta=meta,
            range_constraints={},
        )
    assert reason_of(exc_sym.value) == "unknown_symint"
