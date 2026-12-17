"""Gate ``G-ir-model``: frozen models, published enums, and unlabelled-latency refusal — Spec 16 §5."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    PipelineNodeMeta,
    PipelineStageIR,
    PipelineValueMeta,
    PortKind,
    reason_of,
)
from paretoplanner.standards import StageBound, StageIntent

pytestmark = pytest.mark.unit


def test_frozen_attrs_and_unlabelled_latency() -> None:
    """G-ir-model: PipelineStageIR is frozen; enums enforced; unlabelled latency fails by name."""
    stage = PipelineStageIR(
        id="prefill",
        intent=StageIntent.PREFILL,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=PortKind.KV_CACHE,
        expected_ms=1.25,
        provenance=E.MEASURED,
        result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
        meta=PipelineNodeMeta(
            stack_trace="test_ir_model:prefill",
            provenance=E.MEASURED,
            expected_ms=1.25,
        ),
    )

    assert stage.intent is StageIntent.PREFILL
    assert stage.bound is StageBound.COMPUTE
    assert stage.provenance is E.MEASURED

    with pytest.raises(ValidationError):
        stage.id = "mutated"

    with pytest.raises(ValidationError) as exc_unverified:
        PipelineStageIR(
            id="bad_lat",
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.TOKEN_IDS,
            output_kind=PortKind.KV_CACHE,
            expected_ms=2.0,
            provenance=E.UNVERIFIED,
            result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
            meta=PipelineNodeMeta(
                stack_trace="test_ir_model:bad_lat",
                provenance=E.UNVERIFIED,
                expected_ms=2.0,
            ),
        )
    assert reason_of(exc_unverified.value) == "unlabelled_latency"

    with pytest.raises(ValidationError) as exc_missing:
        PipelineStageIR.model_validate(
            {
                "id": "no_prov",
                "intent": StageIntent.PREPROCESS,
                "bound": StageBound.HOST_THROUGHPUT,
                "input_kind": PortKind.BYTES,
                "output_kind": PortKind.TOKEN_IDS,
                "result": {"port_kind": PortKind.TOKEN_IDS},
                "meta": {"stack_trace": "test_ir_model:no_prov", "provenance": E.MODELLED},
            }
        )
    assert reason_of(exc_missing.value) == "missing_provenance"
