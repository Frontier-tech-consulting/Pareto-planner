"""Gate ``G-ir-federation``: multi-vendor arbitration, aggregation, min_trust, and shares — Spec 16 §5."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    PIPELINE_DIALECT,
    Arbitration,
    FederationMember,
    FederationSpec,
    PipelineNodeMeta,
    PipelineStageIR,
    PipelineValueMeta,
    PortKind,
    reason_of,
    verify_operation,
)
from paretoplanner.standards import StageBound, StageIntent

pytestmark = pytest.mark.unit


def test_two_vendor_arbitration_aggregation_min_trust() -> None:
    """G-ir-federation: two vendors resolve with min_trust, aggregation, 100% split, 0 regions."""
    fed = FederationSpec(
        members=(
            FederationMember(
                domain_id="edge-apple",
                target_key="apple/m4-pro",
                share_pct=40.0,
                expected_ms=1.2,
                provenance=E.MEASURED,
            ),
            FederationMember(
                domain_id="cloud-amd",
                target_key="amd/cdna4-mi355x",
                share_pct=60.0,
                expected_ms=0.4,
                provenance=E.VENDOR_CLAIM,
            ),
        ),
        aggregation="max",
        derived_ms=1.2,
    )
    infer = PipelineStageIR(
        id="federated-prefill",
        op="pipeline.infer",
        intent=StageIntent.PREFILL,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=PortKind.KV_CACHE,
        expected_ms=1.2,
        provenance=E.VENDOR_CLAIM,
        arbitration=Arbitration.STATIC_SPLIT,
        result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
        meta=PipelineNodeMeta(
            stack_trace="test_federation:infer",
            provenance=E.VENDOR_CLAIM,
            expected_ms=1.2,
        ),
        federation=fed,
    )

    assert infer.effective_ms == pytest.approx(1.2)
    assert infer.effective_provenance is E.VENDOR_CLAIM
    assert PIPELINE_DIALECT.get_op(infer.op).num_results == 1
    assert PIPELINE_DIALECT.get_op(infer.op).num_regions == 0
    verify_operation(infer, regions=0)

    bad_fed = FederationSpec(
        members=(
            FederationMember(
                domain_id="edge-apple",
                target_key="apple/m4-pro",
                share_pct=30.0,
                expected_ms=1.0,
                provenance=E.MEASURED,
            ),
            FederationMember(
                domain_id="cloud-nvidia",
                target_key="nvidia/ada-l4",
                share_pct=30.0,
                expected_ms=1.0,
                provenance=E.MEASURED,
            ),
        ),
        aggregation="max",
        derived_ms=1.0,
    )
    with pytest.raises(ValidationError) as exc_share:
        PipelineStageIR(
            id="bad-shares",
            op="pipeline.infer",
            intent=StageIntent.PREFILL,
            bound=StageBound.COMPUTE,
            input_kind=PortKind.TOKEN_IDS,
            output_kind=PortKind.KV_CACHE,
            expected_ms=1.0,
            provenance=E.MEASURED,
            arbitration=Arbitration.STATIC_SPLIT,
            result=PipelineValueMeta(port_kind=PortKind.KV_CACHE),
            meta=PipelineNodeMeta(
                stack_trace="test_federation:bad_shares",
                provenance=E.MEASURED,
                expected_ms=1.0,
            ),
            federation=bad_fed,
        )
    assert reason_of(exc_share.value) == "federation_share_total"
