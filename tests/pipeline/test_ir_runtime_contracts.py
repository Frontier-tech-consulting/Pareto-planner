"""Integration TDD suite for pipeline IR runtime lifecycle and named failure gates.

Covers the end-to-end creation, validation, dialect verification, JSON serialization, and
explicit teardown of a realistic heterogeneous pipeline (Apple MLX edge + AMD MI355X cloud)
while exercising the four Spec 16 named failure contracts:

* ``operand_mismatch`` (cross-stage edge lie caught by ``topological_order``)
* ``unlabelled_number`` (numeric latency / bound / share lacking ``provenance``)
* ``missing_provenance`` (unmeasured stage / target omitting mandatory ``provenance``)
* ``missing_meta_field`` (missing ``PipelineNodeMeta`` or missing guaranteed schema keys)

Tier classification:
    * **Unit tests** (``tests/pipeline/test_ir.py``) validate single-model Pydantic contracts in
      isolation without disk or multi-stage runtime wiring.
    * **Integration tests** (this module, ``@pytest.mark.integration``) compose ``port_kind_for_pytree``,
      ``PortConstraint``, ``FederationSpec``, ``topological_order``, ``verify_operation``, JSON
      artifact persistence, and explicit fixture teardown.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    Arbitration,
    ConversionTarget,
    FederationMember,
    FederationSpec,
    PipelineNodeMeta,
    PipelineOperand,
    PipelineStageIR,
    PipelineValueMeta,
    PortConstraint,
    PortContractError,
    PortKind,
    RangeConstraint,
    port_kind_for_pytree,
    reason_of,
    topological_order,
    verify_operation,
)
from paretoplanner.standards import StageBound, StageIntent

pytestmark = pytest.mark.integration


@dataclass
class PipelineRuntimeSession:
    """In-process runtime context holding compiled pipeline stages and serialized IR artifact."""

    stages: tuple[PipelineStageIR, ...]
    artifact_path: Path
    stage_index: dict[str, PipelineStageIR] = field(default_factory=dict)
    torn_down: bool = False

    def __post_init__(self) -> None:
        self.stage_index = {stage.id: stage for stage in self.stages}

    def persist_json(self) -> Path:
        """Write the compiled pipeline IR to ``artifact_path`` as JSON."""
        payload = [json.loads(stage.model_dump_json()) for stage in self.stages]
        self.artifact_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self.artifact_path

    def reload_json(self) -> tuple[PipelineStageIR, ...]:
        """Reload and validate stages from ``artifact_path``."""
        raw = json.loads(self.artifact_path.read_text(encoding="utf-8"))
        return tuple(PipelineStageIR.model_validate(item) for item in raw)

    def teardown(self) -> None:
        """Release runtime state and remove temporary IR artifacts."""
        self.stage_index.clear()
        self.artifact_path.unlink(missing_ok=True)
        self.torn_down = True


def _build_realistic_apple_amd_stages() -> tuple[PipelineStageIR, ...]:
    """Construct a realistic Apple MLX (edge) + AMD MI355X (cloud) pipeline using Pytree mapping."""
    seq_bounds = {"seq_len": RangeConstraint(lower=1, upper=4096, provenance=E.MODELLED)}

    prep_out = port_kind_for_pytree("Tensor", declared=PortKind.TOKEN_IDS)
    prefill_out = port_kind_for_pytree("Tuple", declared=PortKind.KV_CACHE)
    post_out = port_kind_for_pytree("Dict")  # defaults to PortKind.STRUCTURED

    preprocess = PipelineStageIR(
        id="preprocess",
        intent=StageIntent.PREPROCESS,
        bound=StageBound.HOST_THROUGHPUT,
        input_kind=PortKind.BYTES,
        output_kind=prep_out,
        provenance=E.MODELLED,
        result=PipelineValueMeta(
            size=(1, "seq_len"), dtype="int64", device="cpu", port_kind=prep_out
        ),
        meta=PipelineNodeMeta(stack_trace="runtime:preprocess", provenance=E.MODELLED),
        range_constraints=seq_bounds,
    )

    prefill_fed = FederationSpec(
        members=(
            FederationMember(
                domain_id="edge-apple-mlx",
                target_key="apple/m4-pro",
                share_pct=30.0,
                expected_ms=0.402,
                provenance=E.MEASURED,
                notes="tools/probe_ir_mlx.py: Apple M4 Metal prefill",
            ),
            FederationMember(
                domain_id="cloud-amd-mi355x",
                target_key="amd/cdna4-mi355x",
                share_pct=70.0,
                expected_ms=0.045,
                provenance=E.VENDOR_CLAIM,
                notes="CDNA4 MI355X datasheet projection",
            ),
        ),
        aggregation="max",
        derived_ms=0.402,
    )

    prefill = PipelineStageIR(
        id="prefill",
        op="pipeline.infer",
        intent=StageIntent.PREFILL,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=prefill_out,
        expected_ms=0.402,
        provenance=E.VENDOR_CLAIM,
        arbitration=Arbitration.STATIC_SPLIT,
        operands=(PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS),),
        result=PipelineValueMeta(
            size=(24, 2, 1, "seq_len", 64),
            dtype="fp16",
            device="federated",
            port_kind=prefill_out,
        ),
        meta=PipelineNodeMeta(
            stack_trace="runtime:prefill",
            provenance=E.VENDOR_CLAIM,
            expected_ms=0.402,
            source_ref="exported_program:lfm2_350m_prefill",
        ),
        federation=prefill_fed,
        range_constraints=seq_bounds,
    )

    decode = PipelineStageIR(
        id="decode",
        intent=StageIntent.DECODE,
        bound=StageBound.MEMORY_BANDWIDTH,
        input_kind=PortKind.ANY,
        accepted_input_kinds=frozenset({PortKind.KV_CACHE, PortKind.TOKEN_IDS}),
        input_ports=(
            PortConstraint(name="kv", allowed_kinds=frozenset({PortKind.KV_CACHE})),
            PortConstraint(name="tokens", allowed_kinds=frozenset({PortKind.TOKEN_IDS})),
        ),
        output_kind=PortKind.TOKEN_IDS,
        expected_ms=16.88,
        provenance=E.MEASURED,
        operands=(
            PipelineOperand(producer_id="prefill", kind=PortKind.KV_CACHE, port_name="kv"),
            PipelineOperand(
                producer_id="preprocess", kind=PortKind.TOKEN_IDS, port_name="tokens"
            ),
        ),
        result=PipelineValueMeta(
            size=(1, 1), dtype="int64", device="apple/m4-pro", port_kind=PortKind.TOKEN_IDS
        ),
        meta=PipelineNodeMeta(
            stack_trace="runtime:decode", provenance=E.MEASURED, expected_ms=16.88
        ),
    )

    postprocess = PipelineStageIR(
        id="postprocess",
        intent=StageIntent.POSTPROCESS,
        bound=StageBound.HOST_THROUGHPUT,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=post_out,
        provenance=E.MODELLED,
        operands=(PipelineOperand(producer_id="decode", kind=PortKind.TOKEN_IDS),),
        result=PipelineValueMeta(port_kind=post_out),
        meta=PipelineNodeMeta(stack_trace="runtime:postprocess", provenance=E.MODELLED),
    )

    ordered = topological_order([postprocess, decode, prefill, preprocess])
    for stage in ordered:
        verify_operation(stage, regions=0)
    return ordered


@pytest.fixture
def pipeline_runtime(tmp_path: Path) -> Iterator[PipelineRuntimeSession]:
    """Provision a realistic pipeline runtime session and tear down artifacts unconditionally."""
    artifact = tmp_path / "pipeline_ir_runtime.json"
    stages = _build_realistic_apple_amd_stages()
    session = PipelineRuntimeSession(stages=stages, artifact_path=artifact)
    session.persist_json()
    try:
        yield session
    finally:
        session.teardown()
        assert session.torn_down is True
        assert not artifact.exists()
        assert session.stage_index == {}


def test_realistic_pipeline_runtime_setup_roundtrip_and_teardown(
    pipeline_runtime: PipelineRuntimeSession,
) -> None:
    """Full lifecycle: Pytree port mapping -> Apple+AMD federation -> disk JSON -> reload."""
    assert [s.id for s in pipeline_runtime.stages] == [
        "preprocess",
        "prefill",
        "decode",
        "postprocess",
    ]
    assert pipeline_runtime.artifact_path.exists()

    reloaded = pipeline_runtime.reload_json()
    assert reloaded == pipeline_runtime.stages

    prefill = pipeline_runtime.stage_index["prefill"]
    assert prefill.effective_provenance is E.VENDOR_CLAIM
    assert prefill.effective_ms == pytest.approx(0.402)


def test_operand_mismatch_across_federated_prefill_to_decode_edge(
    pipeline_runtime: PipelineRuntimeSession,
) -> None:
    """Integration: decode accepts KV_CACHE|TOKEN_IDS, but lying about prefill output raises operand_mismatch."""
    prep = pipeline_runtime.stage_index["preprocess"]
    prefill = pipeline_runtime.stage_index["prefill"]
    # Build a decode stage whose slot accepts {KV_CACHE, TOKEN_IDS}, but whose operand
    # falsely claims prefill emitted TOKEN_IDS (prefill actually emits KV_CACHE).
    miswired_decode = PipelineStageIR(
        id="decode",
        intent=StageIntent.DECODE,
        bound=StageBound.MEMORY_BANDWIDTH,
        input_kind=PortKind.ANY,
        input_ports=(
            PortConstraint(
                name="kv", allowed_kinds=frozenset({PortKind.KV_CACHE, PortKind.TOKEN_IDS})
            ),
            PortConstraint(name="tokens", allowed_kinds=frozenset({PortKind.TOKEN_IDS})),
        ),
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MEASURED,
        operands=(
            PipelineOperand(producer_id="prefill", kind=PortKind.TOKEN_IDS, port_name="kv"),
            PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS, port_name="tokens"),
        ),
        result=PipelineValueMeta(port_kind=PortKind.TOKEN_IDS),
        meta=PipelineNodeMeta(stack_trace="runtime:decode", provenance=E.MEASURED),
    )

    with pytest.raises(PortContractError) as exc:
        topological_order([prep, prefill, miswired_decode])
    assert reason_of(exc.value) == "operand_mismatch"


def test_runtime_rejects_unlabelled_number_on_stage_bound_and_member(
    pipeline_runtime: PipelineRuntimeSession,
) -> None:
    """Integration: numeric latency, RangeConstraint, or share without provenance raises unlabelled_number."""
    decode_dict = json.loads(pipeline_runtime.stage_index["decode"].model_dump_json())
    decode_dict.pop("provenance")
    with pytest.raises(ValidationError) as exc_stage:
        PipelineStageIR.model_validate(decode_dict)
    assert reason_of(exc_stage.value) == "unlabelled_number"

    with pytest.raises(ValidationError) as exc_rc:
        RangeConstraint.model_validate({"lower": 1, "upper": 4096})
    assert reason_of(exc_rc.value) == "unlabelled_number"

    with pytest.raises(ValidationError) as exc_member:
        FederationMember.model_validate(
            {
                "domain_id": "edge-apple-mlx",
                "target_key": "apple/m4-pro",
                "share_pct": 30.0,
                "expected_ms": 0.402,
            }
        )
    assert reason_of(exc_member.value) == "unlabelled_number"


def test_runtime_rejects_missing_provenance_on_unmeasured_stage_and_target(
    pipeline_runtime: PipelineRuntimeSession,
) -> None:
    """Integration: unmeasured stage or ConversionTarget lacking provenance raises missing_provenance."""
    post_dict = json.loads(pipeline_runtime.stage_index["postprocess"].model_dump_json())
    assert post_dict["expected_ms"] is None
    post_dict.pop("provenance")

    with pytest.raises(ValidationError) as exc_stage:
        PipelineStageIR.model_validate(post_dict)
    assert reason_of(exc_stage.value) == "missing_provenance"

    with pytest.raises(ValidationError) as exc_target:
        ConversionTarget.model_validate(
            {
                "dialect": "metal",
                "legal_ops": frozenset({"pipeline.stage", "pipeline.infer"}),
                "legal_types": frozenset({PortKind.TOKEN_IDS, PortKind.KV_CACHE}),
                "required_attrs": frozenset({"provenance"}),
            }
        )
    assert reason_of(exc_target.value) == "missing_provenance"


def test_runtime_rejects_missing_meta_field_and_cleans_up_state(
    pipeline_runtime: PipelineRuntimeSession,
) -> None:
    """Integration: missing meta or missing guaranteed meta key raises missing_meta_field."""
    prep_dict = json.loads(pipeline_runtime.stage_index["preprocess"].model_dump_json())

    no_meta = dict(prep_dict)
    no_meta.pop("meta")
    with pytest.raises(ValidationError) as exc_no_meta:
        PipelineStageIR.model_validate(no_meta)
    assert reason_of(exc_no_meta.value) == "missing_meta_field"

    missing_stack = json.loads(pipeline_runtime.stage_index["preprocess"].model_dump_json())
    missing_stack["meta"].pop("stack_trace")
    with pytest.raises(ValidationError) as exc_stack:
        PipelineStageIR.model_validate(missing_stack)
    assert reason_of(exc_stack.value) == "missing_meta_field"

    missing_meta_prov = json.loads(pipeline_runtime.stage_index["preprocess"].model_dump_json())
    missing_meta_prov["meta"].pop("provenance")
    with pytest.raises(ValidationError) as exc_prov:
        PipelineStageIR.model_validate(missing_meta_prov)
    assert reason_of(exc_prov.value) == "missing_meta_field"
