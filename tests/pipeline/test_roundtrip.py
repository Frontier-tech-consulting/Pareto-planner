"""Gate ``G-ir-roundtrip``: lossless JSON round-trip and pinned golden digest — Spec 16 §5."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import pytest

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
    PortKind,
    RangeConstraint,
)
from paretoplanner.standards import StageBound, StageIntent
from tests._helpers.determinism import assert_deterministic_rerun, canonical_digest

pytestmark = pytest.mark.golden

#: Pinned canonical digests for the Spec 16 federated + multi-port golden pipeline.
PINNED_CANONICAL_DIGEST = "1e4af5df34138f24"
PINNED_SHA256_DIGEST = "f73df859b0d351d6db1e9cf2e49167cd1c70a711bc7619755fd9b48e3e1456a5"


def _golden_pipeline() -> tuple[PipelineStageIR, ...]:
    seq_rc = {"seq_len": RangeConstraint(lower=1, upper=4096, provenance=E.MODELLED)}
    prep = PipelineStageIR(
        id="preprocess",
        intent=StageIntent.PREPROCESS,
        bound=StageBound.HOST_THROUGHPUT,
        input_kind=PortKind.BYTES,
        output_kind=PortKind.TOKEN_IDS,
        provenance=E.MODELLED,
        result=PipelineValueMeta(
            size=(1, "seq_len"), dtype="int64", device="cpu", port_kind=PortKind.TOKEN_IDS
        ),
        meta=PipelineNodeMeta(stack_trace="golden:preprocess", provenance=E.MODELLED),
        range_constraints=seq_rc,
    )
    fed = FederationSpec(
        members=(
            FederationMember(
                domain_id="edge-mlx",
                target_key="apple/m4-pro",
                share_pct=40.0,
                expected_ms=0.402,
                provenance=E.MEASURED,
            ),
            FederationMember(
                domain_id="cloud-amd",
                target_key="amd/cdna4-mi355x",
                share_pct=60.0,
                expected_ms=0.045,
                provenance=E.VENDOR_CLAIM,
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
        output_kind=PortKind.KV_CACHE,
        expected_ms=0.402,
        provenance=E.VENDOR_CLAIM,
        arbitration=Arbitration.STATIC_SPLIT,
        operands=(PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS),),
        result=PipelineValueMeta(
            size=(24, 2, 1, "seq_len", 64),
            dtype="fp16",
            device="federated",
            port_kind=PortKind.KV_CACHE,
        ),
        meta=PipelineNodeMeta(
            stack_trace="golden:prefill",
            provenance=E.VENDOR_CLAIM,
            expected_ms=0.402,
            source_ref="exported_program:golden_prefill",
        ),
        federation=fed,
        range_constraints=seq_rc,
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
        result=PipelineValueMeta(size=(1, 1), dtype="int64", port_kind=PortKind.TOKEN_IDS),
        meta=PipelineNodeMeta(stack_trace="golden:decode", provenance=E.MEASURED, expected_ms=16.88),
    )
    return (prep, prefill, decode)


def _sha256_canonical(stages: tuple[PipelineStageIR, ...]) -> str:
    payload = [json.loads(stage.model_dump_json()) for stage in stages]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def test_json_digest_lossless() -> None:
    """G-ir-roundtrip: model_dump_json -> model_validate_json is lossless and matches pinned digest."""
    stages = _golden_pipeline()
    raw_json = [stage.model_dump_json() for stage in stages]
    reloaded = tuple(PipelineStageIR.model_validate_json(text) for text in raw_json)

    assert reloaded == stages
    assert canonical_digest(stages) == canonical_digest(reloaded) == PINNED_CANONICAL_DIGEST
    assert _sha256_canonical(stages) == _sha256_canonical(reloaded) == PINNED_SHA256_DIGEST
    assert assert_deterministic_rerun(_golden_pipeline, runs=3, label="pipeline-ir") == (
        PINNED_CANONICAL_DIGEST
    )

    # ConversionTarget also survives lossless JSON round-trip deterministically.
    target = ConversionTarget(
        dialect="cuda",
        legal_ops=frozenset({"pipeline.stage", "pipeline.infer"}),
        legal_types=frozenset({PortKind.TOKEN_IDS, PortKind.KV_CACHE}),
        required_attrs=frozenset({"intent", "bound", "provenance"}),
        provenance=E.MEASURED,
    )
    assert ConversionTarget.model_validate_json(target.model_dump_json()) == target


def test_json_digest_is_independent_of_pythonhashseed() -> None:
    """Sorted frozenset serializers guarantee identical JSON digests across PYTHONHASHSEED."""
    script = (
        "from tests.pipeline.test_roundtrip import _golden_pipeline, _sha256_canonical\n"
        "print(_sha256_canonical(_golden_pipeline()))\n"
    )
    digests = []
    for seed in ("1", "42", "9999"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        digests.append(proc.stdout.strip())
    assert digests == [PINNED_SHA256_DIGEST, PINNED_SHA256_DIGEST, PINNED_SHA256_DIGEST]
