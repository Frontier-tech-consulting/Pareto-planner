"""Canonical workload-to-IR compiler — Spec 16 §4 / gate ``G-ir-compile`` (ticket #7).

Synthesises the canonical pipeline chain (``etl? -> preprocess -> prefill -> decode -> postprocess``)
from a coarse :class:`paretoplanner.workload.WorkloadSpec`, enforcing every Spec 16 honesty rule:

* **No invented latency:** ``expected_ms`` is ``None`` on every emitted operation.
* **Explicit topology provenance:** every operation carries ``EvidenceStatus.MODELLED``.
* **Declaration-site meta:** ``PipelineNodeMeta.stack_trace`` records the caller callsite.
* **No wildcard blind spots:** ``decode`` narrows ``PortKind.ANY`` via ``accepted_input_kinds``
  and per-slot ``input_ports`` (``kv`` + ``tokens``).
* **No invented architecture:** KV tensor shapes and dtypes are populated only when
  ``workload.model_arch`` is present; otherwise ``size`` and ``dtype`` remain ``None``.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from paretoplanner.evidence import EvidenceStatus
from paretoplanner.pipeline.dialect import verify_operation
from paretoplanner.pipeline.ir import (
    PipelineNodeMeta,
    PipelineOperand,
    PipelineStageIR,
    PipelineValueMeta,
    PortConstraint,
    PortKind,
    RangeConstraint,
    topological_order,
)
from paretoplanner.standards import StageBound, StageIntent
from paretoplanner.workload import ModelArchSpec, WorkloadSpec

__all__ = ["compile_workload"]

_ETL_STAGE_NAMES: frozenset[str] = frozenset({"etl", "ingest", "data"})
_ETL_CONFIG_KEYS: frozenset[str] = frozenset({"etl", "corpus", "data_plane"})


def _declaration_site(workload_name: str, stage_id: str) -> str:
    """Capture the caller's file and line number for ``PipelineNodeMeta.stack_trace``."""
    for frame in inspect.stack()[1:]:
        if frame.filename != __file__:
            return f"{Path(frame.filename).name}:{frame.lineno}:{workload_name}:{stage_id}"
    return f"compile_workload:{workload_name}:{stage_id}"


def _needs_etl(workload: WorkloadSpec, include_etl: bool | None) -> bool:
    """Determine whether an upstream ``etl`` stage should be emitted."""
    if include_etl is not None:
        return include_etl
    return any(
        stage.name.lower() in _ETL_STAGE_NAMES or bool(_ETL_CONFIG_KEYS & stage.config.keys())
        for stage in workload.stages
    )


def _kv_dtype_for_arch(arch: ModelArchSpec) -> str:
    """Map ``ModelArchSpec.kv_bits`` to a declared dtype string without vendor branching."""
    if arch.kv_bits == 16:
        return "fp16"
    if arch.kv_bits == 32:
        return "fp32"
    if arch.kv_bits in (4, 8):
        return f"int{arch.kv_bits}"
    return f"kv{arch.kv_bits}b"


def compile_workload(
    workload: WorkloadSpec,
    *,
    include_etl: bool | None = None,
) -> tuple[PipelineStageIR, ...]:
    """Compile a :class:`WorkloadSpec` into the canonical Spec 16 pipeline IR chain.

    Synthesises ``etl? -> preprocess -> prefill -> decode -> postprocess`` with sequential
    edges (plus the ``preprocess -> decode`` token-ID edge), ``expected_ms=None`` throughout,
    ``EvidenceStatus.MODELLED`` synthetic topology provenance, and declaration-site
    ``stack_trace`` metadata.

    Args:
        workload: Coarse workload specification containing ``stages``, ``traffic``, and optional
            ``model_arch``.
        include_etl: Explicit override for emitting the leading ``etl`` stage. When ``None``,
            emits ``etl`` only if a workload stage declares ETL/ingest/corpus metadata.

    Returns:
        Topologically ordered tuple of verified :class:`PipelineStageIR` operations.
    """
    prov = EvidenceStatus.MODELLED
    concurrency = workload.traffic.concurrency
    seq_rc = RangeConstraint(
        lower=workload.traffic.input_tokens_min,
        upper=workload.traffic.input_tokens_max,
        provenance=prov,
    )
    out_rc = RangeConstraint(
        lower=1,
        upper=workload.traffic.output_tokens,
        provenance=prov,
    )

    stages: list[PipelineStageIR] = []
    has_etl = _needs_etl(workload, include_etl)

    if has_etl:
        stages.append(
            PipelineStageIR(
                id="etl",
                intent=StageIntent.ETL,
                bound=StageBound.HOST_THROUGHPUT,
                input_kind=PortKind.BYTES,
                output_kind=PortKind.BYTES,
                expected_ms=None,
                provenance=prov,
                result=PipelineValueMeta(device="cpu", port_kind=PortKind.BYTES),
                meta=PipelineNodeMeta(
                    stack_trace=_declaration_site(workload.name, "etl"),
                    provenance=prov,
                ),
            )
        )

    prep_operands = (
        (PipelineOperand(producer_id="etl", kind=PortKind.BYTES),) if has_etl else ()
    )
    preprocess = PipelineStageIR(
        id="preprocess",
        intent=StageIntent.PREPROCESS,
        bound=StageBound.HOST_THROUGHPUT,
        input_kind=PortKind.BYTES,
        output_kind=PortKind.TOKEN_IDS,
        expected_ms=None,
        provenance=prov,
        operands=prep_operands,
        result=PipelineValueMeta(
            size=(concurrency, "seq_len"),
            dtype="int64",
            device="cpu",
            port_kind=PortKind.TOKEN_IDS,
        ),
        meta=PipelineNodeMeta(
            stack_trace=_declaration_site(workload.name, "preprocess"),
            provenance=prov,
        ),
        range_constraints={"seq_len": seq_rc},
    )
    stages.append(preprocess)

    if workload.model_arch is not None:
        arch = workload.model_arch
        kv_meta = PipelineValueMeta(
            size=(arch.num_layers, 2, concurrency, "seq_len", arch.head_dim),
            dtype=_kv_dtype_for_arch(arch),
            port_kind=PortKind.KV_CACHE,
        )
        prefill_rc: dict[str, RangeConstraint] = {"seq_len": seq_rc}
    else:
        kv_meta = PipelineValueMeta(port_kind=PortKind.KV_CACHE)
        prefill_rc = {}

    prefill = PipelineStageIR(
        id="prefill",
        intent=StageIntent.PREFILL,
        bound=StageBound.COMPUTE,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=PortKind.KV_CACHE,
        expected_ms=None,
        provenance=prov,
        operands=(PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS),),
        result=kv_meta,
        meta=PipelineNodeMeta(
            stack_trace=_declaration_site(workload.name, "prefill"),
            provenance=prov,
        ),
        range_constraints=prefill_rc,
    )
    stages.append(prefill)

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
        expected_ms=None,
        provenance=prov,
        operands=(
            PipelineOperand(producer_id="prefill", kind=PortKind.KV_CACHE, port_name="kv"),
            PipelineOperand(producer_id="preprocess", kind=PortKind.TOKEN_IDS, port_name="tokens"),
        ),
        result=PipelineValueMeta(
            size=(concurrency, "out_len"),
            dtype="int64",
            port_kind=PortKind.TOKEN_IDS,
        ),
        meta=PipelineNodeMeta(
            stack_trace=_declaration_site(workload.name, "decode"),
            provenance=prov,
        ),
        range_constraints={"out_len": out_rc},
    )
    stages.append(decode)

    postprocess = PipelineStageIR(
        id="postprocess",
        intent=StageIntent.POSTPROCESS,
        bound=StageBound.HOST_THROUGHPUT,
        input_kind=PortKind.TOKEN_IDS,
        output_kind=PortKind.STRUCTURED,
        expected_ms=None,
        provenance=prov,
        operands=(PipelineOperand(producer_id="decode", kind=PortKind.TOKEN_IDS),),
        result=PipelineValueMeta(device="cpu", port_kind=PortKind.STRUCTURED),
        meta=PipelineNodeMeta(
            stack_trace=_declaration_site(workload.name, "postprocess"),
            provenance=prov,
        ),
    )
    stages.append(postprocess)

    ordered = topological_order(stages)
    for stage in ordered:
        verify_operation(stage, regions=0)
    return ordered
