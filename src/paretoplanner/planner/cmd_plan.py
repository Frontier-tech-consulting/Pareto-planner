"""``paretoplanner plan`` — turn workload/environment YAML and evidence into a Pareto frontier dossier.

End-to-end use case:
    Given a user's **workload YAML** (token lengths, concurrency, SLO constraints), an
    **evidence store** (measured runs from GPUs, edge NPUs, and host-CPU ETL pipelines), and an
    optional **environment YAML** (projected hardware fleet), this module produces one auditable
    decision dossier containing:

    1. **Pareto frontier evaluation (`measured_frontier` vs. `modelled_frontier`):**
       Ranks ``scope="serving_e2e"`` configurations across cost (USD/1M tokens), latency
       (p95 ms), and quality. When ``--environment`` is supplied, simulated projections are
       merged by record ID so a real measurement can never be overwritten by a simulation.
    2. **Data ETL & Amdahl ceiling (`data_etl_amdahl`):**
       Keeps ``scope="data_etl"`` host ingestion records out of the serving Pareto frontier
       while pairing their millisecond wall time against the frontier's serving latency to
       compute the exact ETL share of pipeline time and the infinite accelerator speedup cap.
    3. **Compiled Pipeline IR & MLIR verification (`pipeline_ir` + `pipeline_latency_breakdown`):**
       Compiles the workload or user-supplied stages into the ``pipeline`` MLIR dialect,
       verifies every port contract and topology invariant, and breaks down host-vs-accelerator
       milliseconds. Defective graphs are refused before any dossier is written.
    4. **Provenance honesty gate:**
       Refuses to recommend any configuration backed by modelled/projected points unless the
       caller explicitly opts in with ``--allow-modelled``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TextIO

from pydantic import BaseModel, ConfigDict, Field

from paretoplanner.environments import Environment, load_environment
from paretoplanner.evidence import EvidenceRecord, EvidenceStatus, EvidenceStore, min_trust
from paretoplanner.pipeline import (
    DIALECT_NAMESPACE,
    MLIR_SDK_AVAILABLE,
    ConversionRegistry,
    ConversionTarget,
    DataStageTimings,
    PipelineStageIR,
    TopologyError,
    compile_workload,
    lower_pipeline,
    mlir_type,
    to_mlir_module,
    topological_order,
    verify_operation,
)
from paretoplanner.planner.cli_support import CliError, ExitCode
from paretoplanner.planner.core import PlannerConstraints, amdahl_ceiling, build_plan_dossier
from paretoplanner.planner.render import plot_frontier_svg, render_dossier_markdown
from paretoplanner.ports import AdapterRegistry, default_registry
from paretoplanner.simulate.engine import simulate
from paretoplanner.standards import StageBound
from paretoplanner.workload import WorkloadSpec


class PipelineEdgeDoc(BaseModel):
    """Directed operand edge recorded in the dossier's ``pipeline_ir`` block.

    Attributes:
        producer_id: Upstream stage identifier emitting the payload.
        consumer_id: Downstream stage identifier consuming the payload.
        port_kind: MLIR dialect type string (``!pipeline.<kind>``) crossing the edge.
        port_name: Optional target slot name when bound to ``PipelineStageIR.input_ports``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    producer_id: str = Field(min_length=1)
    consumer_id: str = Field(min_length=1)
    port_kind: str = Field(min_length=1)
    port_name: str | None = None


class StageTimingEntry(BaseModel):
    """Single stage row in :class:`HostVsAcceleratorBreakdown`.

    Attributes:
        stage_id: Pipeline operation identifier.
        intent: Published ``StageIntent`` value.
        bound: Dominating ``StageBound`` value.
        tier: ``"host"`` for ``StageBound.HOST_THROUGHPUT`` stages, else ``"accelerator"``.
        expected_ms: Declared latency in ms (``None`` when unrecorded; never ``0.0``).
        provenance: Effective ``EvidenceStatus`` of this stage.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage_id: str = Field(min_length=1)
    intent: str = Field(min_length=1)
    bound: str = Field(min_length=1)
    tier: Literal["host", "accelerator"]
    expected_ms: float | None = Field(default=None, gt=0.0)
    provenance: str = Field(min_length=1)


class HostVsAcceleratorBreakdown(BaseModel):
    """Host-vs-accelerator millisecond breakdown derived from verified ``PipelineStageIR`` ops.

    Preserves honesty: ``host_ms`` / ``accelerator_ms`` remain ``None`` whenever any stage in
    that tier lacks a recorded ``expected_ms``; partial measurements are surfaced separately in
    ``recorded_host_ms`` / ``recorded_accelerator_ms`` alongside ``unrecorded_stage_ids``.

    Attributes:
        host_ms: Total host-tier ms if every host stage is recorded, else ``None``.
        accelerator_ms: Total accelerator-tier ms if every accelerator stage is recorded, else ``None``.
        total_ms: Sum of ``host_ms + accelerator_ms`` when both tiers are complete, else ``None``.
        host_share_pct: Percentage of ``total_ms`` spent on host stages when complete, else ``None``.
        recorded_host_ms: Sum of recorded host stages when >=1 is recorded, else ``None``.
        recorded_accelerator_ms: Sum of recorded accelerator stages when >=1 is recorded, else ``None``.
        unrecorded_stage_ids: Stage IDs whose ``effective_ms`` is ``None``.
        provenance: Weakest ``EvidenceStatus`` across all stages in the breakdown.
        per_stage: Ordered per-stage timing rows.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    host_ms: float | None = None
    accelerator_ms: float | None = None
    total_ms: float | None = None
    host_share_pct: float | None = None
    recorded_host_ms: float | None = None
    recorded_accelerator_ms: float | None = None
    unrecorded_stage_ids: tuple[str, ...] = ()
    provenance: str = Field(min_length=1)
    per_stage: tuple[StageTimingEntry, ...] = ()

    @classmethod
    def from_stages(cls, ordered: Sequence[PipelineStageIR]) -> HostVsAcceleratorBreakdown:
        """Compute host-vs-accelerator latency breakdown from validated stages."""
        entries: list[StageTimingEntry] = []
        host_recorded: list[float] = []
        accel_recorded: list[float] = []
        host_missing = False
        accel_missing = False
        unrecorded: list[str] = []

        for stage in ordered:
            tier: Literal["host", "accelerator"] = (
                "host" if stage.bound is StageBound.HOST_THROUGHPUT else "accelerator"
            )
            ms = stage.effective_ms
            if ms is None:
                unrecorded.append(stage.id)
                if tier == "host":
                    host_missing = True
                else:
                    accel_missing = True
            elif tier == "host":
                host_recorded.append(ms)
            else:
                accel_recorded.append(ms)

            entries.append(
                StageTimingEntry(
                    stage_id=stage.id,
                    intent=stage.intent.value,
                    bound=stage.bound.value,
                    tier=tier,
                    expected_ms=ms,
                    provenance=stage.effective_provenance.value,
                )
            )

        rec_host = round(sum(host_recorded), 6) if host_recorded else None
        rec_accel = round(sum(accel_recorded), 6) if accel_recorded else None
        host_ms = None if host_missing else (rec_host if entries else None)
        accel_ms = None if accel_missing else (rec_accel if entries else None)

        # If a pipeline has zero stages in one tier (e.g. accelerator-only), complete total uses
        # the present tier's exact sum only when the other tier has zero stages — never when missing.
        has_host = any(e.tier == "host" for e in entries)
        has_accel = any(e.tier == "accelerator" for e in entries)
        if not has_host:
            host_ms = None
        if not has_accel:
            accel_ms = None

        if not host_missing and not accel_missing and (has_host or has_accel):
            total_ms = round((host_ms or 0.0) + (accel_ms or 0.0), 6)
            host_share_pct = (
                round(100.0 * (host_ms or 0.0) / total_ms, 2) if total_ms > 0.0 else None
            )
        else:
            total_ms = None
            host_share_pct = None

        overall_prov = (
            min_trust(*(s.effective_provenance for s in ordered))
            if ordered
            else EvidenceStatus.MODELLED
        )
        return cls(
            host_ms=host_ms,
            accelerator_ms=accel_ms,
            total_ms=total_ms,
            host_share_pct=host_share_pct,
            recorded_host_ms=rec_host,
            recorded_accelerator_ms=rec_accel,
            unrecorded_stage_ids=tuple(unrecorded),
            provenance=overall_prov.value,
            per_stage=tuple(entries),
        )


class PipelineIRDossier(BaseModel):
    """Complete ``pipeline_ir`` section embedded in a dossier document (Spec 16 §5).

    Attributes:
        dialect: MLIR dialect namespace (``"pipeline"``).
        ops: Distinct operation names present in the pipeline.
        types: Sorted ``!pipeline.*`` dialect types used across ports and edges.
        attributes: Sorted dialect attribute names carried across operations.
        meta: Per-stage guaranteed ``PipelineNodeMeta`` projections keyed by stage ID.
        nodes: Full lossless ``PipelineStageIR`` JSON dicts in topological order.
        edges: Directed operand edges with port kinds and optional slot names.
        port_kinds: Per-stage declared input/accepted/output ``PortKind`` contracts.
        provenance: Overall (``min_trust``) and per-stage provenance summary.
        range_constraints: Per-stage symbolic dimension bounds keyed by stage ID.
        lowered: Optional serialized ``LoweredPipeline`` when a ``ConversionTarget`` was lowered.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dialect: str = DIALECT_NAMESPACE
    ops: tuple[str, ...]
    types: tuple[str, ...]
    attributes: tuple[str, ...]
    meta: dict[str, dict[str, Any]]
    nodes: tuple[dict[str, Any], ...]
    edges: tuple[PipelineEdgeDoc, ...]
    port_kinds: dict[str, dict[str, Any]]
    provenance: dict[str, Any]
    range_constraints: dict[str, dict[str, dict[str, Any]]]
    lowered: dict[str, Any] | None = None


def _validate_stages_input(stages: Sequence[PipelineStageIR | Mapping[str, Any]]) -> tuple[PipelineStageIR, ...]:
    """Re-validate every stage (catching ``model_construct`` or raw-dict defects) before ordering."""
    if not stages:
        raise TopologyError("dangling_edge", "pipeline_ir is empty; at least one stage is required")
    validated: list[PipelineStageIR] = []
    for stage in stages:
        raw = dict(stage) if isinstance(stage, Mapping) else stage.model_dump(mode="python")
        validated.append(PipelineStageIR.model_validate(raw))
    return tuple(validated)


def build_pipeline_ir_section(
    stages: Sequence[PipelineStageIR | Mapping[str, Any]],
    *,
    lowering_target: ConversionTarget | None = None,
    registry: ConversionRegistry | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate, topologically order, and project a pipeline IR for the dossier.

    Refuses defective IRs before emitting anything: re-validates every stage schema, runs
    :func:`topological_order`, verifies dialect invariants via :func:`verify_operation` (and
    ``xdsl`` verification when ``[mlir]`` is installed), and optionally lowers against
    ``lowering_target``.

    Args:
        stages: Sequence of :class:`PipelineStageIR` nodes (or raw dicts) in any order.
        lowering_target: Optional adapter-injected :class:`ConversionTarget`.
        registry: Optional :class:`ConversionRegistry` for target-specific legalizers.

    Returns:
        Tuple ``(pipeline_ir_dict, pipeline_latency_breakdown_dict)``.
    """
    validated = _validate_stages_input(stages)
    ordered = topological_order(validated)

    for stage in ordered:
        verify_operation(stage, regions=0)

    if MLIR_SDK_AVAILABLE:
        to_mlir_module(ordered)

    lowered_dict: dict[str, Any] | None = None
    if lowering_target is not None:
        lowered_dict = lower_pipeline(ordered, lowering_target, registry=registry).model_dump(
            mode="json"
        )

    ops = tuple(sorted({stage.op for stage in ordered}))
    used_types: set[str] = set()
    used_attrs: set[str] = {"intent", "bound", "provenance", "meta"}
    edges: list[PipelineEdgeDoc] = []
    nodes: list[dict[str, Any]] = []
    meta_map: dict[str, dict[str, Any]] = {}
    port_map: dict[str, dict[str, Any]] = {}
    rc_map: dict[str, dict[str, dict[str, Any]]] = {}
    prov_per_stage: dict[str, str] = {}

    for stage in ordered:
        node_json = json.loads(stage.model_dump_json())
        nodes.append(node_json)
        meta_map[stage.id] = node_json["meta"]
        rc_map[stage.id] = node_json["range_constraints"]
        prov_per_stage[stage.id] = stage.effective_provenance.value

        used_types.add(mlir_type(stage.output_kind))
        for k in stage.effective_accepted_input_kinds:
            used_types.add(mlir_type(k))
        for operand in stage.operands:
            used_types.add(mlir_type(operand.kind))
            edges.append(
                PipelineEdgeDoc(
                    producer_id=operand.producer_id,
                    consumer_id=stage.id,
                    port_kind=mlir_type(operand.kind),
                    port_name=operand.port_name,
                )
            )

        if stage.expected_ms is not None:
            used_attrs.add("expected_ms")
        if stage.arbitration is not None:
            used_attrs.add("arbitration")
        if stage.federation is not None:
            used_attrs.add("federation")
        if stage.range_constraints:
            used_attrs.add("range_constraints")
        if stage.meta.source_ref is not None:
            used_attrs.add("source_ref")

        port_map[stage.id] = {
            "input_kind": stage.input_kind.value,
            "accepted_input_kinds": sorted(
                k.value for k in stage.effective_accepted_input_kinds
            ),
            "input_ports": node_json["input_ports"],
            "output_kind": stage.output_kind.value,
        }

    overall_prov = min_trust(*(s.effective_provenance for s in ordered))
    ir_dossier = PipelineIRDossier(
        ops=ops,
        types=tuple(sorted(used_types)),
        attributes=tuple(sorted(used_attrs)),
        meta=meta_map,
        nodes=tuple(nodes),
        edges=tuple(edges),
        port_kinds=port_map,
        provenance={"overall": overall_prov.value, "per_stage": prov_per_stage},
        range_constraints=rc_map,
        lowered=lowered_dict,
    )
    breakdown = HostVsAcceleratorBreakdown.from_stages(ordered)
    return ir_dossier.model_dump(mode="json"), breakdown.model_dump(mode="json")


def summarize_host_vs_accelerator(
    stages: Sequence[PipelineStageIR | Mapping[str, Any]],
) -> dict[str, Any]:
    """Return only the host-vs-accelerator millisecond breakdown for validated stages."""
    _, breakdown = build_pipeline_ir_section(stages)
    return breakdown


def merge_records(
    stored: Sequence[EvidenceRecord], simulated: Sequence[EvidenceRecord]
) -> tuple[EvidenceRecord, ...]:
    """Merge two record sets by id, preferring the more trustworthy one.

    Args:
        stored: Records already in the evidence store (possibly measured).
        simulated: Records produced by the in-process simulation (always modelled).

    Returns:
        One record per id. On a collision the record whose provenance is higher in
        :class:`~paretoplanner.evidence.EvidenceStatus` wins, so a projection can never displace a measurement.
    """
    order = {status: index for index, status in enumerate(EvidenceStatus)}
    by_id: dict[str, EvidenceRecord] = {}
    for record in (*stored, *simulated):
        existing = by_id.get(record.id)
        if existing is None or order.get(record.provenance, -1) > order.get(existing.provenance, -1):
            by_id[record.id] = record
    return tuple(by_id.values())


def _point(point: Any) -> dict[str, Any]:
    """Project a frontier point into the dossier's published shape."""
    return {
        "record_id": point.record_id,
        "provenance": point.provenance,
        "bound": point.bound,
        "quality": round(point.quality, 4),
        "cost_usd_per_1m": round(point.cost_usd_per_1m, 4),
        "latency_p95_ms": round(point.latency_p95_ms, 2),
        "config": point.config,
    }


class DataEtlRecordSummary(BaseModel):
    """Single ``scope="data_etl"`` timing entry projected into the dossier.

    Attributes:
        record_id: Evidence record identifier (``None`` for direct ``DataStageTimings`` input).
        engine: Data-plane engine key (for example, ``"dlt"`` or ``"mock"``).
        table_name: Destination table name, if declared.
        extract_ms: Extract duration in milliseconds, or ``None`` if not broken out.
        normalize_ms: Normalize duration in milliseconds, or ``None`` if not broken out.
        load_ms: Load duration in milliseconds, or ``None`` if not broken out.
        total_ms: End-to-end ETL wall time in milliseconds.
        rows_per_s: Sustained throughput in rows/s, if recorded.
        mb_per_s: Sustained throughput in decimal MB/s, if recorded.
        cpu_cost_usd: Host CPU cost in USD, or ``None`` when unpriced.
        provenance: Trust label (:class:`EvidenceStatus` value) for this ETL run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    record_id: str | None = None
    engine: str = Field(min_length=1)
    table_name: str | None = None
    extract_ms: float | None = Field(default=None, ge=0.0)
    normalize_ms: float | None = Field(default=None, ge=0.0)
    load_ms: float | None = Field(default=None, ge=0.0)
    total_ms: float = Field(gt=0.0)
    rows_per_s: float | None = Field(default=None, ge=0.0)
    mb_per_s: float | None = Field(default=None, ge=0.0)
    cpu_cost_usd: float | None = Field(default=None, ge=0.0)
    provenance: str = Field(min_length=1)


class DataEtlAmdahlSummary(BaseModel):
    """Amdahl ETL share of end-to-end pipeline time emitted in the dossier (ticket #8).

    Pairs host-side ``scope="data_etl"`` wall time with the serving p95 latency from the
    frontier to compute the ETL share and the infinite accelerator speedup ceiling
    (``1 / etl_share``). Preserves honesty: when no feasible serving point is available,
    ``serving_p95_ms``, ``etl_share_pct``, and ``infinite_accelerator_speedup_cap`` stay
    ``None`` instead of inventing a serving latency.

    Attributes:
        etl_total_ms: Sum of ETL wall times in milliseconds across included ``data_etl`` entries.
        extract_ms: Sum of extract durations in ms when every entry reports it, else ``None``.
        normalize_ms: Sum of normalize durations in ms when every entry reports it, else ``None``.
        load_ms: Sum of load durations in ms when every entry reports it, else ``None``.
        serving_p95_ms: Reference serving p95 latency in ms from the frontier, or ``None``.
        serving_record_id: Evidence record ID supplying ``serving_p95_ms``, or ``None``.
        total_pipeline_ms: ``etl_total_ms + serving_p95_ms`` when both are present, else ``None``.
        etl_share_pct: Percentage of ``total_pipeline_ms`` spent in ETL, or ``None``.
        serving_share_pct: Percentage of ``total_pipeline_ms`` spent in serving, or ``None``.
        infinite_accelerator_speedup_cap: Amdahl ceiling ``1 / (1 - serving_share)`` when
            accelerating the serving stage to infinity, or ``None``.
        amdahl_ceiling: Full :func:`amdahl_ceiling` payload for ``{"data_etl", "serving"}``.
        provenance: Weakest :class:`EvidenceStatus` across ETL and serving inputs.
        records: Individual ``data_etl`` entries contributing to ``etl_total_ms``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    etl_total_ms: float = Field(gt=0.0)
    extract_ms: float | None = Field(default=None, ge=0.0)
    normalize_ms: float | None = Field(default=None, ge=0.0)
    load_ms: float | None = Field(default=None, ge=0.0)
    serving_p95_ms: float | None = Field(default=None, gt=0.0)
    serving_record_id: str | None = None
    total_pipeline_ms: float | None = Field(default=None, gt=0.0)
    etl_share_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    serving_share_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    infinite_accelerator_speedup_cap: float | None = Field(default=None, ge=1.0)
    amdahl_ceiling: dict[str, Any] | None = None
    provenance: str = Field(min_length=1)
    records: tuple[DataEtlRecordSummary, ...]


def _extract_etl_record_summary(record: EvidenceRecord) -> DataEtlRecordSummary | None:
    """Project one ``scope='data_etl'`` :class:`EvidenceRecord` into timing fields."""
    etl_cfg = record.config.get("data_etl") if isinstance(record.config, Mapping) else None
    cfg = etl_cfg if isinstance(etl_cfg, Mapping) else {}
    raw_total = cfg.get("total_ms")
    if raw_total is None:
        raw_total = record.metrics.cold_start_ms
    if raw_total is None or float(raw_total) <= 0.0:
        return None
    return DataEtlRecordSummary(
        record_id=record.id,
        engine=str(cfg.get("engine") or "data_etl"),
        table_name=str(cfg["table_name"]) if cfg.get("table_name") else None,
        extract_ms=float(cfg["extract_ms"]) if cfg.get("extract_ms") is not None else None,
        normalize_ms=float(cfg["normalize_ms"]) if cfg.get("normalize_ms") is not None else None,
        load_ms=float(cfg["load_ms"]) if cfg.get("load_ms") is not None else None,
        total_ms=round(float(raw_total), 6),
        rows_per_s=float(cfg["rows_per_s"]) if cfg.get("rows_per_s") is not None else None,
        mb_per_s=float(cfg["mb_per_s"]) if cfg.get("mb_per_s") is not None else None,
        cpu_cost_usd=float(cfg["cpu_cost_usd"]) if cfg.get("cpu_cost_usd") is not None else None,
        provenance=record.provenance.value,
    )


def _select_serving_reference(
    dossier: Any | None,
    records: Sequence[EvidenceRecord] = (),
) -> tuple[float | None, str | None, EvidenceStatus | None]:
    """Select the reference serving latency from a dossier or measured serving records.

    Preference order (never invents a latency):
        1. ``dossier.recommendation`` (feasible frontier winner).
        2. Lowest-latency point on ``dossier.measured_frontier``, then ``modelled_frontier``.
        3. Lowest-latency ``scope="serving_e2e"`` record carrying ``metrics.ttft_p95_ms`` or
           ``metrics.graph_exec_ms`` (preferring ``measured`` over lower-trust records).
    """
    if dossier is not None:
        rec = getattr(dossier, "recommendation", None)
        if rec is not None and getattr(rec, "latency_p95_ms", None):
            return float(rec.latency_p95_ms), rec.record_id, EvidenceStatus(rec.provenance)
        for attr in ("measured_frontier", "modelled_frontier"):
            frontier = getattr(dossier, attr, None) or ()
            if frontier:
                fastest = min(frontier, key=lambda pt: pt.latency_p95_ms)
                if fastest.latency_p95_ms > 0.0:
                    return (
                        float(fastest.latency_p95_ms),
                        fastest.record_id,
                        EvidenceStatus(fastest.provenance),
                    )

    candidates: list[tuple[int, float, str, EvidenceStatus]] = []
    for record in records:
        if record.scope != "serving_e2e":
            continue
        latency = record.metrics.ttft_p95_ms
        if latency is None or latency <= 0.0:
            latency = record.metrics.graph_exec_ms
        if latency is None or latency <= 0.0:
            continue
        # Prefer measured (rank 0) over lower-trust statuses.
        trust_rank = 0 if record.provenance is EvidenceStatus.MEASURED else 1
        candidates.append((trust_rank, float(latency), record.id, record.provenance))
    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1]))
        _, lat, rec_id, prov = candidates[0]
        return lat, rec_id, prov
    return None, None, None


def build_data_etl_amdahl_section(
    records: Sequence[EvidenceRecord],
    *,
    dossier: Any | None = None,
    data_timings: DataStageTimings | None = None,
    serving_ms: float | None = None,
    optimized_speedup: float = 2.0,
) -> dict[str, Any] | None:
    """Compute the ETL share of end-to-end pipeline time and its Amdahl ceiling.

    Args:
        records: All evidence records considered by ``plan`` (may contain ``scope="data_etl"``).
        dossier: Computed plan dossier supplying the serving reference latency when
            ``serving_ms`` is not passed explicitly.
        data_timings: Optional direct :class:`DataStageTimings` to include alongside (or
            instead of) ``scope="data_etl"`` evidence records.
        serving_ms: Optional explicit serving latency in milliseconds.
        optimized_speedup: Hypothetical accelerator speedup factor passed to
            :func:`amdahl_ceiling` for the serving component (must exceed ``1.0``).

    Returns:
        Serialized :class:`DataEtlAmdahlSummary` dict, or ``None`` when no ``data_etl``
        timings exist.
    """
    entries: list[DataEtlRecordSummary] = []
    trust_inputs: list[EvidenceStatus] = []

    if data_timings is not None and data_timings.total_ms > 0.0:
        entries.append(
            DataEtlRecordSummary(
                record_id=None,
                engine="data_stage_timings",
                extract_ms=round(data_timings.extract_ms, 6),
                normalize_ms=round(data_timings.normalize_ms, 6),
                load_ms=round(data_timings.load_ms, 6),
                total_ms=round(data_timings.total_ms, 6),
                rows_per_s=round(data_timings.rows_per_s, 6),
                mb_per_s=round(data_timings.mb_per_s, 6),
                cpu_cost_usd=data_timings.cpu_cost_usd,
                provenance=data_timings.provenance.value,
            )
        )
        trust_inputs.append(data_timings.provenance)

    for record in records:
        if record.scope != "data_etl":
            continue
        summary = _extract_etl_record_summary(record)
        if summary is not None:
            entries.append(summary)
            trust_inputs.append(record.provenance)

    if not entries:
        return None

    etl_total_ms = round(sum(e.total_ms for e in entries), 6)
    extract_ms = (
        round(sum(e.extract_ms for e in entries if e.extract_ms is not None), 6)
        if all(e.extract_ms is not None for e in entries)
        else None
    )
    normalize_ms = (
        round(sum(e.normalize_ms for e in entries if e.normalize_ms is not None), 6)
        if all(e.normalize_ms is not None for e in entries)
        else None
    )
    load_ms = (
        round(sum(e.load_ms for e in entries if e.load_ms is not None), 6)
        if all(e.load_ms is not None for e in entries)
        else None
    )

    if serving_ms is not None and serving_ms > 0.0:
        resolved_serving_ms: float | None = round(float(serving_ms), 6)
        serving_record_id: str | None = None
        serving_prov: EvidenceStatus | None = None
    else:
        resolved_serving_ms, serving_record_id, serving_prov = _select_serving_reference(
            dossier, records
        )
        if resolved_serving_ms is not None:
            resolved_serving_ms = round(resolved_serving_ms, 6)
        if serving_prov is not None:
            trust_inputs.append(serving_prov)

    total_pipeline_ms: float | None = None
    etl_share_pct: float | None = None
    serving_share_pct: float | None = None
    infinite_cap: float | None = None
    ceiling_payload: dict[str, Any] | None = None

    if resolved_serving_ms is not None and resolved_serving_ms > 0.0:
        total_pipeline_ms = round(etl_total_ms + resolved_serving_ms, 6)
        etl_share_pct = round(100.0 * etl_total_ms / total_pipeline_ms, 2)
        serving_share_pct = round(100.0 * resolved_serving_ms / total_pipeline_ms, 2)
        ceiling_payload = amdahl_ceiling(
            {"data_etl": etl_total_ms, "serving": resolved_serving_ms},
            "serving",
            optimized_speedup,
        )
        infinite_cap = float(ceiling_payload["infinite_speedup_cap"])

    overall_prov = min_trust(*trust_inputs)
    result = DataEtlAmdahlSummary(
        etl_total_ms=etl_total_ms,
        extract_ms=extract_ms,
        normalize_ms=normalize_ms,
        load_ms=load_ms,
        serving_p95_ms=resolved_serving_ms,
        serving_record_id=serving_record_id,
        total_pipeline_ms=total_pipeline_ms,
        etl_share_pct=etl_share_pct,
        serving_share_pct=serving_share_pct,
        infinite_accelerator_speedup_cap=infinite_cap,
        amdahl_ceiling=ceiling_payload,
        provenance=overall_prov.value,
        records=tuple(entries),
    )
    return result.model_dump(mode="json")


def build_document(
    *,
    workload_name: str,
    records: Sequence[EvidenceRecord],
    dossier: Any,
    amdahl: dict[str, Any] | None,
    environment_name: str | None,
    pipeline_ir: Sequence[PipelineStageIR | Mapping[str, Any]] | None = None,
    workload: WorkloadSpec | None = None,
    lowering_target: ConversionTarget | None = None,
    registry: ConversionRegistry | None = None,
    data_timings: DataStageTimings | None = None,
    etl_serving_speedup: float = 2.0,
) -> dict[str, Any]:
    """Assemble the dossier document that ``--out``, ``--plot`` and ``--render`` all consume.

    When ``pipeline_ir`` (or ``workload``) is supplied, validates the IR and attaches
    ``pipeline_ir`` and ``pipeline_latency_breakdown``. Any defective IR refuses emission with its
    named :class:`~paretoplanner.pipeline.errors.PipelineIRError` or ``ValidationError``.
    When ``records`` contain ``scope="data_etl"`` entries (or ``data_timings`` is supplied),
    attaches ``data_etl_amdahl`` with the ETL share of total pipeline time and its Amdahl ceiling.
    """
    document: dict[str, Any] = {
        "workload": workload_name,
        "records_considered": len(records),
        "provenance_counts": dossier.provenance_counts,
        "measured_frontier": [_point(point) for point in dossier.measured_frontier],
        "modelled_frontier": [_point(point) for point in dossier.modelled_frontier],
        "unscored_record_ids": dossier.unscored,
        "dominated_count": len(dossier.dominated),
        "records_excluded": dossier.excluded,
        "recommendation": _point(dossier.recommendation) if dossier.recommendation else None,
        "recommendation_reason": dossier.recommendation_reason,
        "warnings": dossier.warnings,
        "config_diff": dossier.config_diff,
    }
    if amdahl:
        document["amdahl_ceiling"] = amdahl
    if environment_name:
        document["environment"] = environment_name

    data_etl_amdahl = build_data_etl_amdahl_section(
        records,
        dossier=dossier,
        data_timings=data_timings,
        optimized_speedup=etl_serving_speedup,
    )
    if data_etl_amdahl is not None:
        document["data_etl_amdahl"] = data_etl_amdahl

    resolved_stages: Sequence[PipelineStageIR | Mapping[str, Any]] | None = pipeline_ir
    if resolved_stages is None and workload is not None:
        resolved_stages = compile_workload(workload)
    if resolved_stages is not None:
        ir_section, breakdown = build_pipeline_ir_section(
            resolved_stages,
            lowering_target=lowering_target,
            registry=registry,
        )
        document["pipeline_ir"] = ir_section
        document["pipeline_latency_breakdown"] = breakdown

    return document


def run_plan(
    *,
    workload_path: str,
    evidence_path: str,
    environment_path: str | None = None,
    layer: str | None = None,
    constraints: PlannerConstraints | None = None,
    amdahl: dict[str, Any] | None = None,
    allow_modelled: bool = False,
    out_path: str | None = None,
    plot_path: str | None = None,
    render_path: str | None = None,
    render_targets: Sequence[str] = (),
    render_dir: str | None = None,
    registry: AdapterRegistry | None = None,
    workload_loader: Callable[[str], WorkloadSpec] = WorkloadSpec.from_yaml,
    store_factory: Callable[[str], EvidenceStore] = EvidenceStore,
    env_loader: Callable[[str], Environment] = load_environment,
    simulator: Callable[..., list[EvidenceRecord]] = simulate,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> ExitCode:
    """Compute the frontier, write whatever was asked for, and return an exit code.

    Args:
        workload_path: Workload YAML (validated even when the records come from a store).
        evidence_path: Evidence store.
        environment_path: Optional environment to simulate in-process and merge.
        layer: Only records at this evidence layer.
        constraints: Planner constraints (SLO bounds, budget).
        amdahl: Pre-computed Amdahl table, when the caller has one.
        allow_modelled: Permit a recommendation built on modelled points.
        out_path: Dossier JSON destination (stdout when omitted).
        plot_path: SVG destination.
        render_path: Markdown destination.
        workload_loader: Injected loader.
        store_factory: Injected store factory.
        env_loader: Injected environment loader.
        simulator: Injected simulator.
        stdout: Report stream, resolved at call time.
        stderr: Diagnostics stream, resolved at call time.

    Returns:
        ``OK``; ``USAGE`` for an unreadable workload/environment or an empty pool; ``GATE`` when a
        modelled-only recommendation was refused.

    Raises:
        CliError: Only for conditions the caller should surface differently (an unwritable path).
    """
    stream = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    try:
        loaded_workload = workload_loader(workload_path)
    except Exception as exc:  # noqa: BLE001 - re-raised with a named reason
        raise CliError("invalid_workload", f"{workload_path}: {exc}") from exc

    store = store_factory(evidence_path)
    stored = store.filter(layer=layer) if layer else store.load_all()

    simulated: list[EvidenceRecord] = []
    environment_name: str | None = None
    if environment_path:
        try:
            environment = env_loader(environment_path)
        except Exception as exc:  # noqa: BLE001
            raise CliError("invalid_environment", f"{environment_path}: {exc}") from exc
        environment_name = getattr(environment, "name", environment_path)
        workload_for_sim = (
            loaded_workload
            if isinstance(loaded_workload, WorkloadSpec)
            else workload_loader(workload_path)
        )
        simulated = list(simulator(workload_for_sim, environment))

    records = merge_records(stored, simulated)
    if not records:
        print(
            f"no records in {evidence_path}"
            + (f" and none produced by {environment_path}" if environment_path else "")
            + "; import some (see import-ohlala) or pass --environment",
            file=err,
        )
        return ExitCode.USAGE

    resolved_workload_name = (
        loaded_workload.name if isinstance(loaded_workload, WorkloadSpec) else workload_path
    )
    dossier = build_plan_dossier(
        list(records),
        workload_name=resolved_workload_name,
        constraints=constraints or PlannerConstraints(),
        allow_modelled=allow_modelled,
        amdahl=amdahl,
    )
    document = build_document(
        workload_name=resolved_workload_name,
        records=records,
        dossier=dossier,
        amdahl=amdahl,
        environment_name=environment_name,
        workload=loaded_workload if isinstance(loaded_workload, WorkloadSpec) else None,
    )

    rendered = json.dumps(document, indent=2)
    if out_path:
        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")
        print(f"dossier written: {destination}", file=stream)
    else:
        print(rendered, file=stream)

    if plot_path:
        written = plot_frontier_svg(document, plot_path)
        print(f"plot written: {written}", file=stream)
    if render_path:
        written = render_dossier_markdown(document, render_path)
        print(f"memo written: {written}", file=stream)
    if render_targets:
        active_registry = registry or default_registry()
        base_dir = Path(render_dir) if render_dir else (Path(out_path).parent if out_path else Path("."))
        for target_name in render_targets:
            try:
                renderer = active_registry.resolve("cluster", target_name)
            except KeyError as exc:
                raise CliError(
                    "unknown_render_target", str(exc), exit_code=ExitCode.USAGE
                ) from exc
            files = dict(renderer.render(document))
            target_dir = base_dir / target_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for filename, content in files.items():
                dest = target_dir / filename
                dest.write_text(content, encoding="utf-8")
                print(f"manifest written: {dest}", file=stream)

    modelled = len(document["modelled_frontier"])
    if dossier.recommendation is None and dossier.recommendation_reason:
        print(
            f"no recommendation: {dossier.recommendation_reason} ({modelled} modelled point(s) on the frontier)",
            file=err,
        )
        # A refused recommendation is the gate doing its job, so the exit code says so rather than "ok".
        if "allow_modelled" in (dossier.recommendation_reason or ""):
            return ExitCode.GATE
    return ExitCode.OK


def render_plan(argv: Any) -> ExitCode:
    """argparse adapter: unpack the namespace, build the constraints, call :func:`run_plan`."""
    amdahl: dict[str, Any] = {}
    if argv.amdahl_json:
        components = json.loads(Path(argv.amdahl_json).read_text(encoding="utf-8"))
        times = next(iter(components.values())) if isinstance(next(iter(components.values())), dict) else components
        amdahl = amdahl_ceiling(
            times,
            argv.amdahl_component or next(iter(times)),
            argv.amdahl_speedup or 2.0,
            measured_e2e_speedup=argv.amdahl_measured_e2e,
        )
    return run_plan(
        workload_path=argv.workload,
        evidence_path=argv.evidence,
        environment_path=argv.environment,
        layer=argv.layer,
        constraints=PlannerConstraints(
            ttft_p95_ms_max=argv.ttft_max,
            quality_min=argv.quality_min,
            budget_usd_per_1m_max=argv.budget,
        ),
        amdahl=amdahl or None,
        allow_modelled=argv.allow_modelled,
        out_path=argv.out,
        plot_path=argv.plot,
        render_path=argv.render,
        render_targets=tuple(getattr(argv, "render_targets", ()) or ()),
        render_dir=getattr(argv, "render_dir", None),
    )


__all__ = [
    "DataEtlAmdahlSummary",
    "DataEtlRecordSummary",
    "HostVsAcceleratorBreakdown",
    "PipelineEdgeDoc",
    "PipelineIRDossier",
    "StageTimingEntry",
    "build_data_etl_amdahl_section",
    "build_document",
    "build_pipeline_ir_section",
    "merge_records",
    "render_plan",
    "run_plan",
    "summarize_host_vs_accelerator",
]
