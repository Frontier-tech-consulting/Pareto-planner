"""``paretoplanner plan`` — the frontier, optionally computed from an environment in-process.

`plan` answers "which configuration wins, given the evidence I have". `--environment` extends that to "…given
the evidence I have **plus** a projection of this environment", by running the same simulator `simulate` runs
and merging the result with the store. The merge is by record id, so re-running is idempotent and a simulated
record can never shadow a measured one: on a duplicate id the measured record wins.

The gate is the point of the command: a recommendation built on any non-measured point is refused unless
`--allow-modelled` says so, and the refusal names how many points were modelled. That is asserted both ways in
the tests.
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
) -> dict[str, Any]:
    """Assemble the dossier document that ``--out``, ``--plot`` and ``--render`` all consume.

    When ``pipeline_ir`` (or ``workload``) is supplied, validates the IR and attaches
    ``pipeline_ir`` and ``pipeline_latency_breakdown``. Any defective IR refuses emission with its
    named :class:`~paretoplanner.pipeline.errors.PipelineIRError` or ``ValidationError``.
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

    dossier = build_plan_dossier(
        list(records),
        workload_name=workload_path,
        constraints=constraints or PlannerConstraints(),
        allow_modelled=allow_modelled,
        amdahl=amdahl,
    )
    document = build_document(
        workload_name=workload_path,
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
    )


__all__ = [
    "HostVsAcceleratorBreakdown",
    "PipelineEdgeDoc",
    "PipelineIRDossier",
    "StageTimingEntry",
    "build_document",
    "build_pipeline_ir_section",
    "merge_records",
    "render_plan",
    "run_plan",
    "summarize_host_vs_accelerator",
]
