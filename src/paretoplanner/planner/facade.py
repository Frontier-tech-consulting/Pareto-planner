"""End-to-end Pareto frontier evaluation facade (Spec 32 / S3.3, ticket #9).

Single synchronous entry point that wires workload YAML, optional environment YAML,
evidence records (measured GPU/NPU/ETL runs), host-CPU ``DataPipelinePort`` execution,
compiled MLIR ``pipeline`` IR verification, Pareto frontier ranking, Amdahl ETL ceiling
calculation, SVG/Markdown dossier rendering, and declarative cluster manifest export
(``k8s``, ``terraform``) through injectable ports.

Every capability exposed here is also available from the ``paretoplanner plan`` CLI, and
this module contains zero vendor or ISA conditionals: all hardware and runtime specifics
come from YAML declarations and injected adapters.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from paretoplanner.environments import Environment, load_environment
from paretoplanner.evidence import EvidenceRecord, EvidenceStatus, EvidenceStore
from paretoplanner.pipeline.data_adapters import (
    DataPipelineContext,
    DataPipelinePort,
    data_result_to_evidence_record,
    run_data_pipeline,
)
from paretoplanner.pipeline.ir import PipelineStageIR
from paretoplanner.planner.cmd_plan import (
    DataEtlAmdahlSummary,
    HostVsAcceleratorBreakdown,
    PipelineIRDossier,
)
from paretoplanner.planner.core import PlannerConstraints, build_plan_dossier
from paretoplanner.workload import WorkloadSpec

if TYPE_CHECKING:
    from paretoplanner.ports import AdapterRegistry, ExecutionPlane

__all__ = [
    "FrontierPointSummary",
    "PipelineRequest",
    "PipelineResult",
    "evaluate_pipeline",
]

EvidenceLayer = Literal["L0", "L1", "L2", "L3", "L4", "X1"]


class FrontierPointSummary(BaseModel):
    """Typed Pareto frontier point returned inside :class:`PipelineResult`.

    Attributes:
        record_id: Evidence record identifier backing this operating point.
        provenance: Trust tier (:class:`EvidenceStatus`) — ``measured`` vs ``modelled``.
        bound: Dominating roofline bound (e.g., ``"memory"``, ``"compute"``), or ``None``.
        quality: Evaluated quality score on the workload's quality axis.
        cost_usd_per_1m: Cost in USD per 1M generated tokens.
        latency_p95_ms: Serving p95 latency in milliseconds.
        config: Hardware/runtime configuration metadata carried on the record.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    record_id: str = Field(min_length=1)
    provenance: EvidenceStatus
    bound: str | None = None
    quality: float = Field(ge=0.0)
    cost_usd_per_1m: float = Field(ge=0.0)
    latency_p95_ms: float = Field(gt=0.0)
    config: dict[str, Any] = Field(default_factory=dict)


class PipelineRequest(BaseModel):
    """Strict, typed input contract for :func:`evaluate_pipeline`.

    Attributes:
        workload: Path to a workload YAML or an already-validated :class:`WorkloadSpec`.
        environment: Optional path to an environment YAML or an :class:`Environment` model.
        evidence_store: Optional path to a JSONL evidence store containing measured records.
        layer: Optional evidence layer filter (``"L0"``..``"L4"``, ``"X1"``).
        constraints: Optional :class:`PlannerConstraints` (TTFT ceiling, quality floor, budget).
        allow_modelled: When ``False`` (default), refuses any recommendation backed by modelled
            or simulated points and returns ``recommendation=None`` with an explicit reason.
        plot_dir: Optional directory where ``frontier.svg``, ``dossier.md``, and rendered
            cluster manifests are written.
        render_targets: Unique non-empty cluster manifest targets resolved from
            ``AdapterRegistry`` (e.g., ``("k8s", "terraform")``).
        amdahl: Optional pre-computed Amdahl ceiling dict (from ``amdahl_ceiling()``).
        data_source: Optional source payload passed to an injected ``data_adapter``.
        data_context: Optional :class:`DataPipelineContext` for the injected ``data_adapter``.
        pipeline_ir: Optional explicit sequence of :class:`PipelineStageIR` ops to verify and
            embed instead of compiling the canonical chain from ``workload``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    workload: str | Path | WorkloadSpec
    environment: str | Path | Environment | None = None
    evidence_store: str | Path | None = None
    layer: EvidenceLayer | None = None
    constraints: PlannerConstraints | None = None
    allow_modelled: bool = False
    plot_dir: str | Path | None = None
    render_targets: tuple[str, ...] = ()
    amdahl: dict[str, Any] | None = None
    data_source: Any | None = None
    data_context: DataPipelineContext | None = None
    pipeline_ir: tuple[PipelineStageIR, ...] | None = None

    @field_validator("workload")
    @classmethod
    def _validate_workload(cls, value: str | Path | WorkloadSpec) -> str | Path | WorkloadSpec:
        if isinstance(value, str) and not value.strip():
            raise ValueError("workload path must be non-empty")
        return value

    @field_validator("render_targets")
    @classmethod
    def _validate_render_targets(cls, targets: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for target in targets:
            name = target.strip()
            if not name:
                raise ValueError("render_targets entries must be non-empty strings")
            if name in seen:
                raise ValueError(f"duplicate render target {name!r}")
            seen.add(name)
            cleaned.append(name)
        return tuple(cleaned)


class PipelineResult(BaseModel):
    """Frozen, strictly typed, JSON-serializable output returned by :func:`evaluate_pipeline`.

    Attributes:
        workload: Workload name from the validated :class:`WorkloadSpec`.
        environment: Environment name when an environment was simulated, else ``None``.
        records_considered: Total evidence records evaluated across stored + simulated pools.
        provenance_counts: Record count per :class:`EvidenceStatus` tier.
        records_excluded: Map ``{record_id: reason}`` for records excluded from frontiers.
        recommendation: Winning :class:`FrontierPointSummary`, or ``None`` when refused/infeasible.
        recommendation_reason: Human-readable explanation when ``recommendation`` is ``None``
            (or describing why a modelled winner was accepted).
        measured_frontier: Non-dominated ``measured`` serving points.
        modelled_frontier: Non-dominated ``modelled`` serving points.
        data_etl_amdahl: Typed :class:`DataEtlAmdahlSummary` (ETL share & infinite speedup cap),
            or ``None`` when no ``scope="data_etl"`` records were present.
        pipeline_ir: Typed :class:`PipelineIRDossier` (MLIR ``pipeline`` dialect graph), or ``None``.
        pipeline_latency_breakdown: Typed :class:`HostVsAcceleratorBreakdown`, or ``None``.
        amdahl_ceiling: Explicit Amdahl ceiling dict when supplied, else ``None``.
        plot_paths: Map of generated visualization/memo paths (``frontier_svg``, ``memo_md``).
        rendered_targets: Map ``{target: {filename: content}}`` emitted by ``ClusterPort``
            renderers for ``render_targets``.
        dossier: Complete raw dossier dict matching ``cmd_plan.build_document()``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    workload: str = Field(min_length=1)
    environment: str | None = None
    records_considered: int = Field(default=0, ge=0)
    provenance_counts: dict[str, int] = Field(default_factory=dict)
    records_excluded: dict[str, str] = Field(default_factory=dict)
    recommendation: FrontierPointSummary | None = None
    recommendation_reason: str | None = None
    measured_frontier: tuple[FrontierPointSummary, ...] = ()
    modelled_frontier: tuple[FrontierPointSummary, ...] = ()
    data_etl_amdahl: DataEtlAmdahlSummary | None = None
    pipeline_ir: PipelineIRDossier | None = None
    pipeline_latency_breakdown: HostVsAcceleratorBreakdown | None = None
    amdahl_ceiling: dict[str, Any] | None = None
    plot_paths: dict[str, str] = Field(default_factory=dict)
    rendered_targets: dict[str, dict[str, str]] = Field(default_factory=dict)
    dossier: dict[str, Any]


def _resolve_workload(workload: str | Path | WorkloadSpec) -> WorkloadSpec:
    if isinstance(workload, WorkloadSpec):
        return workload
    return WorkloadSpec.from_yaml(Path(workload))


def _resolve_environment(environment: str | Path | Environment | None) -> Environment | None:
    if environment is None:
        return None
    if isinstance(environment, (str, Path)):
        return load_environment(Path(environment))
    return environment


def evaluate_pipeline(
    request: PipelineRequest | None = None,
    *,
    workload: str | Path | WorkloadSpec | None = None,
    environment: str | Path | Environment | None = None,
    evidence_store: str | Path | None = None,
    layer: EvidenceLayer | None = None,
    constraints: PlannerConstraints | None = None,
    allow_modelled: bool = False,
    plot_dir: str | Path | None = None,
    render_targets: Sequence[str] = (),
    amdahl: dict[str, Any] | None = None,
    data_source: Any | None = None,
    data_context: DataPipelineContext | None = None,
    pipeline_ir: Sequence[PipelineStageIR] | None = None,
    execution_plane: ExecutionPlane | None = None,
    registry: AdapterRegistry | None = None,
    store: EvidenceStore | None = None,
    data_adapter: DataPipelinePort | None = None,
) -> PipelineResult:
    """Evaluate a workload, optional environment, and evidence store into a typed Pareto result.

    Accepts either a pre-built :class:`PipelineRequest` or direct keyword arguments matching
    the five-line integration snippet in Spec 32 / ticket #9.

    Args:
        request: Optional :class:`PipelineRequest`. When omitted, ``workload`` is required.
        workload: Workload YAML path or :class:`WorkloadSpec`.
        environment: Optional environment YAML path or :class:`Environment`.
        evidence_store: Optional JSONL evidence store path (ignored when ``store`` is injected).
        layer: Optional evidence layer filter (``"L0"``..``"L4"``, ``"X1"``).
        constraints: Optional :class:`PlannerConstraints`.
        allow_modelled: Permit a recommendation backed by modelled points (default ``False``).
        plot_dir: Optional output directory for ``frontier.svg``, ``dossier.md``, and manifests.
        render_targets: Cluster manifest targets (e.g. ``("k8s", "terraform")``).
        amdahl: Optional pre-computed Amdahl ceiling table.
        data_source: Optional source payload for ``data_adapter``.
        data_context: Optional :class:`DataPipelineContext` for ``data_adapter``.
        pipeline_ir: Optional explicit :class:`PipelineStageIR` sequence.
        execution_plane: Injected :class:`ExecutionPlane` (defaults to ``LocalExecutionPlane``).
        registry: Injected :class:`AdapterRegistry` (defaults to ``default_registry()``).
        store: Injected :class:`EvidenceStore` (overrides ``evidence_store`` path).
        data_adapter: Optional injected :class:`DataPipelinePort` to execute before planning.

    Returns:
        Frozen :class:`PipelineResult` containing typed provenance partitions, Amdahl ETL share,
        verified MLIR pipeline IR, optional artifacts, and rendered cluster manifests.
    """
    if request is None:
        if workload is None:
            raise ValueError("evaluate_pipeline requires either 'request' or 'workload'")
        req = PipelineRequest(
            workload=workload,
            environment=environment,
            evidence_store=evidence_store,
            layer=layer,
            constraints=constraints,
            allow_modelled=allow_modelled,
            plot_dir=plot_dir,
            render_targets=tuple(render_targets),
            amdahl=amdahl,
            data_source=data_source,
            data_context=data_context,
            pipeline_ir=tuple(pipeline_ir) if pipeline_ir is not None else None,
        )
    else:
        req = request

    from paretoplanner.infra import LocalExecutionPlane
    from paretoplanner.planner.cmd_plan import build_document, merge_records
    from paretoplanner.planner.render import plot_frontier_svg, render_dossier_markdown
    from paretoplanner.ports import default_registry
    from paretoplanner.simulate.engine import simulate

    plane: ExecutionPlane = execution_plane or LocalExecutionPlane()
    adapter_registry: AdapterRegistry = registry or default_registry()
    resolved_workload = _resolve_workload(req.workload)
    resolved_env = _resolve_environment(req.environment)

    active_store: EvidenceStore | None = store
    if active_store is None and req.evidence_store is not None:
        store_path = Path(req.evidence_store)
        if store_path.exists() or data_adapter is not None:
            active_store = EvidenceStore(store_path)

    etl_records: list[EvidenceRecord] = []
    if data_adapter is not None:
        if req.data_source is None:
            raise ValueError("data_source must be provided when data_adapter is injected")

        def _run_etl() -> dict[str, Any]:
            res = run_data_pipeline(data_adapter, req.data_source, context=req.data_context)
            rec = data_result_to_evidence_record(res, workload_name=resolved_workload.name)
            return {"record": rec.model_dump(mode="json")}

        etl_out = plane.execute(_run_etl)
        raw_etl = etl_out.get("record")
        if raw_etl is not None:
            etl_rec = (
                raw_etl
                if isinstance(raw_etl, EvidenceRecord)
                else EvidenceRecord.model_validate(raw_etl)
            )
            etl_records.append(etl_rec)
            if active_store is not None:
                active_store.append(etl_rec)

    stored_records: list[EvidenceRecord] = []
    if active_store is not None:
        stored_records = (
            active_store.filter(layer=req.layer) if req.layer else active_store.load_all()
        )

    simulated_records: list[EvidenceRecord] = []
    if resolved_env is not None:

        def _run_sim() -> dict[str, Any]:
            return {
                "records": [
                    r.model_dump(mode="json") for r in simulate(resolved_workload, resolved_env)
                ]
            }

        sim_out = plane.execute(_run_sim)
        for item in sim_out.get("records") or ():
            simulated_records.append(
                item if isinstance(item, EvidenceRecord) else EvidenceRecord.model_validate(item)
            )

    combined_stored = merge_records(stored_records, etl_records)
    records = merge_records(combined_stored, simulated_records)

    dossier_obj = build_plan_dossier(
        records,
        req.constraints or PlannerConstraints(),
        amdahl=req.amdahl,
        allow_modelled=req.allow_modelled,
    )
    document = build_document(
        workload_name=resolved_workload.name,
        records=records,
        dossier=dossier_obj,
        amdahl=req.amdahl,
        environment_name=resolved_env.name if resolved_env is not None else None,
        pipeline_ir=req.pipeline_ir,
        workload=resolved_workload,
    )

    plot_paths: dict[str, str] = {}
    out_dir = Path(req.plot_dir) if req.plot_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        memo = render_dossier_markdown(document, out_dir / "dossier.md")
        plot_paths["memo_md"] = str(memo)
        if document["measured_frontier"] or document["modelled_frontier"]:
            svg = plot_frontier_svg(document, out_dir / "frontier.svg")
            plot_paths["frontier_svg"] = str(svg)

    rendered_targets: dict[str, dict[str, str]] = {}
    for target_name in req.render_targets:
        renderer = adapter_registry.resolve("cluster", target_name)
        files = dict(renderer.render(document))
        rendered_targets[target_name] = files
        if out_dir is not None:
            target_dir = out_dir / target_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for filename, content in files.items():
                (target_dir / filename).write_text(content, encoding="utf-8")

    rec_model = (
        FrontierPointSummary.model_validate(document["recommendation"])
        if document["recommendation"] is not None
        else None
    )
    etl_model = (
        DataEtlAmdahlSummary.model_validate(document["data_etl_amdahl"])
        if document.get("data_etl_amdahl") is not None
        else None
    )
    ir_model = (
        PipelineIRDossier.model_validate(document["pipeline_ir"])
        if document.get("pipeline_ir") is not None
        else None
    )
    breakdown_model = (
        HostVsAcceleratorBreakdown.model_validate(document["pipeline_latency_breakdown"])
        if document.get("pipeline_latency_breakdown") is not None
        else None
    )

    return PipelineResult(
        workload=resolved_workload.name,
        environment=resolved_env.name if resolved_env is not None else None,
        records_considered=document["records_considered"],
        provenance_counts=dict(document["provenance_counts"]),
        records_excluded=dict(document["records_excluded"]),
        recommendation=rec_model,
        recommendation_reason=document["recommendation_reason"],
        measured_frontier=tuple(
            FrontierPointSummary.model_validate(p) for p in document["measured_frontier"]
        ),
        modelled_frontier=tuple(
            FrontierPointSummary.model_validate(p) for p in document["modelled_frontier"]
        ),
        data_etl_amdahl=etl_model,
        pipeline_ir=ir_model,
        pipeline_latency_breakdown=breakdown_model,
        amdahl_ceiling=document.get("amdahl_ceiling"),
        plot_paths=plot_paths,
        rendered_targets=rendered_targets,
        dossier=document,
    )
