"""ParetoPlanner core: 3D non-dominated frontier, Amdahl ceiling, deployable diffs.

The planner consumes EvidenceRecords and emits a PlanDossier: the frontier
(quality, cost, latency), the honest ceiling analysis for a workload trace,
and the config diff that realizes the chosen point. It never fabricates a
point: everything it outputs traces back to records, or it says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..evidence import Cost, EvidenceRecord, Metrics, Quality


@dataclass(frozen=True)
class FrontierPoint:
    """One non-dominated configuration in (quality, cost, latency) space.

    Objective directions: maximize quality, minimize cost_usd_per_1m, minimize
    latency_p95 (TTFT p95 when present, else ITL p95).
    """

    record_id: str
    config: dict[str, Any]
    quality: float
    cost_usd_per_1m: float
    latency_p95_ms: float
    label: str = ""


@dataclass
class PlanDossier:
    workload_name: str
    frontier: list[FrontierPoint] = field(default_factory=list)
    dominated: list[FrontierPoint] = field(default_factory=list)
    amdahl_ceiling: dict[str, Any] = field(default_factory=dict)
    recommendation: FrontierPoint | None = None
    config_diff: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _latency_of(record: EvidenceRecord) -> float | None:
    if record.metrics.ttft_p95_ms is not None:
        return record.metrics.ttft_p95_ms
    return record.metrics.itl_p95_ms


def _quality_of(record: EvidenceRecord) -> float | None:
    return record.quality.score if record.quality else None


def _cost_of(record: EvidenceRecord) -> float | None:
    if record.cost is None:
        return None
    try:
        return record.cost.usd_per_1m_tokens()
    except ValueError:
        return None


def _dominates(a: FrontierPoint, b: FrontierPoint) -> bool:
    """a dominates b: no worse on any axis and strictly better on one."""
    better_or_equal = (
        a.quality >= b.quality and a.cost_usd_per_1m <= b.cost_usd_per_1m and a.latency_p95_ms <= b.latency_p95_ms
    )
    strictly_better = (
        a.quality > b.quality
        or a.cost_usd_per_1m < b.cost_usd_per_1m
        or a.latency_p95_ms < b.latency_p95_ms
    )
    return better_or_equal and strictly_better


def compute_frontier(records: list[EvidenceRecord]) -> tuple[list[FrontierPoint], list[FrontierPoint]]:
    """3D non-dominated set. Records missing any axis are excluded (with reason
    available via :func:`excluded_records`)."""
    points: list[FrontierPoint] = []
    for record in records:
        quality = _quality_of(record)
        cost = _cost_of(record)
        latency = _latency_of(record)
        if quality is None or cost is None or latency is None:
            continue
        points.append(
            FrontierPoint(
                record_id=record.id,
                config=dict(record.config),
                quality=quality,
                cost_usd_per_1m=cost,
                latency_p95_ms=latency,
                label=record.spec_ref,
            )
        )

    frontier: list[FrontierPoint] = []
    for point in points:
        is_dominated = any(_dominates(other, point) for other in points if other is not point)
        if not is_dominated:
            frontier.append(point)

    frontier.sort(key=lambda p: (p.cost_usd_per_1m, p.latency_p95_ms))
    frontier_set = {p.record_id for p in frontier}
    dominated = [p for p in points if p.record_id not in frontier_set]
    return frontier, dominated


def excluded_records(records: list[EvidenceRecord]) -> dict[str, str]:
    """Why a record did not enter the frontier: which axis is missing."""
    reasons: dict[str, str] = {}
    for record in records:
        missing = []
        if _quality_of(record) is None:
            missing.append("quality")
        if _cost_of(record) is None:
            missing.append("cost")
        if _latency_of(record) is None:
            missing.append("latency")
        if missing:
            reasons[record.id] = f"missing axis: {', '.join(missing)}"
    return reasons


def amdahl_ceiling(
    component_times_ms: dict[str, float],
    optimized_component: str,
    optimized_speedup: float,
) -> dict[str, Any]:
    """The honest ceiling: if `optimized_component` got infinitely faster, what is left?

    Mirrors the ohlala discipline: state the share, state the cap, never sell a
    kernel win that the model level cannot express.
    """
    total = sum(component_times_ms.values())
    if total <= 0:
        raise ValueError("component_times_ms must sum to a positive total")
    if optimized_component not in component_times_ms:
        raise KeyError(f"unknown component {optimized_component!r}; have {sorted(component_times_ms)}")
    if optimized_speedup <= 1.0:
        raise ValueError("optimized_speedup must exceed 1.0")

    share = component_times_ms[optimized_component] / total
    remaining = total - component_times_ms[optimized_component]
    new_time = remaining + component_times_ms[optimized_component] / optimized_speedup
    speedup = total / new_time if new_time > 0 else float("inf")
    infinite_speedup_cap = total / remaining if remaining > 0 else float("inf")

    return {
        "component": optimized_component,
        "share_of_total": round(share, 4),
        "speedup_applied": optimized_speedup,
        "component_ms_after": round(component_times_ms[optimized_component] / optimized_speedup, 3),
        "total_ms_before": round(total, 3),
        "total_ms_after": round(new_time, 3),
        "e2e_speedup": round(speedup, 4),
        "infinite_speedup_cap": round(infinite_speedup_cap, 4),
    }


@dataclass
class PlannerConstraints:
    """Filters applied after dominance: a frontier point that violates an SLO is
    dominated in practice even if mathematically non-dominated."""

    ttft_p95_ms_max: float | None = None
    quality_min: float | None = None
    budget_usd_per_1m_max: float | None = None

    def satisfiable(self, point: FrontierPoint) -> bool:
        within_latency = self.ttft_p95_ms_max is None or point.latency_p95_ms <= self.ttft_p95_ms_max
        within_quality = self.quality_min is None or point.quality >= self.quality_min
        within_budget = self.budget_usd_per_1m_max is None or point.cost_usd_per_1m <= self.budget_usd_per_1m_max
        return within_latency and within_quality and within_budget


def recommend(
    frontier: list[FrontierPoint],
    constraints: PlannerConstraints | None = None,
) -> FrontierPoint | None:
    """Pick the frontier point: cheapest latency-feasible point at acceptable quality.

    Preference order: satisfy constraints -> max quality per dollar within the
    feasible set -> lowest latency as tie-break.
    """
    constraints = constraints or PlannerConstraints()
    feasible = [p for p in frontier if constraints.satisfiable(p)]
    pool = feasible or frontier
    if not pool:
        return None
    return max(pool, key=lambda p: (p.quality / max(p.cost_usd_per_1m, 1e-9), -p.latency_p95_ms))


def config_diff(
    records_by_id: dict[str, EvidenceRecord],
    chosen: FrontierPoint,
    baseline: FrontierPoint | None = None,
) -> dict[str, Any]:
    """The deployable delta: what changes between baseline and the chosen point.

    Accepts either EvidenceRecords or FrontierPoints (both carry ``config``), so
    the CLI can diff record-vs-record or point-vs-point. Emitted values are
    exactly what was measured, never reconstructed.
    """
    base_config = dict(getattr(baseline, "config", {}) or {})
    chosen_config = dict(getattr(chosen, "config", {}) or {})
    changed = {}
    for key in sorted(set(base_config) | set(chosen_config)):
        old, new = base_config.get(key), chosen_config.get(key)
        if old != new:
            changed[key] = {"from": old, "to": new}
    return {
        "record_id": getattr(chosen, "record_id", None) or getattr(chosen, "id", None),
        "changed": changed,
        "unchanged_keys": sorted(set(base_config) & set(chosen_config) - set(changed)),
    }


def synthesize_record(
    *,
    spec_ref: str,
    layer: str,
    device_name: str,
    vendor: str,
    metrics: Metrics,
    quality: Quality,
    cost: Cost,
    config: dict[str, Any],
    verdict_pass: bool = True,
    workload_model: str = "",
    measured: bool = True,
) -> EvidenceRecord:
    """Build a record with the mandatory blocks.

    ``measured=False`` produces a ``modelled`` record — the flag is the caller
    stating what it did, not a label the planner infers afterwards.
    """
    from ..evidence import DeviceInfo, EvidenceStatus, SoftwareInfo, Verdict, WorkloadFingerprint

    provenance = EvidenceStatus.MEASURED if measured else EvidenceStatus.MODELLED
    return EvidenceRecord(
        spec_ref=spec_ref,
        layer=layer,  # type: ignore[arg-type]
        provenance=provenance,
        source="harness:synthesize" if measured else "planner:synthesize",
        device=DeviceInfo(vendor=vendor, name=device_name),
        software=SoftwareInfo(versions={"mock": "0"} if measured else {"mock": "1"}),
        workload=WorkloadFingerprint(profile="single", model=workload_model),
        config=config,
        metrics=metrics,
        quality=quality,
        cost=cost,
        verdict=Verdict(gate="pass" if verdict_pass else "fail"),
    )


__all__ = [
    "FrontierPoint",
    "PlannerConstraints",
    "PlanDossier",
    "amdahl_ceiling",
    "compute_frontier",
    "config_diff",
    "excluded_records",
    "recommend",
    "synthesize_record",
]
