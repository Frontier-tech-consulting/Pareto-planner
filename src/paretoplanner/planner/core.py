"""ParetoPlanner core: 3D non-dominated frontier, Amdahl ceiling, deployable diffs.

The planner consumes EvidenceRecords and emits a PlanDossier: the frontier
(quality, cost, latency), the honest ceiling analysis for a workload trace,
and the config diff that realizes the chosen point. It never fabricates a
point: everything it outputs traces back to records, or it says so.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from paretoplanner.evidence import Cost, EvidenceRecord, EvidenceStatus, Metrics, Quality


@dataclass(frozen=True)
class FrontierPoint:
    """One non-dominated configuration in (quality, cost, latency) space.

    Objective directions: maximize quality, minimize cost_usd_per_1m, minimize
    latency_p95 (TTFT p95 when present, else ITL p95).

    ``provenance`` and ``bound`` travel with the point so no downstream renderer
    can lose the label: a modelled point plotted as if measured is the failure
    this field exists to prevent. ``provenance`` defaults to ``unverified`` (fail
    closed), so a point constructed without an explicit provenance can never be
    mistaken for a measurement.
    """

    record_id: str
    config: dict[str, Any]
    quality: float
    cost_usd_per_1m: float
    latency_p95_ms: float
    label: str = ""
    provenance: str = EvidenceStatus.UNVERIFIED.value
    #: ``compute`` | ``memory`` from the simulator, absent on measured rows.
    bound: str | None = None


@dataclass
class PlanDossier:
    """The planner's output, partitioned by provenance.

    ``measured_frontier`` and ``modelled_frontier`` are separate non-dominated
    sets, never mixed: comparing a projection against a measurement as if they
    were the same kind of number is the error this partition exists to prevent.
    ``unscored`` holds records that have a cost and a latency but no cited
    quality — excluded from any frontier rather than given an invented score.
    """

    workload_name: str
    measured_frontier: list[FrontierPoint] = field(default_factory=list)
    modelled_frontier: list[FrontierPoint] = field(default_factory=list)
    #: Record ids with a cost and latency but no cited quality score.
    unscored: list[str] = field(default_factory=list)
    #: provenance value -> count, over every record considered.
    provenance_counts: dict[str, int] = field(default_factory=dict)
    dominated: list[FrontierPoint] = field(default_factory=list)
    excluded: dict[str, str] = field(default_factory=dict)
    amdahl_ceiling: dict[str, Any] = field(default_factory=dict)
    recommendation: FrontierPoint | None = None
    #: Why ``recommendation`` is None, when it is.
    recommendation_reason: str = ""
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
        a.quality >= b.quality
        and a.cost_usd_per_1m <= b.cost_usd_per_1m
        and a.latency_p95_ms <= b.latency_p95_ms
    )
    strictly_better = (
        a.quality > b.quality
        or a.cost_usd_per_1m < b.cost_usd_per_1m
        or a.latency_p95_ms < b.latency_p95_ms
    )
    return better_or_equal and strictly_better


def compute_frontier(
    records: list[EvidenceRecord],
    *,
    provenance: EvidenceStatus | str | None = None,
) -> tuple[list[FrontierPoint], list[FrontierPoint]]:
    """3D non-dominated set over ``records``.

    ``provenance`` optionally restricts the input to one status before dominance
    is computed, so a measured frontier and a modelled frontier can be produced
    from the same store without ever being pooled. Records missing any axis are
    excluded (with reason available via :func:`excluded_records`).
    """
    if provenance is not None:
        wanted = provenance.value if isinstance(provenance, EvidenceStatus) else str(provenance)
        records = [r for r in records if r.provenance.value == wanted]
    # Only end-to-end serving records belong on a serving Pareto frontier; L0 kernel
    # and L1 data_etl records feed Amdahl ceilings instead.
    records = [r for r in records if r.scope == "serving_e2e"]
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
                provenance=record.provenance.value,
                bound=record.config.get("bound"),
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
    """Why a record did not enter the frontier: which axis or scope excluded it."""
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
        elif record.scope != "serving_e2e":
            reasons[record.id] = f"excluded scope: {record.scope}"
    return reasons


def amdahl_ceiling(
    component_times_ms: dict[str, float],
    optimized_component: str,
    optimized_speedup: float,
    *,
    measured_e2e_speedup: float | None = None,
    stated_cap: float | None = None,
    tolerance: float = 0.02,
) -> dict[str, Any]:
    """The honest ceiling: if `optimized_component` got infinitely faster, what is left?

    Mirrors the ohlala discipline: state the share, state the cap, never sell a
    kernel win that the model level cannot express.

    Three consistency rules are enforced here because a source document that
    violates them is reporting an impossible measurement, and the caller is about
    to quote it:

    1. ``infinite_speedup_cap`` must equal ``1 / (1 - share)``. It does by
       construction, so this is an assertion the arithmetic has not been
       hand-edited; a tolerance absorbs rounding in the inputs.
    2. When ``stated_cap`` is supplied it must agree with ``1/(1-share)`` within
       ``tolerance``. This is the rule that rejects the real ohlala document: an
       11.2 % scan share implies a 1.126x cap, and the doc states 1.06x.
    3. When ``measured_e2e_speedup`` is supplied it may not exceed the cap
       (beyond ``tolerance``) — the same doc's 1.28x end-to-end.
    """
    total = sum(component_times_ms.values())
    if total <= 0:
        raise ValueError("component_times_ms must sum to a positive total")
    if any(value < 0 for value in component_times_ms.values()):
        raise ValueError("component_times_ms must not contain negative times")
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    if optimized_component not in component_times_ms:
        raise KeyError(
            f"unknown component {optimized_component!r}; have {sorted(component_times_ms)}"
        )
    if optimized_speedup <= 1.0:
        raise ValueError("optimized_speedup must exceed 1.0")
    if measured_e2e_speedup is not None and measured_e2e_speedup <= 1.0:
        raise ValueError("measured_e2e_speedup must exceed 1.0 when supplied")
    if stated_cap is not None and stated_cap < 1.0:
        raise ValueError("stated_cap must be at least 1.0: a cap is a speedup")

    share = component_times_ms[optimized_component] / total
    remaining = total - component_times_ms[optimized_component]
    new_time = remaining + component_times_ms[optimized_component] / optimized_speedup
    speedup = total / new_time if new_time > 0 else float("inf")
    infinite_speedup_cap = total / remaining if remaining > 0 else float("inf")

    # Rule 1: the cap is 1/(1-share). A mismatch means the inputs were edited.
    derived_cap = 1.0 / (1.0 - share) if share < 1.0 else float("inf")
    if share < 1.0 and abs(infinite_speedup_cap - derived_cap) > tolerance * derived_cap:
        raise ValueError(
            "incoherent Amdahl inputs: cap "
            f"{infinite_speedup_cap:.4f} != 1/(1-share) = {derived_cap:.4f} "
            f"(share={share:.4f}, total={total:.3f} ms)"
        )

    # Rule 2: a stated cap must be the cap the share implies. This is the check
    # that rejects the ohlala document's 11.2% share against its 1.06x claim.
    if (
        stated_cap is not None
        and share < 1.0
        and abs(stated_cap - derived_cap) > tolerance * derived_cap
    ):
        raise ValueError(
            f"incoherent Amdahl inputs: stated cap {stated_cap:.4f}x != "
            f"1/(1-share) = {derived_cap:.4f}x (share={share:.4f}, "
            f"total={total:.3f} ms). One of the two numbers is wrong; do not ship both."
        )

    # Rule 3: a measured end-to-end speedup may not exceed the ceiling.
    if measured_e2e_speedup is not None and measured_e2e_speedup > infinite_speedup_cap * (
        1.0 + tolerance
    ):
        raise ValueError(
            f"incoherent Amdahl inputs: measured e2e speedup {measured_e2e_speedup:.3f}x "
            f"exceeds the infinite-speedup cap {infinite_speedup_cap:.3f}x "
            f"(component {optimized_component!r} is {share * 100:.1f}% of the "
            f"{total:.1f} ms forward). At least one of the two numbers is wrong; "
            "do not ship both."
        )

    result = {
        "component": optimized_component,
        "share_of_total": round(share, 4),
        "speedup_applied": optimized_speedup,
        "component_ms_after": round(component_times_ms[optimized_component] / optimized_speedup, 3),
        "total_ms_before": round(total, 3),
        "total_ms_after": round(new_time, 3),
        "e2e_speedup": round(speedup, 4),
        "infinite_speedup_cap": round(infinite_speedup_cap, 4),
    }
    if measured_e2e_speedup is not None:
        result["measured_e2e_speedup"] = round(measured_e2e_speedup, 4)
        result["within_ceiling"] = measured_e2e_speedup <= infinite_speedup_cap * (1.0 + tolerance)
    if stated_cap is not None:
        result["stated_cap"] = round(stated_cap, 4)
    return result


@dataclass
class PlannerConstraints:
    """Filters applied after dominance: a frontier point that violates an SLO is
    dominated in practice even if mathematically non-dominated."""

    ttft_p95_ms_max: float | None = None
    quality_min: float | None = None
    budget_usd_per_1m_max: float | None = None

    def satisfiable(self, point: FrontierPoint) -> bool:
        within_latency = (
            self.ttft_p95_ms_max is None or point.latency_p95_ms <= self.ttft_p95_ms_max
        )
        within_quality = self.quality_min is None or point.quality >= self.quality_min
        within_budget = (
            self.budget_usd_per_1m_max is None
            or point.cost_usd_per_1m <= self.budget_usd_per_1m_max
        )
        return within_latency and within_quality and within_budget


def recommend(
    frontier: list[FrontierPoint],
    constraints: PlannerConstraints | None = None,
    *,
    allow_modelled: bool = False,
) -> FrontierPoint | None:
    """Pick the frontier point: cheapest latency-feasible point at acceptable quality.

    Preference order: satisfy constraints -> max quality per dollar within the
    feasible set -> lowest latency -> measured strictly over modelled.

    ``allow_modelled=False`` (the default) restricts the pool to ``measured``
    points and returns ``None`` when none exist — the opt-in lives in the library
    so a Python consumer cannot bypass it the way a CLI flag can be forgotten.
    When modelled points are admitted, a measured point outranks a modelled one
    outright, not only on an exact tie: provenance honesty beats a better score.
    """
    constraints = constraints or PlannerConstraints()
    if not allow_modelled:
        frontier = [p for p in frontier if p.provenance == EvidenceStatus.MEASURED.value]
        if not frontier:
            return None
    feasible = [p for p in frontier if constraints.satisfiable(p)]
    pool = feasible or frontier
    if not pool:
        return None
    # Prefer the measured point on a near-tie before the quality-per-dollar order.
    ranked = sorted(
        pool,
        key=lambda p: (
            p.provenance != EvidenceStatus.MEASURED.value,
            -(p.quality / max(p.cost_usd_per_1m, 1e-9)),
            p.latency_p95_ms,
        ),
    )
    return ranked[0]


def build_plan_dossier(
    records: list[EvidenceRecord],
    workload_name: str,
    constraints: PlannerConstraints | None = None,
    *,
    allow_modelled: bool = False,
    amdahl: dict[str, Any] | None = None,
) -> PlanDossier:
    """Partition ``records`` by provenance and emit the labelled dossier.

    Measured and modelled frontiers are computed separately and never pooled.
    ``recommend`` runs against the measured frontier first; the modelled frontier
    is only consulted when ``allow_modelled=True``, and the reason is recorded on
    the dossier when the recommendation is ``None``.
    """
    constraints = constraints or PlannerConstraints()
    dossier = PlanDossier(workload_name=workload_name)
    # Every status is emitted, zero included, so a consumer can read a count
    # without having to distinguish "absent" from "zero".
    counts = Counter(r.provenance.value for r in records)
    dossier.provenance_counts = {
        status.value: counts.get(status.value, 0) for status in EvidenceStatus
    }
    dossier.excluded = excluded_records(records)

    eligible = [r for r in records if r.id not in dossier.excluded]
    # A record with a cost and a latency but no cited quality is not scored: it
    # lands in ``unscored`` rather than being handed an invented number.
    dossier.unscored = sorted(
        r.id
        for r in records
        if _quality_of(r) is None and _cost_of(r) is not None and _latency_of(r) is not None
    )

    measured = [r for r in eligible if r.provenance is EvidenceStatus.MEASURED]
    # Only ``modelled`` and ``vendor_claim`` are admissible as "not measured". A
    # record with no provenance (unverified) or no silicon (arch_ready) is not a
    # weaker measurement, it is not a measurement at all, and allow_modelled must
    # not be able to recommend it.
    modelled = [
        r
        for r in eligible
        if r.provenance in (EvidenceStatus.MODELLED, EvidenceStatus.VENDOR_CLAIM)
    ]
    inadmissible = [
        r
        for r in eligible
        if r.provenance in (EvidenceStatus.UNVERIFIED, EvidenceStatus.ARCH_READY)
    ]
    if inadmissible:
        dossier.warnings.append(
            f"{len(inadmissible)} record(s) with provenance unverified/arch_ready "
            "are not admissible to either frontier"
        )

    dossier.measured_frontier, measured_dominated = compute_frontier(measured)
    dossier.modelled_frontier, modelled_dominated = compute_frontier(modelled)
    dossier.dominated = measured_dominated + modelled_dominated

    if amdahl is not None:
        dossier.amdahl_ceiling = amdahl

    chosen = recommend(dossier.measured_frontier, constraints)
    if chosen is None:
        if not dossier.measured_frontier and dossier.modelled_frontier:
            if allow_modelled:
                chosen = recommend(dossier.modelled_frontier, constraints, allow_modelled=True)
                dossier.warnings.append(
                    "no measured evidence; recommendation is from the modelled frontier"
                )
            else:
                dossier.recommendation_reason = (
                    "no measured evidence for this workload; pass allow_modelled=True "
                    "to recommend from the modelled frontier"
                )
                dossier.warnings.append(dossier.recommendation_reason)
        elif not dossier.measured_frontier:
            # recommend() falls back to the whole (non-empty) measured frontier
            # when no point satisfies the constraints, so a None here means the
            # measured frontier itself is empty and there is nothing modelled.
            dossier.recommendation_reason = "no admissible frontier points for this workload"
    elif chosen.provenance != EvidenceStatus.MEASURED.value:  # pragma: no cover - defensive
        dossier.warnings.append("recommendation is not a measured point")

    dossier.recommendation = chosen
    if chosen is not None:
        by_id = {r.id: r for r in records}
        # Baseline for the diff: the next point on the frontier the pick came
        # from. Using frontier[0] made the diff vacuous whenever the cheapest
        # point was also the pick — "from X to X" is not a diff — and searching
        # only measured_frontier left every modelled pick diffing against None.
        same_frontier = (
            dossier.measured_frontier
            if chosen.provenance == EvidenceStatus.MEASURED.value
            else dossier.modelled_frontier
        )
        baseline = next(
            (p for p in same_frontier if p.record_id != chosen.record_id),
            None,
        )
        dossier.config_diff = config_diff(by_id, chosen, baseline)
    return dossier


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
    from paretoplanner.evidence import (
        DeviceInfo,
        EvidenceStatus,
        SoftwareInfo,
        Verdict,
        WorkloadFingerprint,
    )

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
    "build_plan_dossier",
    "compute_frontier",
    "config_diff",
    "excluded_records",
    "recommend",
    "synthesize_record",
]
