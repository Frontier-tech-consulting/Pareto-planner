"""Static SVG/PNG Pareto frontier plots with provenance encoding.

Turns a :class:`~paretoplanner.planner.core.PlanDossier` into deck-ready,
git-diffable SVG and PNG figures:

- 3D Pareto frontier in ``(cost, latency, quality)`` space
- 2D projection: ``Cost (USD / 1M tokens)`` vs ``Latency p95 (ms)`` with the
  Amdahl ceiling asymptote annotated
- 2D projection: ``Cost (USD / 1M tokens)`` vs ``Quality (score)``

Provenance is encoded directly in marker style so modelled projections can
never be mistaken for hardware measurements:

- **Filled circle** = ``measured`` (real hardware run)
- **Hollow circle** = ``modelled`` (simulator projection)
- **``X`` marker** = ``unscored`` (excluded from frontier due to missing quality)
- **Greyed markers** = dominated configurations (still preserving filled vs hollow)

``matplotlib`` is an optional dependency (``paretoplanner[plot]``) and is
imported lazily inside :func:`plot_frontier`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from paretoplanner.evidence import EvidenceStatus
from paretoplanner.planner.core import FrontierPoint, PlanDossier
from paretoplanner.simulate.composite import EnterpriseCompositeCurve

_MEASURED_COLOR = "#0f766e"
_MEASURED_EDGE = "#134e4a"
_MODELLED_COLOR = "#2563eb"
_DOMINATED_COLOR = "#94a3b8"
_DOMINATED_EDGE = "#64748b"
_UNSCORED_COLOR = "#dc2626"
_AMDAHL_COLOR = "#b45309"

_X_LABEL = "Cost (USD / 1M tokens)"
_Y_LABEL = "Latency p95 (ms)"
_Z_LABEL = "Quality (score)"


def _require_matplotlib() -> tuple[Any, Any, Any]:
    """Import matplotlib lazily with the headless Agg backend."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as exc:
        raise ImportError(
            "Plotting requires the optional [plot] extra: "
            "install with `pip install 'paretoplanner[plot]'`."
        ) from exc
    return matplotlib, plt, Line2D


def _provenance_footer(dossier: PlanDossier) -> str:
    """Format the provenance and frontier counts footer."""
    measured_n = dossier.provenance_counts.get(
        EvidenceStatus.MEASURED.value, len(dossier.measured_frontier)
    )
    modelled_n = dossier.provenance_counts.get(
        EvidenceStatus.MODELLED.value, len(dossier.modelled_frontier)
    )
    unscored_n = len(dossier.unscored)
    frontier_n = len(dossier.measured_frontier) + len(dossier.modelled_frontier)
    dominated_n = len(dossier.dominated)
    return (
        f"Workload: {dossier.workload_name}  |  "
        f"measured: {measured_n}  ·  modelled: {modelled_n}  ·  "
        f"unscored: {unscored_n}  ·  frontier: {frontier_n}  ·  "
        f"dominated: {dominated_n}"
    )


def _amdahl_ceiling_ms(dossier: PlanDossier) -> tuple[float, str] | None:
    """Extract the irreducible latency floor (ms) and annotation text from ``dossier``."""
    ceiling = dossier.amdahl_ceiling
    if not ceiling:
        return None
    total_ms = ceiling.get("total_ms_before")
    share = ceiling.get("share_of_total")
    if total_ms is None or share is None:
        return None
    serial_share = max(0.0, 1.0 - float(share))
    floor_ms = float(total_ms) * serial_share
    component = ceiling.get("component", "optimized")
    cap = ceiling.get("infinite_speedup_cap")
    cap_txt = f", cap: {cap:.2f}x" if isinstance(cap, (int, float)) else ""
    label = (
        f"Amdahl ceiling: {floor_ms:.1f} ms "
        f"({component} share: {float(share) * 100:.1f}%, "
        f"irreducible: {serial_share * 100:.1f}%{cap_txt})"
    )
    return floor_ms, label


def _legend_handles(line2d_cls: Any) -> list[Any]:
    """Build consistent provenance legend handles."""
    return [
        line2d_cls(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=_MEASURED_COLOR,
            markeredgecolor=_MEASURED_EDGE,
            markersize=8,
            label="Measured (frontier)",
        ),
        line2d_cls(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor=_MODELLED_COLOR,
            markeredgewidth=1.8,
            markersize=8,
            label="Modelled (frontier)",
        ),
        line2d_cls(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=_DOMINATED_COLOR,
            markeredgecolor=_DOMINATED_EDGE,
            markersize=6,
            alpha=0.6,
            label="Dominated (measured)",
        ),
        line2d_cls(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor=_DOMINATED_COLOR,
            markeredgewidth=1.3,
            markersize=6,
            label="Dominated (modelled)",
        ),
        line2d_cls(
            [0],
            [0],
            marker="x",
            color="none",
            markeredgecolor=_UNSCORED_COLOR,
            markeredgewidth=1.8,
            markersize=7,
            label="Unscored (no quality)",
        ),
    ]


def _save_deterministic(fig: Any, svg_path: Path, png_path: Path) -> None:
    """Save byte-stable SVG and deterministic PNG."""
    fig.savefig(
        svg_path,
        format="svg",
        metadata={"Date": None, "Creator": "paretoplanner"},
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=150,
        metadata={"Software": "paretoplanner"},
    )


def _split_dominated(
    dominated: list[FrontierPoint],
) -> tuple[list[FrontierPoint], list[FrontierPoint]]:
    """Split dominated points into measured vs non-measured (modelled/other)."""
    dom_measured = [p for p in dominated if p.provenance == EvidenceStatus.MEASURED.value]
    dom_modelled = [p for p in dominated if p.provenance != EvidenceStatus.MEASURED.value]
    return dom_measured, dom_modelled


def _point_from_dict(item: dict[str, Any]) -> FrontierPoint:
    """Convert a JSON-serialized frontier entry into a FrontierPoint."""
    return FrontierPoint(
        record_id=str(item.get("record_id", "")),
        config=dict(item.get("config") or {}),
        quality=float(item["quality"]),
        cost_usd_per_1m=float(item["cost_usd_per_1m"]),
        latency_p95_ms=float(item["latency_p95_ms"]),
        label=str(item.get("label", "")),
        provenance=str(item.get("provenance", EvidenceStatus.UNVERIFIED.value)),
        bound=item.get("bound"),
    )


def _coerce_dossier(dossier: PlanDossier | dict[str, Any]) -> PlanDossier:
    """Accept either a ``PlanDossier`` dataclass or a JSON-decoded dossier dict."""
    if isinstance(dossier, PlanDossier):
        return dossier
    return PlanDossier(
        workload_name=str(dossier.get("workload_name") or dossier.get("workload") or "unknown"),
        measured_frontier=[_point_from_dict(p) for p in dossier.get("measured_frontier", [])],
        modelled_frontier=[_point_from_dict(p) for p in dossier.get("modelled_frontier", [])],
        unscored=list(dossier.get("unscored") or dossier.get("unscored_record_ids") or []),
        provenance_counts=dict(dossier.get("provenance_counts") or {}),
        dominated=[_point_from_dict(p) for p in dossier.get("dominated", [])],
        amdahl_ceiling=dict(dossier.get("amdahl_ceiling") or {}),
    )


def plot_frontier(
    dossier: PlanDossier | dict[str, Any],
    out_dir: str | Path,
    *,
    prefix: str = "pareto",
    unscored_points: list[FrontierPoint] | None = None,
) -> dict[str, Path]:
    """Render 3D Pareto frontier and two 2D projections to SVG and PNG.

    Parameters
    ----------
    dossier:
        Planner output containing ``measured_frontier``, ``modelled_frontier``,
        ``dominated``, ``unscored``, ``provenance_counts``, and ``amdahl_ceiling``.
    out_dir:
        Directory where SVG and PNG files are written (created if missing).
    prefix:
        Filename prefix for emitted artifacts (default ``"pareto"``).
    unscored_points:
        Optional list of unscored :class:`FrontierPoint` records (with cost and
        latency populated) to plot directly as ``X`` markers.

    Returns
    -------
    dict[str, Path]
        Mapping of artifact keys (``frontier_3d_svg``, ``frontier_3d_png``,
        ``cost_vs_latency_svg``, ``cost_vs_latency_png``,
        ``cost_vs_quality_svg``, ``cost_vs_quality_png``) to written paths.
    """
    matplotlib, plt, line2d_cls = _require_matplotlib()
    parsed = _coerce_dossier(dossier)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    dom_measured, dom_modelled = _split_dominated(parsed.dominated)
    unscored = list(unscored_points or [])
    footer = _provenance_footer(parsed)
    amdahl_info = _amdahl_ceiling_ms(parsed)
    handles = _legend_handles(line2d_cls)
    dossier = parsed

    rc_overrides = {
        "svg.hashsalt": "paretoplanner-v1",
        "font.family": "DejaVu Sans",
        "axes.grid": True,
        "grid.alpha": 0.25,
    }

    outputs: dict[str, Path] = {}

    with matplotlib.rc_context(rc_overrides):
        # ------------------------------------------------------------------
        # 1. 3D Pareto frontier: Cost x Latency x Quality
        # ------------------------------------------------------------------
        fig3d = plt.figure(figsize=(9.0, 6.5))
        ax3d = fig3d.add_subplot(111, projection="3d")
        ax3d.set_title(f"3D Pareto Frontier — {dossier.workload_name}", pad=14)
        ax3d.set_xlabel(_X_LABEL, labelpad=10)
        ax3d.set_ylabel(_Y_LABEL, labelpad=10)
        ax3d.set_zlabel(_Z_LABEL, labelpad=10)

        if dom_measured:
            ax3d.scatter(
                [p.cost_usd_per_1m for p in dom_measured],
                [p.latency_p95_ms for p in dom_measured],
                [p.quality for p in dom_measured],
                marker="o",
                facecolor=_DOMINATED_COLOR,
                edgecolor=_DOMINATED_EDGE,
                s=36,
                alpha=0.55,
                depthshade=False,
            )
        if dom_modelled:
            ax3d.scatter(
                [p.cost_usd_per_1m for p in dom_modelled],
                [p.latency_p95_ms for p in dom_modelled],
                [p.quality for p in dom_modelled],
                marker="o",
                facecolor="none",
                edgecolor=_DOMINATED_COLOR,
                linewidths=1.2,
                s=36,
                depthshade=False,
            )
        if dossier.modelled_frontier:
            ordered_mod = sorted(dossier.modelled_frontier, key=lambda p: p.cost_usd_per_1m)
            ax3d.plot(
                [p.cost_usd_per_1m for p in ordered_mod],
                [p.latency_p95_ms for p in ordered_mod],
                [p.quality for p in ordered_mod],
                color=_MODELLED_COLOR,
                linestyle="--",
                linewidth=1.6,
                alpha=0.85,
            )
            ax3d.scatter(
                [p.cost_usd_per_1m for p in ordered_mod],
                [p.latency_p95_ms for p in ordered_mod],
                [p.quality for p in ordered_mod],
                marker="o",
                facecolor="none",
                edgecolor=_MODELLED_COLOR,
                linewidths=1.8,
                s=70,
                depthshade=False,
            )
        if dossier.measured_frontier:
            ordered_meas = sorted(dossier.measured_frontier, key=lambda p: p.cost_usd_per_1m)
            ax3d.plot(
                [p.cost_usd_per_1m for p in ordered_meas],
                [p.latency_p95_ms for p in ordered_meas],
                [p.quality for p in ordered_meas],
                color=_MEASURED_COLOR,
                linestyle="-",
                linewidth=2.0,
                alpha=0.9,
            )
            ax3d.scatter(
                [p.cost_usd_per_1m for p in ordered_meas],
                [p.latency_p95_ms for p in ordered_meas],
                [p.quality for p in ordered_meas],
                marker="o",
                facecolor=_MEASURED_COLOR,
                edgecolor=_MEASURED_EDGE,
                s=75,
                depthshade=False,
            )
        if unscored:
            ax3d.scatter(
                [p.cost_usd_per_1m for p in unscored],
                [p.latency_p95_ms for p in unscored],
                [p.quality for p in unscored],
                marker="x",
                color=_UNSCORED_COLOR,
                s=55,
                linewidths=1.6,
                depthshade=False,
            )

        if amdahl_info is not None:
            floor_ms, amdahl_label = amdahl_info
            ax3d.text2D(
                0.02,
                0.95,
                amdahl_label,
                transform=ax3d.transAxes,
                fontsize=8.5,
                color=_AMDAHL_COLOR,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fffbeb", "edgecolor": _AMDAHL_COLOR},
            )

        ax3d.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)
        fig3d.text(0.5, 0.015, footer, ha="center", va="bottom", fontsize=8.5, color="#334155")
        fig3d.subplots_adjust(bottom=0.1, top=0.92)

        p3d_svg = target_dir / f"{prefix}_frontier_3d.svg"
        p3d_png = target_dir / f"{prefix}_frontier_3d.png"
        _save_deterministic(fig3d, p3d_svg, p3d_png)
        plt.close(fig3d)
        outputs["frontier_3d_svg"] = p3d_svg
        outputs["frontier_3d_png"] = p3d_png

        # ------------------------------------------------------------------
        # 2. 2D Projection A: Cost vs Latency p95 (with Amdahl ceiling line)
        # ------------------------------------------------------------------
        fig_cl, ax_cl = plt.subplots(figsize=(8.5, 5.5))
        ax_cl.set_title(f"Cost vs. Latency p95 — {dossier.workload_name}", pad=12)
        ax_cl.set_xlabel(_X_LABEL)
        ax_cl.set_ylabel(_Y_LABEL)

        if dom_measured:
            ax_cl.scatter(
                [p.cost_usd_per_1m for p in dom_measured],
                [p.latency_p95_ms for p in dom_measured],
                marker="o",
                facecolor=_DOMINATED_COLOR,
                edgecolor=_DOMINATED_EDGE,
                s=40,
                alpha=0.55,
                zorder=2,
            )
        if dom_modelled:
            ax_cl.scatter(
                [p.cost_usd_per_1m for p in dom_modelled],
                [p.latency_p95_ms for p in dom_modelled],
                marker="o",
                facecolor="none",
                edgecolor=_DOMINATED_COLOR,
                linewidths=1.2,
                s=40,
                zorder=2,
            )
        if dossier.modelled_frontier:
            ordered_mod = sorted(dossier.modelled_frontier, key=lambda p: p.cost_usd_per_1m)
            ax_cl.plot(
                [p.cost_usd_per_1m for p in ordered_mod],
                [p.latency_p95_ms for p in ordered_mod],
                color=_MODELLED_COLOR,
                linestyle="--",
                linewidth=1.6,
                alpha=0.85,
                zorder=3,
            )
            ax_cl.scatter(
                [p.cost_usd_per_1m for p in ordered_mod],
                [p.latency_p95_ms for p in ordered_mod],
                marker="o",
                facecolor="none",
                edgecolor=_MODELLED_COLOR,
                linewidths=1.8,
                s=72,
                zorder=4,
            )
            for idx, pt in enumerate(ordered_mod):
                lbl = pt.label or str(pt.config.get("target", ""))
                if lbl:
                    ax_cl.annotate(
                        lbl,
                        (pt.cost_usd_per_1m, pt.latency_p95_ms),
                        textcoords="offset points",
                        xytext=(6, 6 if idx % 2 == 0 else -12),
                        fontsize=7.5,
                        color=_MODELLED_COLOR,
                    )
        if dossier.measured_frontier:
            ordered_meas = sorted(dossier.measured_frontier, key=lambda p: p.cost_usd_per_1m)
            ax_cl.plot(
                [p.cost_usd_per_1m for p in ordered_meas],
                [p.latency_p95_ms for p in ordered_meas],
                color=_MEASURED_COLOR,
                linestyle="-",
                linewidth=2.0,
                alpha=0.9,
                zorder=4,
            )
            ax_cl.scatter(
                [p.cost_usd_per_1m for p in ordered_meas],
                [p.latency_p95_ms for p in ordered_meas],
                marker="o",
                facecolor=_MEASURED_COLOR,
                edgecolor=_MEASURED_EDGE,
                s=76,
                zorder=5,
            )
            for idx, pt in enumerate(ordered_meas):
                lbl = pt.label or str(pt.config.get("target", ""))
                if lbl:
                    ax_cl.annotate(
                        lbl,
                        (pt.cost_usd_per_1m, pt.latency_p95_ms),
                        textcoords="offset points",
                        xytext=(6, -12 if idx % 2 == 0 else 6),
                        fontsize=7.5,
                        color=_MEASURED_EDGE,
                    )
        if unscored:
            ax_cl.scatter(
                [p.cost_usd_per_1m for p in unscored],
                [p.latency_p95_ms for p in unscored],
                marker="x",
                color=_UNSCORED_COLOR,
                s=58,
                linewidths=1.6,
                zorder=3,
            )

        cl_handles = list(handles)
        if amdahl_info is not None:
            floor_ms, amdahl_label = amdahl_info
            ax_cl.axhspan(0, floor_ms, color="#fef3c7", alpha=0.35, zorder=1)
            ax_cl.axhline(
                y=floor_ms,
                color=_AMDAHL_COLOR,
                linestyle="--",
                linewidth=1.6,
                zorder=3,
            )
            ax_cl.annotate(
                amdahl_label,
                xy=(0.02, floor_ms),
                xycoords=("axes fraction", "data"),
                xytext=(0, 6),
                textcoords="offset points",
                fontsize=8.5,
                color=_AMDAHL_COLOR,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fffbeb", "edgecolor": _AMDAHL_COLOR},
            )
            cl_handles.append(
                line2d_cls(
                    [0],
                    [0],
                    color=_AMDAHL_COLOR,
                    linestyle="--",
                    linewidth=1.6,
                    label="Amdahl ceiling",
                )
            )

        ax_cl.legend(handles=cl_handles, loc="upper right", fontsize=8, framealpha=0.9)
        fig_cl.text(0.5, 0.015, footer, ha="center", va="bottom", fontsize=8.5, color="#334155")
        fig_cl.subplots_adjust(bottom=0.14, top=0.90)

        pcl_svg = target_dir / f"{prefix}_cost_vs_latency.svg"
        pcl_png = target_dir / f"{prefix}_cost_vs_latency.png"
        _save_deterministic(fig_cl, pcl_svg, pcl_png)
        plt.close(fig_cl)
        outputs["cost_vs_latency_svg"] = pcl_svg
        outputs["cost_vs_latency_png"] = pcl_png

        # ------------------------------------------------------------------
        # 3. 2D Projection B: Cost vs Quality
        # ------------------------------------------------------------------
        fig_cq, ax_cq = plt.subplots(figsize=(8.5, 5.5))
        ax_cq.set_title(f"Cost vs. Quality — {dossier.workload_name}", pad=12)
        ax_cq.set_xlabel(_X_LABEL)
        ax_cq.set_ylabel(_Z_LABEL)

        if dom_measured:
            ax_cq.scatter(
                [p.cost_usd_per_1m for p in dom_measured],
                [p.quality for p in dom_measured],
                marker="o",
                facecolor=_DOMINATED_COLOR,
                edgecolor=_DOMINATED_EDGE,
                s=40,
                alpha=0.55,
                zorder=2,
            )
        if dom_modelled:
            ax_cq.scatter(
                [p.cost_usd_per_1m for p in dom_modelled],
                [p.quality for p in dom_modelled],
                marker="o",
                facecolor="none",
                edgecolor=_DOMINATED_COLOR,
                linewidths=1.2,
                s=40,
                zorder=2,
            )
        if dossier.modelled_frontier:
            ordered_mod = sorted(dossier.modelled_frontier, key=lambda p: p.cost_usd_per_1m)
            ax_cq.plot(
                [p.cost_usd_per_1m for p in ordered_mod],
                [p.quality for p in ordered_mod],
                color=_MODELLED_COLOR,
                linestyle="--",
                linewidth=1.6,
                alpha=0.85,
                zorder=3,
            )
            ax_cq.scatter(
                [p.cost_usd_per_1m for p in ordered_mod],
                [p.quality for p in ordered_mod],
                marker="o",
                facecolor="none",
                edgecolor=_MODELLED_COLOR,
                linewidths=1.8,
                s=72,
                zorder=4,
            )
        if dossier.measured_frontier:
            ordered_meas = sorted(dossier.measured_frontier, key=lambda p: p.cost_usd_per_1m)
            ax_cq.plot(
                [p.cost_usd_per_1m for p in ordered_meas],
                [p.quality for p in ordered_meas],
                color=_MEASURED_COLOR,
                linestyle="-",
                linewidth=2.0,
                alpha=0.9,
                zorder=4,
            )
            ax_cq.scatter(
                [p.cost_usd_per_1m for p in ordered_meas],
                [p.quality for p in ordered_meas],
                marker="o",
                facecolor=_MEASURED_COLOR,
                edgecolor=_MEASURED_EDGE,
                s=76,
                zorder=5,
            )
        if unscored:
            ax_cq.scatter(
                [p.cost_usd_per_1m for p in unscored],
                [p.quality for p in unscored],
                marker="x",
                color=_UNSCORED_COLOR,
                s=58,
                linewidths=1.6,
                zorder=3,
            )

        ax_cq.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)
        fig_cq.text(0.5, 0.015, footer, ha="center", va="bottom", fontsize=8.5, color="#334155")
        fig_cq.subplots_adjust(bottom=0.14, top=0.90)

        pcq_svg = target_dir / f"{prefix}_cost_vs_quality.svg"
        pcq_png = target_dir / f"{prefix}_cost_vs_quality.png"
        _save_deterministic(fig_cq, pcq_svg, pcq_png)
        plt.close(fig_cq)
        outputs["cost_vs_quality_svg"] = pcq_svg
        outputs["cost_vs_quality_png"] = pcq_png

    return outputs


_CURVE_PALETTE: tuple[str, ...] = (
    "#15803d",  # emerald
    "#b91c1c",  # crimson
    "#1d4ed8",  # royal blue
    "#7e22ce",  # purple
    "#c2410c",  # burnt orange
    "#0f766e",  # teal
)


def plot_composite_curves(
    curves: Sequence[EnterpriseCompositeCurve],
    out_dir: str | Path,
    *,
    prefix: str = "enterprise_composite",
    title: str | None = None,
) -> dict[str, Path]:
    """Render whole-enterprise composite Pareto curves (Interactivity vs. Tokens/$1 TCO).

    Each curve represents a complete heterogeneous enterprise system (edge tier
    + WAN/data plane + KV-cache + cloud accelerator pool) swept across
    concurrency, with a stage-derived Amdahl interactivity ceiling.

    Provenance encoding matches :func:`plot_frontier`:
    - Solid line + filled circles = ``measured``
    - Dashed line + hollow circles = ``modelled``
    """
    matplotlib, plt, _ = _require_matplotlib()
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    non_empty = [c for c in curves if c.points]
    if not non_empty:
        raise ValueError("plot_composite_curves requires at least one non-empty curve")

    rc_overrides = {
        "svg.hashsalt": "paretoplanner-v1",
        "font.family": "DejaVu Sans",
        "axes.grid": True,
        "grid.alpha": 0.25,
    }

    with matplotlib.rc_context(rc_overrides):
        fig, ax = plt.subplots(figsize=(11.0, 6.2))
        workload_label = non_empty[0].workload_name
        ax.set_title(
            title or f"Whole-Enterprise Composite Pareto Curves — {workload_label}",
            pad=14,
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("P90 Interactivity (tok/s/user)", fontsize=10.5)
        ax.set_ylabel("Total Tokens per $1 TCO (M tok/$)", fontsize=10.5)

        measured_curves = 0
        modelled_curves = 0
        total_points = 0
        finite_ceilings: list[tuple[str, float, float]] = []

        for idx, curve in enumerate(non_empty):
            color = _CURVE_PALETTE[idx % len(_CURVE_PALETTE)]
            is_measured = curve.provenance == EvidenceStatus.MEASURED.value
            if is_measured:
                measured_curves += 1
            else:
                modelled_curves += 1

            pts = sorted(curve.points, key=lambda p: p.concurrency)
            total_points += len(pts)
            xs = [p.interactivity_tok_s_per_user for p in pts]
            ys_m = [p.tokens_per_dollar_tco / 1e6 for p in pts]

            label = f"{curve.environment_name} [{curve.provenance}] — {curve.hardware_composition}"
            ax.plot(
                xs,
                ys_m,
                color=color,
                linestyle="-" if is_measured else "--",
                linewidth=2.2,
                marker="o",
                markersize=6.0,
                markerfacecolor=color if is_measured else "white",
                markeredgecolor=color,
                markeredgewidth=1.6,
                label=label,
                zorder=4,
            )

            # Callout badge at the median concurrency point on the curve
            mid = pts[len(pts) // 2]
            ax.annotate(
                f"{curve.environment_name} (c={mid.concurrency})",
                xy=(mid.interactivity_tok_s_per_user, mid.tokens_per_dollar_tco / 1e6),
                xytext=(8, 6 if idx % 2 == 0 else -14),
                textcoords="offset points",
                fontsize=8.0,
                fontweight="bold",
                color=color,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": color, "alpha": 0.9},
                zorder=5,
            )

            if curve.amdahl_max_interactivity_tok_s < 1e9:
                finite_ceilings.append(
                    (
                        curve.environment_name,
                        curve.amdahl_max_interactivity_tok_s,
                        curve.amdahl_serial_floor_ms,
                    )
                )

        # Draw tightest stage-derived Amdahl interactivity ceiling if within visible range
        if finite_ceilings:
            max_x = max(p.interactivity_tok_s_per_user for c in non_empty for p in c.points)
            cname, ceil_x, floor_ms = min(finite_ceilings, key=lambda item: item[1])
            if ceil_x <= max_x * 3.0:
                ax.axvline(
                    x=ceil_x,
                    color=_AMDAHL_COLOR,
                    linestyle="--",
                    linewidth=1.6,
                    zorder=3,
                )
                right_edge = max(max_x * 1.15, ceil_x * 1.1)
                ax.axvspan(ceil_x, right_edge, color="#fef3c7", alpha=0.30, zorder=1)
                ax.annotate(
                    f"Amdahl ceiling ({cname}): {ceil_x:.0f} tok/s/user\n(serial floor: {floor_ms:.1f} ms)",
                    xy=(ceil_x, 0.92),
                    xycoords=("data", "axes fraction"),
                    xytext=(-8, 0),
                    textcoords="offset points",
                    ha="right",
                    va="top",
                    fontsize=8.0,
                    color=_AMDAHL_COLOR,
                    bbox={"boxstyle": "round,pad=0.28", "facecolor": "#fffbeb", "edgecolor": _AMDAHL_COLOR},
                )

        ax.text(
            0.985,
            0.97,
            "Better ↗",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9.0,
            fontweight="bold",
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1"},
        )

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=1,
            fontsize=8.0,
            framealpha=0.95,
        )
        footer = (
            f"Workload: {workload_label}  |  curves: {len(non_empty)} "
            f"(measured: {measured_curves}, modelled: {modelled_curves})  ·  "
            f"operating points: {total_points}  ·  filled = measured, hollow/dashed = modelled"
        )
        fig.text(0.5, 0.01, footer, ha="center", va="bottom", fontsize=8.0, color="#334155")
        fig.subplots_adjust(bottom=0.28, top=0.91, left=0.09, right=0.97)

        svg_path = target_dir / f"{prefix}_interactivity_vs_tco.svg"
        png_path = target_dir / f"{prefix}_interactivity_vs_tco.png"
        _save_deterministic(fig, svg_path, png_path)
        plt.close(fig)

    return {
        "composite_svg": svg_path,
        "composite_png": png_path,
    }


__all__ = ["plot_composite_curves", "plot_frontier"]
