"""Presentation for a plan: an SVG frontier and a Markdown memo, both from the dossier alone.

Two rules shape this module:

* **No new dependency.** The dossier is already the artifact; a plot is a projection of it, so the SVG is
  written with ``xml.etree`` rather than pulling a plotting library into `planner/` (Spec 13's L2 surface).
  Ticket #12 is where richer plots live; this is the honest minimum that a reviewer can open.
* **Provenance is visible.** Measured and modelled points are drawn differently and labelled in the legend. A
  chart that hides which points are projections is exactly the kind of figure this repository exists to
  prevent.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from paretoplanner.planner.cli_support import CliError, ExitCode

#: Canvas geometry, in SVG user units (1 unit = 1 px at default scale).
_WIDTH = 760
_HEIGHT = 420
_MARGIN_LEFT = 78
_MARGIN_RIGHT = 210
_MARGIN_TOP = 44
_MARGIN_BOTTOM = 56

#: Colour per provenance tier. Measured is solid, everything else is hollow — shape *and* colour, because a
#: colour-only distinction fails for a colour-blind reader and in greyscale print.
_FILL = {
    "measured": "#1b5e20",
    "modelled": "#e65100",
    "vendor_claim": "#6a1b9a",
    "arch_ready": "#546e7a",
    "unverified": "#9e9e9e",
}


def _points_of(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Every frontier point in the dossier, measured first."""
    points = list(payload.get("measured_frontier") or []) + list(payload.get("modelled_frontier") or [])
    return [point for point in points if point.get("cost_usd_per_1m") and point.get("latency_p95_ms")]


def plot_frontier_svg(
    payload: dict[str, Any], destination: str | Path, *, title: str | None = None
) -> Path:
    """Write a cost-vs-latency scatter of the frontier, one marker style per provenance tier.

    Args:
        payload: The dossier document ``plan``/``simulate`` emit.
        destination: Where to write the ``.svg``.
        title: Chart title; defaults to the dossier's workload name.

    Returns:
        The path written.

    Raises:
        CliError: ``empty_frontier_plot`` when the dossier has no point with both a cost and a latency — an
            empty chart is worse than no chart, because it looks like "nothing is expensive".
    """
    points = _points_of(payload)
    if not points:
        raise CliError(
            "empty_frontier_plot",
            "no frontier point carries both a cost and a latency; nothing to plot",
            exit_code=ExitCode.INFEASIBLE,
        )
    xs = [float(point["cost_usd_per_1m"]) for point in points]
    ys = [float(point["latency_p95_ms"]) for point in points]
    x_max = max(xs) or 1.0
    y_max = max(ys) or 1.0

    def sx(value: float) -> float:
        return _MARGIN_LEFT + (value / x_max) * (_WIDTH - _MARGIN_LEFT - _MARGIN_RIGHT)

    def sy(value: float) -> float:
        # Latency grows downward is wrong for a reader: keep the origin at the bottom.
        return _HEIGHT - _MARGIN_BOTTOM - (value / y_max) * (_HEIGHT - _MARGIN_TOP - _MARGIN_BOTTOM)

    root = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": str(_WIDTH),
            "height": str(_HEIGHT),
            "viewBox": f"0 0 {_WIDTH} {_HEIGHT}",
            "role": "img",
        },
    )
    heading = title or f"Pareto frontier — {payload.get('workload', 'workload')}"
    ET.SubElement(root, "title").text = heading
    ET.SubElement(root, "text", {"x": "24", "y": "26", "font-size": "15", "font-family": "sans-serif"}).text = heading

    axis = {"stroke": "#424242", "stroke-width": "1"}
    ET.SubElement(
        root, "line",
        {"x1": str(_MARGIN_LEFT), "y1": str(_HEIGHT - _MARGIN_BOTTOM),
         "x2": str(_WIDTH - _MARGIN_RIGHT), "y2": str(_HEIGHT - _MARGIN_BOTTOM), **axis},
    )
    ET.SubElement(
        root, "line",
        {"x1": str(_MARGIN_LEFT), "y1": str(_MARGIN_TOP),
         "x2": str(_MARGIN_LEFT), "y2": str(_HEIGHT - _MARGIN_BOTTOM), **axis},
    )
    label = {"font-size": "12", "font-family": "sans-serif", "fill": "#424242"}
    ET.SubElement(
        root, "text",
        {"x": str((_MARGIN_LEFT + _WIDTH - _MARGIN_RIGHT) / 2), "y": str(_HEIGHT - 18),
         "text-anchor": "middle", **label},
    ).text = "cost (USD per 1M output tokens)"
    ET.SubElement(
        root, "text",
        {"x": "20", "y": str((_MARGIN_TOP + _HEIGHT - _MARGIN_BOTTOM) / 2),
         "transform": f"rotate(-90 20 {(_MARGIN_TOP + _HEIGHT - _MARGIN_BOTTOM) / 2})",
         "text-anchor": "middle", **label},
    ).text = "latency p95 (ms)"

    # Ticks: four steps on each axis is enough to read a position, and keeps the SVG small.
    for step in range(1, 5):
        fraction = step / 4
        ET.SubElement(
            root, "text",
            {"x": str(sx(x_max * fraction)), "y": str(_HEIGHT - _MARGIN_BOTTOM + 16),
             "text-anchor": "middle", "font-size": "10", "fill": "#616161"},
        ).text = f"{x_max * fraction:.2f}"
        ET.SubElement(
            root, "text",
            {"x": str(_MARGIN_LEFT - 8), "y": str(sy(y_max * fraction) + 4),
             "text-anchor": "end", "font-size": "10", "fill": "#616161"},
        ).text = f"{y_max * fraction:.0f}"

    for point in points:
        tier = str(point.get("provenance", "unverified"))
        colour = _FILL.get(tier, _FILL["unverified"])
        measured = tier == "measured"
        marker = ET.SubElement(
            root, "circle",
            {
                "cx": str(sx(float(point["cost_usd_per_1m"]))),
                "cy": str(sy(float(point["latency_p95_ms"]))),
                "r": "6",
                "fill": colour if measured else "none",
                "stroke": colour,
                "stroke-width": "2",
            },
        )
        ET.SubElement(marker, "title").text = (
            f"{point.get('record_id')} — {tier}, "
            f"{point['cost_usd_per_1m']:.3f} USD/1M, {point['latency_p95_ms']:.0f} ms"
        )

    legend_x = _WIDTH - _MARGIN_RIGHT + 24
    ET.SubElement(
        root, "text",
        {"x": str(legend_x), "y": str(_MARGIN_TOP + 4), "font-size": "12", "font-family": "sans-serif"},
    ).text = "provenance"
    for index, tier in enumerate(("measured", "modelled", "vendor_claim")):
        y = _MARGIN_TOP + 22 + index * 20
        filled = tier == "measured"
        ET.SubElement(
            root, "circle",
            {"cx": str(legend_x + 6), "cy": str(y - 4), "r": "5",
             "fill": _FILL[tier] if filled else "none", "stroke": _FILL[tier], "stroke-width": "2"},
        )
        ET.SubElement(
            root, "text",
            {"x": str(legend_x + 18), "y": str(y), "font-size": "11", "font-family": "sans-serif"},
        ).text = tier
    ET.SubElement(
        root, "text",
        {"x": str(legend_x), "y": str(_HEIGHT - _MARGIN_BOTTOM),
         "font-size": "10", "font-family": "sans-serif", "fill": "#616161"},
    ).text = "hollow = projection, solid = measured"

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def render_dossier_markdown(payload: dict[str, Any], destination: str | Path) -> Path:
    """Write a readable memo: the recommendation, the frontier, and what was excluded and why.

    Args:
        payload: The dossier document.
        destination: Where to write the ``.md``.

    Returns:
        The path written.
    """
    lines = [
        f"# Pareto plan — {payload.get('workload', 'workload')}",
        "",
        f"- records considered: **{payload.get('records_considered', 0)}**",
        f"- provenance: {payload.get('provenance_counts') or 'none'}",
        f"- dominated: {payload.get('dominated_count', 0)}",
        "",
    ]
    recommendation = payload.get("recommendation")
    if recommendation:
        lines += [
            "## Recommendation",
            "",
            f"- record `{recommendation.get('record_id')}` ({recommendation.get('provenance')})",
            f"- {recommendation.get('cost_usd_per_1m')} USD / 1M tokens at "
            f"{recommendation.get('latency_p95_ms')} ms p95",
            f"- bound: {recommendation.get('bound')}, quality {recommendation.get('quality')}",
            "",
        ]
    else:
        reason = payload.get("recommendation_reason") or "no feasible point"
        lines += ["## No recommendation", "", f"- {reason}", ""]

    for title, key in (("Measured frontier", "measured_frontier"), ("Modelled frontier", "modelled_frontier")):
        points = payload.get(key) or []
        lines += [f"## {title} ({len(points)})", ""]
        if points:
            lines += ["| record | provenance | USD/1M | p95 ms | bound |", "|---|---|---|---|---|"]
            lines += [
                f"| `{point.get('record_id')}` | {point.get('provenance')} | "
                f"{point.get('cost_usd_per_1m')} | {point.get('latency_p95_ms')} | {point.get('bound')} |"
                for point in points
            ]
        else:
            lines.append("_none_")
        lines.append("")

    pipeline_ir = payload.get("pipeline_ir")
    breakdown = payload.get("pipeline_latency_breakdown")
    if pipeline_ir and breakdown:
        lines += [
            f"## Pipeline IR (`{pipeline_ir.get('dialect', 'pipeline')}`)",
            "",
            f"- host ms: **{breakdown.get('host_ms')}** | "
            f"accelerator ms: **{breakdown.get('accelerator_ms')}** | "
            f"total ms: **{breakdown.get('total_ms')}** "
            f"(provenance: {breakdown.get('provenance')})",
            "",
            "| stage | intent | tier | ms | provenance |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| `{row.get('stage_id')}` | {row.get('intent')} | {row.get('tier')} | "
            f"{row.get('expected_ms')} | {row.get('provenance')} |"
            for row in breakdown.get("per_stage", ())
        ]
        lines.append("")

    if payload.get("warnings"):
        lines += ["## Warnings", ""] + [f"- {warning}" for warning in payload["warnings"]] + [""]
    lines += [
        "---",
        "",
        "_Generated by `paretoplanner plan --render`. Every number carries the provenance in its row; a "
        "modelled point is a projection, not a measurement._",
    ]
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


__all__ = ["plot_frontier_svg", "render_dossier_markdown"]
