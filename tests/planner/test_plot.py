"""Tests for static SVG/PNG Pareto frontier plotting with provenance encoding (S4.2, #12)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from paretoplanner.evidence import EvidenceStatus
from paretoplanner.planner.core import FrontierPoint, PlanDossier, amdahl_ceiling
from paretoplanner.planner.plot import plot_frontier

REPO_ROOT = Path(__file__).resolve().parents[2]
RAG_WORKLOAD = REPO_ROOT / "examples" / "quickscale-rag.yaml"
RACK_ENV = REPO_ROOT / "examples" / "rack-quickscale-90gpu.yaml"
QUALCOMM_FLEET_ENV = REPO_ROOT / "examples" / "fleet-qualcomm-edge-cloud.yaml"


def _sample_mixed_dossier() -> PlanDossier:
    """Build a dossier containing measured, modelled, dominated, unscored, and Amdahl ceiling."""
    ceiling = amdahl_ceiling(
        {
            "llm_prefill_decode": 310.0,
            "vector_retrieval_qdrant": 95.0,
            "reranker_cross_encoder": 65.0,
            "gateway_and_guardrails": 30.0,
        },
        optimized_component="llm_prefill_decode",
        optimized_speedup=2.0,
    )
    return PlanDossier(
        workload_name="quickscale-rag-enterprise",
        measured_frontier=[
            FrontierPoint(
                record_id="rec-m1",
                config={"engine": "vllm", "tp": 2},
                quality=0.86,
                cost_usd_per_1m=0.42,
                latency_p95_ms=285.0,
                label="vllm-h100-fp8",
                provenance=EvidenceStatus.MEASURED.value,
            ),
            FrontierPoint(
                record_id="rec-m2",
                config={"engine": "sglang", "tp": 1},
                quality=0.82,
                cost_usd_per_1m=0.24,
                latency_p95_ms=340.0,
                label="sglang-l4-awq",
                provenance=EvidenceStatus.MEASURED.value,
            ),
        ],
        modelled_frontier=[
            FrontierPoint(
                record_id="rec-s1",
                config={"engine": "vllm", "tp": 4},
                quality=0.88,
                cost_usd_per_1m=0.55,
                latency_p95_ms=230.0,
                label="sim-mi355x-fp8",
                provenance=EvidenceStatus.MODELLED.value,
                bound="memory",
            ),
        ],
        dominated=[
            FrontierPoint(
                record_id="rec-d1",
                config={"engine": "vllm", "tp": 1},
                quality=0.80,
                cost_usd_per_1m=0.60,
                latency_p95_ms=420.0,
                label="vllm-dominated-measured",
                provenance=EvidenceStatus.MEASURED.value,
            ),
            FrontierPoint(
                record_id="rec-d2",
                config={"engine": "sglang", "tp": 2},
                quality=0.79,
                cost_usd_per_1m=0.70,
                latency_p95_ms=460.0,
                label="sim-dominated-modelled",
                provenance=EvidenceStatus.MODELLED.value,
                bound="compute",
            ),
        ],
        unscored=["rec-u1"],
        provenance_counts={
            EvidenceStatus.MEASURED.value: 3,
            EvidenceStatus.MODELLED.value: 2,
        },
        amdahl_ceiling=ceiling,
    )


@pytest.mark.unit
def test_plot_frontier_emits_3d_and_two_2d_svg_and_png(tmp_path: Path) -> None:
    """plot_frontier writes 3D + two 2D projections as both SVG and PNG with provenance encoding."""
    dossier = _sample_mixed_dossier()
    unscored_pts = [
        FrontierPoint(
            record_id="rec-u1",
            config={"engine": "vllm"},
            quality=0.0,
            cost_usd_per_1m=0.35,
            latency_p95_ms=390.0,
            provenance=EvidenceStatus.UNVERIFIED.value,
        )
    ]

    outputs = plot_frontier(dossier, tmp_path, unscored_points=unscored_pts)

    expected_keys = {
        "frontier_3d_svg",
        "frontier_3d_png",
        "cost_vs_latency_svg",
        "cost_vs_latency_png",
        "cost_vs_quality_svg",
        "cost_vs_quality_png",
    }
    assert set(outputs) == expected_keys
    for path in outputs.values():
        assert path.exists()
        assert path.stat().st_size > 0

    cl_svg = outputs["cost_vs_latency_svg"].read_text(encoding="utf-8")
    cq_svg = outputs["cost_vs_quality_svg"].read_text(encoding="utf-8")
    f3d_svg = outputs["frontier_3d_svg"].read_text(encoding="utf-8")

    # Visually distinct marker classes: measured filled (#0f766e) vs modelled hollow (none + #2563eb)
    assert "#0f766e" in cl_svg
    assert "#2563eb" in cl_svg
    assert "fill: none" in cl_svg
    assert "#dc2626" in cl_svg

    # Amdahl ceiling line and share annotation present
    assert "Amdahl ceiling:" in cl_svg
    assert "190.0 ms" in cl_svg
    assert "62.0%" in cl_svg

    # Axis labels carry units; counts appear in footer
    for svg_text in (cl_svg, cq_svg, f3d_svg):
        assert "Cost (USD / 1M tokens)" in svg_text
        assert "measured: 3" in svg_text
        assert "modelled: 2" in svg_text
        assert "unscored: 1" in svg_text
    assert "Latency p95 (ms)" in cl_svg
    assert "Quality (score)" in cq_svg


@pytest.mark.unit
def test_plot_frontier_svg_is_byte_stable_across_reruns(tmp_path: Path) -> None:
    """Two runs on the same dossier produce byte-for-byte identical SVG files."""
    dossier = _sample_mixed_dossier()
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    files_a = plot_frontier(dossier, out_a)
    files_b = plot_frontier(dossier, out_b)

    for key in ("frontier_3d_svg", "cost_vs_latency_svg", "cost_vs_quality_svg"):
        assert files_a[key].read_bytes() == files_b[key].read_bytes(), f"{key} was not byte-stable"


@pytest.mark.integration
def test_plot_frontier_actual_enterprise_rack_use_case(tmp_path: Path) -> None:
    """End-to-end test using examples/quickscale-rag.yaml + examples/rack-quickscale-90gpu.yaml."""
    from paretoplanner.pipeline import evaluate_pipeline

    result = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        environment=RACK_ENV,
        allow_modelled=True,
    )
    dossier = dict(result.dossier)
    dossier["amdahl_ceiling"] = amdahl_ceiling(
        {
            "llm_prefill_decode": 310.0,
            "vector_retrieval_qdrant": 95.0,
            "reranker_cross_encoder": 65.0,
            "gateway_and_guardrails": 30.0,
        },
        optimized_component="llm_prefill_decode",
        optimized_speedup=2.0,
    )

    outputs = plot_frontier(dossier, tmp_path, prefix="quickscale_90gpu")
    assert len(outputs) == 6
    cl_svg = outputs["cost_vs_latency_svg"].read_text(encoding="utf-8")
    assert "Amdahl ceiling:" in cl_svg
    assert "Cost (USD / 1M tokens)" in cl_svg
    assert "Latency p95 (ms)" in cl_svg


@pytest.mark.integration
def test_plot_frontier_heterogeneous_qualcomm_edge_cloud_fleet(tmp_path: Path) -> None:
    """End-to-end federated test: cloud GPUs + Qualcomm AI Hub Snapdragon edge processors."""
    from paretoplanner.pipeline import evaluate_pipeline

    result = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        environment=QUALCOMM_FLEET_ENV,
        allow_modelled=True,
    )
    dossier = dict(result.dossier)
    dossier["amdahl_ceiling"] = amdahl_ceiling(
        {
            "llm_prefill_decode": 310.0,
            "vector_retrieval_qdrant": 95.0,
            "reranker_cross_encoder": 65.0,
            "edge_npu_routing_and_gateway": 30.0,
        },
        optimized_component="llm_prefill_decode",
        optimized_speedup=2.0,
    )

    outputs = plot_frontier(dossier, tmp_path, prefix="qualcomm_edge_cloud")
    assert len(outputs) == 6
    cl_svg = outputs["cost_vs_latency_svg"].read_text(encoding="utf-8")
    assert "modelled: 4" in cl_svg
    assert "unscored: 2" in cl_svg
    assert "Amdahl ceiling:" in cl_svg


@pytest.mark.integration
def test_composite_enterprise_curves_and_hardware_generation_swap(tmp_path: Path) -> None:
    """Whole-enterprise composite curves across SME profiles + hardware generation swap + byte-stable SVG."""
    from paretoplanner.environments import load_environment
    from paretoplanner.planner.plot import plot_composite_curves
    from paretoplanner.simulate.composite import (
        simulate_enterprise_curve,
        swap_environment_hardware,
    )
    from paretoplanner.workload import WorkloadSpec

    wl = WorkloadSpec.from_yaml(RAG_WORKLOAD)
    sme1 = load_environment(REPO_ROOT / "examples" / "sme-profiles" / "sme-01-sota-disaggregated-edge-cloud.yaml")
    sme5 = load_environment(REPO_ROOT / "examples" / "sme-profiles" / "sme-05-agentic-multiturn-kv-tiered-rack.yaml")

    # Hardware generation swap: upgrade SME-01 cloud tier to Rubin CPX vs baseline B200+H100
    sme1_rubin = swap_environment_hardware(
        sme1,
        cloud_target="nvidia/rubin-cpx",
        name_suffix="-rubin-cpx",
    )

    curves = [
        simulate_enterprise_curve(wl, sme1, concurrencies=(1, 4, 16, 64, 128)),
        simulate_enterprise_curve(wl, sme1_rubin, concurrencies=(1, 4, 16, 64, 128)),
        simulate_enterprise_curve(wl, sme5, concurrencies=(1, 4, 16, 64, 128)),
    ]

    for curve in curves:
        assert len(curve.points) >= 4
        # Tokens/$ increases as concurrency amortizes fixed hourly TCO
        assert curve.points[-1].tokens_per_dollar_tco > curve.points[0].tokens_per_dollar_tco
        assert curve.amdahl_serial_floor_ms >= 0.0

    # Swapping to Rubin CPX changes the simulated throughput/TCO curve (no hardcoded replay)
    assert curves[1].points[-1].system_throughput_tok_s != curves[0].points[-1].system_throughput_tok_s

    out_a = plot_composite_curves(curves, tmp_path / "a")
    out_b = plot_composite_curves(curves, tmp_path / "b")
    assert out_a["composite_svg"].read_bytes() == out_b["composite_svg"].read_bytes()
    svg = out_a["composite_svg"].read_text(encoding="utf-8")
    assert "P90 Interactivity (tok/s/user)" in svg
    assert "Total Tokens per $1 TCO (M tok/$)" in svg
    assert "Better" in svg
