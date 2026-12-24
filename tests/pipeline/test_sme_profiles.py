"""Gate ``G-facade-sme-profiles`` (Spec 32) — end-to-end validation of the 5 SME YAML profiles.

Every profile in ``examples/sme-profiles/`` uses verifiable NVIDIA GPU families (B200, H100-SXM,
A100-40GB, L4) and/or Qualcomm Snapdragon permutations (8 Gen 3, 8 Gen 2) grounded in published
foundational-lab and production engineering literature (see ``specs/32-evaluate-pipeline-facade/SPEC.md``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from paretoplanner.pipeline import PipelineResult, evaluate_pipeline
from tests._helpers.paths import EXAMPLES_DIR

pytestmark = pytest.mark.integration

SME_DIR = EXAMPLES_DIR / "sme-profiles"
RAG_WORKLOAD = EXAMPLES_DIR / "quickscale-rag.yaml"

SME_PROFILES = (
    "sme-01-sota-disaggregated-edge-cloud.yaml",
    "sme-02-cost-optimized-midtier-fp8.yaml",
    "sme-03-sovereign-eu-regulated-hybrid.yaml",
    "sme-04-offline-edge-first-field-ops.yaml",
    "sme-05-agentic-multiturn-kv-tiered-rack.yaml",
)


@pytest.mark.parametrize("profile_name", SME_PROFILES)
def test_sme_profile_evaluates_end_to_end_through_facade(
    profile_name: str, tmp_path: Path
) -> None:
    """Each SME YAML profile loads, simulates, verifies MLIR pipeline IR, and renders artifacts."""
    profile_path = SME_DIR / profile_name
    assert profile_path.is_file(), f"missing SME profile: {profile_path}"

    res = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        environment=profile_path,
        allow_modelled=True,
        plot_dir=tmp_path / profile_path.stem,
        render_targets=("k8s", "terraform"),
    )
    assert isinstance(res, PipelineResult)
    assert res.records_considered >= 2
    assert res.pipeline_ir is not None
    assert res.pipeline_ir.dialect == "pipeline"
    assert (tmp_path / profile_path.stem / "dossier.md").is_file()
    if profile_name != "sme-04-offline-edge-first-field-ops.yaml":
        # Hybrid and rack profiles carry all 3 Pareto axes and produce a frontier winner + SVG.
        assert res.recommendation is not None
        assert len(res.modelled_frontier) >= 1
        assert (tmp_path / profile_path.stem / "frontier.svg").is_file()
    else:
        # Pure-edge simulation honestly leaves quality unscored rather than inventing one.
        assert res.records_excluded
    assert "kind: Deployment" in res.rendered_targets["k8s"]["deployment.yaml"]
    assert "terraform {" in res.rendered_targets["terraform"]["main.tf"]
