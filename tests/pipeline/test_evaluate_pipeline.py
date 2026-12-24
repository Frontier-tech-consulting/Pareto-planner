"""Tests for Spec 32 / S3.3 (ticket #9) — ``evaluate_pipeline()`` end-to-end facade.

Covers all 6 functional gates of Spec 32:
    * ``G-facade-contract`` — typed ``PipelineRequest`` / ``PipelineResult``, keyword & object forms.
    * ``G-facade-di`` — injected ``ExecutionPlane``, ``AdapterRegistry``, ``EvidenceStore``,
      and ``DataPipelinePort``.
    * ``G-facade-provenance-gate`` — ``allow_modelled=False`` returns ``recommendation=None``
      with a named refusal; measured beats modelled on duplicate IDs.
    * ``G-facade-permutations`` — (a) dlt→RAG→90-GPU rack, (b) S24 edge→L4 cloud,
      (c) M4 Max MLX offline.
    * ``G-facade-cli-parity`` — ``paretoplanner plan --render-targets`` matches
      ``evaluate_pipeline(render_targets=...)``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from paretoplanner.dataplane.spec import CorpusSpec, PipelineSpec
from paretoplanner.evidence import CloudOpexCost, Cost, EvidenceStore, Quality
from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    DLT_AVAILABLE,
    DataPipelineContext,
    DltPipelineAdapter,
    FrontierPointSummary,
    MockDataAdapter,
    PipelineBuilder,
    PipelineOperand,
    PipelineRequest,
    PipelineResult,
    TopologyError,
    evaluate_pipeline,
)
from paretoplanner.planner.cli import main as cli_main
from paretoplanner.planner.cli_support import ExitCode
from paretoplanner.planner.core import PlannerConstraints, amdahl_ceiling
from paretoplanner.ports import (
    AdapterRegistry,
    K8sClusterRenderer,
    TerraformClusterRenderer,
    default_registry,
)
from tests._helpers.paths import EXAMPLES_DIR
from tests._helpers.records import record_factory

pytestmark = pytest.mark.integration

RAG_WORKLOAD = EXAMPLES_DIR / "quickscale-rag.yaml"
RACK_90GPU = EXAMPLES_DIR / "rack-quickscale-90gpu.yaml"
FLEET_S24_L4 = EXAMPLES_DIR / "fleet-qualcomm-edge-cloud.yaml"
EDGE_MAC = EXAMPLES_DIR / "edge-mac-lite.yaml"


class _SpyExecutionPlane:
    """Custom ExecutionPlane verifying that evaluate_pipeline() routes work through DI."""

    name = "spy-plane"

    def __init__(self) -> None:
        self.calls: int = 0

    def execute(self, adapter: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        self.calls += 1
        return adapter()


class _CustomClusterPort:
    """Custom ClusterPort proving AdapterRegistry injection overrides default renderers."""

    name = "custom-cluster"

    def render(self, plan: dict[str, Any]) -> dict[str, str]:
        return {"custom.txt": f"workload={plan['workload']}"}


def _sample_rag_rows(count: int = 16) -> list[dict[str, Any]]:
    return [
        {"doc_id": f"d-{i}", "text": f"chunk {i} about RAG inference", "tokens": 256}
        for i in range(count)
    ]


# ------------------------------------------------------------------------------------------------
# G-facade-contract & G-facade-di
# ------------------------------------------------------------------------------------------------


def test_pipeline_request_and_result_typed_contract_with_di(tmp_path: Path) -> None:
    """G-facade-contract + G-facade-di: typed I/O and injected plane/registry/store/data."""
    plane = _SpyExecutionPlane()
    reg = default_registry()
    reg.register("cluster", "custom-cluster", _CustomClusterPort())
    store = EvidenceStore(tmp_path / "store.jsonl")

    req = PipelineRequest(
        workload=RAG_WORKLOAD,
        environment=FLEET_S24_L4,
        allow_modelled=True,
        plot_dir=tmp_path / "out",
        render_targets=("k8s", "terraform", "custom-cluster"),
        data_source=_sample_rag_rows(8),
        data_context=DataPipelineContext(
            pipeline_spec=PipelineSpec(table_name="rag_chunks", source_kind="iterable"),
        ),
    )
    res = evaluate_pipeline(
        req,
        execution_plane=plane,
        registry=reg,
        store=store,
        data_adapter=MockDataAdapter(extract_ms=10.0, normalize_ms=5.0, load_ms=15.0),
    )

    assert isinstance(res, PipelineResult)
    assert isinstance(res.recommendation, FrontierPointSummary)
    # 1 call for data_adapter + 1 call for environment simulation.
    assert plane.calls == 2
    assert res.workload == "quickscale-rag"
    assert res.environment == "fleet-qualcomm-edge-cloud"
    assert res.data_etl_amdahl is not None
    assert res.data_etl_amdahl.etl_total_ms == pytest.approx(30.0, abs=1e-4)
    assert res.pipeline_ir is not None
    assert res.pipeline_ir.dialect == "pipeline"
    assert res.pipeline_latency_breakdown is not None
    # Lossless JSON round-trip on the frozen PipelineResult contract.
    assert PipelineResult.model_validate_json(res.model_dump_json()) == res
    assert set(res.rendered_targets) == {"k8s", "terraform", "custom-cluster"}
    assert "kind: Deployment" in res.rendered_targets["k8s"]["deployment.yaml"]
    assert "terraform {" in res.rendered_targets["terraform"]["main.tf"]
    assert res.rendered_targets["custom-cluster"]["custom.txt"] == "workload=quickscale-rag"
    assert (tmp_path / "out" / "dossier.md").is_file()
    assert (tmp_path / "out" / "frontier.svg").is_file()
    assert (tmp_path / "out" / "k8s" / "deployment.yaml").is_file()
    assert (tmp_path / "out" / "terraform" / "main.tf").is_file()


def test_pipeline_request_rejects_invalid_inputs_strictly() -> None:
    """G-facade-contract: PipelineRequest enforces extra='forbid', valid layers, paths & targets."""
    with pytest.raises(ValidationError):
        PipelineRequest(workload="   ")
    with pytest.raises(ValidationError):
        PipelineRequest(workload=RAG_WORKLOAD, environment="   ")
    with pytest.raises(ValidationError):
        PipelineRequest(workload=RAG_WORKLOAD, evidence_store="  ")
    with pytest.raises(ValidationError):
        PipelineRequest(workload=RAG_WORKLOAD, plot_dir=" ")
    with pytest.raises(ValidationError):
        PipelineRequest(workload=RAG_WORKLOAD, layer="L99")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        PipelineRequest(workload=RAG_WORKLOAD, render_targets=("k8s", "k8s"))
    with pytest.raises(ValidationError):
        PipelineRequest(workload=RAG_WORKLOAD, render_targets=("",))
    with pytest.raises(ValidationError):
        PipelineRequest(workload=RAG_WORKLOAD, render_targets="k8s")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        PipelineRequest(workload=RAG_WORKLOAD, unknown_field=True)  # type: ignore[call-arg]


def test_evaluate_pipeline_invocation_guards() -> None:
    """Rejects missing workload, request+kwargs conflict, bare str targets, and missing data_source."""
    with pytest.raises(ValueError, match="requires either 'request' or 'workload'"):
        evaluate_pipeline()

    req = PipelineRequest(workload=RAG_WORKLOAD)
    with pytest.raises(ValueError, match="cannot pass both 'request' and request-field keyword"):
        evaluate_pipeline(req, allow_modelled=True)

    with pytest.raises(TypeError, match="not a bare string"):
        evaluate_pipeline(workload=RAG_WORKLOAD, render_targets="k8s")

    with pytest.raises(ValueError, match="data_source must be provided"):
        evaluate_pipeline(workload=RAG_WORKLOAD, data_adapter=MockDataAdapter())


def test_constraints_filter_out_points_exceeding_slo(tmp_path: Path) -> None:
    """Regression for review #1 (BLOCKER): PlannerConstraints must govern recommendation."""
    store = EvidenceStore(tmp_path / "slo.jsonl")
    fast_expensive = record_factory(
        record_id="fast-expensive",
        provenance=E.MEASURED,
        ttft_p95_ms=25.0,
    ).model_copy(
        update={
            "quality": Quality(eval_suite="gsm8k", score=0.95),
            "cost": Cost(
                model="cloud_opex",
                cloud_opex=CloudOpexCost(
                    usd_per_hour=4.0, usd_per_1m_tokens=9.5, price_table_version="test"
                ),
            ),
        }
    )
    slow_cheap = record_factory(
        record_id="slow-cheap",
        provenance=E.MEASURED,
        ttft_p95_ms=350.0,
    ).model_copy(
        update={
            "quality": Quality(eval_suite="gsm8k", score=0.90),
            "cost": Cost(
                model="cloud_opex",
                cloud_opex=CloudOpexCost(
                    usd_per_hour=0.8, usd_per_1m_tokens=0.4, price_table_version="test"
                ),
            ),
        }
    )
    store.append(fast_expensive)
    store.append(slow_cheap)

    # Unconstrained prefers slow-cheap (higher quality per dollar).
    res_unconstrained = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        evidence_store=tmp_path / "slo.jsonl",
        allow_modelled=False,
    )
    assert res_unconstrained.recommendation is not None
    assert res_unconstrained.recommendation.record_id == "slow-cheap"

    # Tight TTFT ceiling (< 100 ms) switches recommendation to fast-expensive.
    res_fast = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        evidence_store=tmp_path / "slo.jsonl",
        constraints=PlannerConstraints(ttft_p95_ms_max=100.0),
        allow_modelled=False,
    )
    assert res_fast.recommendation is not None
    assert res_fast.recommendation.record_id == "fast-expensive"


def test_duplicate_record_id_measured_beats_modelled(tmp_path: Path) -> None:
    """When stored measured and simulated modelled records share an ID, measured wins."""
    baseline = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        environment=FLEET_S24_L4,
        allow_modelled=True,
    )
    assert baseline.modelled_frontier
    target_id = baseline.modelled_frontier[0].record_id

    store = EvidenceStore(tmp_path / "override.jsonl")
    measured_override = record_factory(
        record_id=target_id,
        provenance=E.MEASURED,
        ttft_p95_ms=19.5,
    ).model_copy(update={"quality": Quality(eval_suite="gsm8k", score=0.96)})
    store.append(measured_override)

    res = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        environment=FLEET_S24_L4,
        evidence_store=tmp_path / "override.jsonl",
        allow_modelled=False,
    )
    assert res.recommendation is not None
    assert res.recommendation.record_id == target_id
    assert res.recommendation.provenance is E.MEASURED
    assert target_id not in {p.record_id for p in res.modelled_frontier}


def test_layer_filter_selects_matching_stored_records(tmp_path: Path) -> None:
    """PipelineRequest.layer filters EvidenceStore records identically to CLI --layer."""
    store = EvidenceStore(tmp_path / "layers.jsonl")
    l3 = record_factory(record_id="rec-l3", provenance=E.MEASURED, ttft_p95_ms=40.0).model_copy(
        update={"layer": "L3", "quality": Quality(eval_suite="gsm8k", score=0.91)}
    )
    l2 = record_factory(record_id="rec-l2", provenance=E.MEASURED, ttft_p95_ms=15.0).model_copy(
        update={"layer": "L2", "quality": Quality(eval_suite="gsm8k", score=0.95)}
    )
    store.append(l3)
    store.append(l2)

    res = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        evidence_store=tmp_path / "layers.jsonl",
        layer="L3",
        allow_modelled=False,
    )
    assert res.records_considered == 1
    assert res.recommendation is not None
    assert res.recommendation.record_id == "rec-l3"


def test_defective_pipeline_ir_is_refused(tmp_path: Path) -> None:
    """Spec 16 refusal propagates through evaluate_pipeline() before any artifact is written."""
    base_stage = PipelineBuilder("bad-ir").preprocess(provenance=E.MODELLED).build()[0]
    dangling = base_stage.model_copy(
        update={
            "operands": (PipelineOperand(producer_id="missing_stage", kind=base_stage.input_kind),)
        }
    )
    with pytest.raises(TopologyError):
        evaluate_pipeline(
            workload=RAG_WORKLOAD,
            environment=FLEET_S24_L4,
            allow_modelled=True,
            pipeline_ir=(dangling,),
            plot_dir=tmp_path / "should_not_exist",
        )
    assert not (tmp_path / "should_not_exist" / "dossier.md").exists()


# ------------------------------------------------------------------------------------------------
# G-facade-provenance-gate
# ------------------------------------------------------------------------------------------------


def test_allow_modelled_false_with_no_measured_rows_returns_none_with_reason(
    tmp_path: Path,
) -> None:
    """G-facade-provenance-gate: modelled-only pool is refused when allow_modelled=False."""
    res = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        environment=FLEET_S24_L4,
        evidence_store=tmp_path / "empty.jsonl",
        allow_modelled=False,
    )
    assert res.recommendation is None
    assert res.recommendation_reason is not None
    assert "allow_modelled" in res.recommendation_reason
    assert len(res.measured_frontier) == 0
    assert len(res.modelled_frontier) >= 1


def test_measured_evidence_wins_and_keeps_provenance_partitions_separate(tmp_path: Path) -> None:
    """G-facade-provenance-gate: measured record satisfies allow_modelled=False alongside sims."""
    store = EvidenceStore(tmp_path / "measured.jsonl")
    measured = record_factory(
        provenance=E.MEASURED,
        ttft_p95_ms=42.0,
    ).model_copy(update={"quality": Quality(eval_suite="gsm8k", score=0.92)})
    store.append(measured)

    res = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        environment=FLEET_S24_L4,
        evidence_store=tmp_path / "measured.jsonl",
        allow_modelled=False,
    )
    assert res.recommendation is not None
    assert res.recommendation.record_id == measured.id
    assert res.recommendation.provenance is E.MEASURED
    assert {p.provenance for p in res.measured_frontier} == {E.MEASURED}
    assert {p.provenance for p in res.modelled_frontier} == {E.MODELLED}


# ------------------------------------------------------------------------------------------------
# G-facade-permutations — the 3 ticket #9 permutations
# ------------------------------------------------------------------------------------------------


def test_permutation_a_dlt_rag_90gpu_rack(tmp_path: Path) -> None:
    """Permutation (a): dlt -> RAG -> 90-GPU rack with real dlt DuckDB (when [data] installed)."""
    if DLT_AVAILABLE:
        adapter: Any = DltPipelineAdapter()
        sink_kind = "duckdb"
        sink_ref = str(tmp_path / "rack90.duckdb")
    else:
        adapter = MockDataAdapter(extract_ms=15.0, normalize_ms=5.0, load_ms=20.0)
        sink_kind = "duckdb"
        sink_ref = ""

    ctx = DataPipelineContext(
        pipeline_spec=PipelineSpec(
            table_name="rack90_rag_chunks",
            source_kind="iterable",
            sink_kind=sink_kind,
            sink_ref=sink_ref,
            write_disposition="replace",
        ),
        corpus_spec=CorpusSpec(
            name="rack90-rag",
            rows_required=16,
            tokens_per_row=256,
            seq_len_tokens=4096,
            required_columns=("doc_id", "text", "tokens"),
        ),
        vcpu_count=4,
        cpu_usd_per_vcpu_hour=0.05,
        workdir=str(tmp_path / "dlt_work"),
    )
    res = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        environment=RACK_90GPU,
        evidence_store=tmp_path / "rack90_evidence.jsonl",
        allow_modelled=True,
        data_adapter=adapter,
        data_source=_sample_rag_rows(16),
        data_context=ctx,
    )
    assert res.recommendation is not None
    assert "measured_frontier" in res.dossier
    assert "modelled_frontier" in res.dossier
    assert len(res.modelled_frontier) >= 1
    assert res.data_etl_amdahl is not None
    assert res.data_etl_amdahl.etl_share_pct is not None
    assert 0.0 < res.data_etl_amdahl.etl_share_pct < 100.0
    assert res.data_etl_amdahl.infinite_accelerator_speedup_cap is not None
    assert res.data_etl_amdahl.infinite_accelerator_speedup_cap > 1.0


def test_permutation_b_s24_edge_to_l4_cloud(tmp_path: Path) -> None:
    """Permutation (b): S24/Snapdragon edge -> L4/H100 cloud with explicit Amdahl ceiling."""
    ceiling = amdahl_ceiling({"etl": 30.0, "wan": 55.0, "serving": 115.0}, "serving", 2.0)
    res = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        environment=FLEET_S24_L4,
        allow_modelled=True,
        amdahl=ceiling,
        plot_dir=tmp_path / "s24_l4",
        render_targets=("k8s", "terraform"),
    )
    assert res.recommendation is not None
    assert res.amdahl_ceiling is not None
    assert res.amdahl_ceiling["infinite_speedup_cap"] == pytest.approx(
        ceiling["infinite_speedup_cap"]
    )
    assert len(res.modelled_frontier) >= 1
    assert "measured_frontier" in res.dossier
    assert (tmp_path / "s24_l4" / "dossier.md").is_file()


def test_permutation_c_mac_offline_edge(tmp_path: Path) -> None:
    """Permutation (c): Apple Silicon offline edge evaluation (zero cloud dependency).

    Edge-only simulations honestly omit quality rather than inventing one, so the dossier
    surfaces both provenance partitions and names the missing axis without fabricating a winner.
    """
    res = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        environment=EDGE_MAC,
        allow_modelled=True,
        plot_dir=tmp_path / "mac_offline",
    )
    assert res.environment == "edge-mac-lite"
    assert res.dossier["records_considered"] >= 2
    assert "measured_frontier" in res.dossier
    assert "modelled_frontier" in res.dossier
    assert res.dossier["pipeline_ir"]["dialect"] == "pipeline"
    assert (tmp_path / "mac_offline" / "dossier.md").is_file()


# ------------------------------------------------------------------------------------------------
# G-facade-cli-parity
# ------------------------------------------------------------------------------------------------


def test_cli_plan_reproduces_facade_render_targets(tmp_path: Path) -> None:
    """G-facade-cli-parity: ``paretoplanner plan --render-targets`` matches ``evaluate_pipeline``."""
    facade_dir = tmp_path / "facade"
    cli_dir = tmp_path / "cli"
    cli_dossier = cli_dir / "dossier.json"
    evidence_file = tmp_path / "empty.jsonl"
    evidence_file.write_text("", encoding="utf-8")

    facade_res = evaluate_pipeline(
        workload=RAG_WORKLOAD,
        environment=FLEET_S24_L4,
        evidence_store=evidence_file,
        allow_modelled=True,
        plot_dir=facade_dir,
        render_targets=("k8s", "terraform"),
    )

    rc = cli_main(
        [
            "plan",
            "--workload",
            str(RAG_WORKLOAD),
            "--environment",
            str(FLEET_S24_L4),
            "--evidence",
            str(evidence_file),
            "--allow-modelled",
            "--out",
            str(cli_dossier),
            "--render-targets",
            "k8s",
            "terraform",
            "--render-dir",
            str(cli_dir),
        ]
    )
    assert rc == 0
    cli_doc = json.loads(cli_dossier.read_text(encoding="utf-8"))
    assert len(cli_doc["modelled_frontier"]) == len(facade_res.modelled_frontier)
    assert facade_res.recommendation is not None
    assert cli_doc["workload"] == facade_res.workload
    assert cli_doc["recommendation"]["record_id"] == facade_res.recommendation.record_id
    assert cli_doc["recommendation"]["cost_usd_per_1m"] == (
        facade_res.recommendation.cost_usd_per_1m
    )
    # Exact byte-for-byte manifest parity between CLI and facade.
    assert (cli_dir / "k8s" / "deployment.yaml").read_text(encoding="utf-8") == (
        facade_res.rendered_targets["k8s"]["deployment.yaml"]
    )
    assert (cli_dir / "terraform" / "main.tf").read_text(encoding="utf-8") == (
        facade_res.rendered_targets["terraform"]["main.tf"]
    )


def test_cli_unknown_render_target_returns_usage_error(tmp_path: Path) -> None:
    """Review #10: unknown CLI --render-targets returns ExitCode.USAGE instead of KeyError."""
    evidence_file = tmp_path / "empty.jsonl"
    evidence_file.write_text("", encoding="utf-8")
    rc = cli_main(
        [
            "plan",
            "--workload",
            str(RAG_WORKLOAD),
            "--environment",
            str(FLEET_S24_L4),
            "--evidence",
            str(evidence_file),
            "--allow-modelled",
            "--render-targets",
            "nonexistent-orchestrator",
        ]
    )
    assert rc == int(ExitCode.USAGE)


def test_cluster_renderers_sanitize_k8s_names_and_escape_hcl() -> None:
    """Review #7: K8s names are valid RFC-1123 and Terraform HCL string literals are escaped."""
    tricky_plan = {
        "workload": 'My_Workload/With "Quotes" & Spaces',
        "environment": 'env\\with"quotes',
        "recommendation": {"record_id": "REC_01", "provenance": "measured"},
    }
    k8s_yaml = K8sClusterRenderer().render(tricky_plan)["deployment.yaml"]
    assert "name: paretoplanner-my-workload-with-quotes-spaces" in k8s_yaml

    tf_hcl = TerraformClusterRenderer().render(tricky_plan)["main.tf"]
    assert r'pareto_workload    = "My_Workload/With \"Quotes\" & Spaces"' in tf_hcl
    assert r'pareto_environment = "env\\with\"quotes"' in tf_hcl


def test_unregistered_render_target_fails_closed() -> None:
    """Requesting an unknown ClusterPort target raises KeyError from AdapterRegistry."""
    with pytest.raises(KeyError, match="no adapter"):
        evaluate_pipeline(
            workload=RAG_WORKLOAD,
            environment=EDGE_MAC,
            allow_modelled=True,
            render_targets=("unknown-orchestrator",),
            registry=AdapterRegistry(),
        )
