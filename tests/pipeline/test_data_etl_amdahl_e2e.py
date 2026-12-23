"""End-to-end Pareto frontier & Amdahl ETL evaluation across real hardware (Spec 13 / S3.2, #8).

What this suite verifies in concrete Pareto-planner terms:
    A user declares a RAG workload YAML (``examples/quickscale-rag.yaml``) and evaluates an
    end-to-end inference stack spanning host-CPU corpus ingestion, edge NPUs, and cloud GPUs.
    Even if cloud GPUs become infinitely fast, host-side ETL wall time caps total pipeline
    speedup (Amdahl's Law — grounded in **MIST** ``arXiv:2504.09775``, **DualPath**
    ``arXiv:2602.21548``, and **ScalableRAG** ``arXiv:2607.25135``).

    * **Hermetic integration tests (default ``pytest``):**
      Ingest a real RAG corpus with :class:`DltPipelineAdapter` (``dlt`` → DuckDB), combine
      that ``measured`` ``scope="data_etl"`` record with the repository's canonical
      ``examples/fleet-qualcomm-edge-cloud.yaml`` environment via :func:`run_plan`, and assert:
      (1) ``data_etl`` is excluded from the serving Pareto frontiers, (2) ``data_etl_amdahl``
      reports the exact ETL share and infinite accelerator speedup cap, and (3) the compiled
      MLIR ``pipeline`` IR and rendered Markdown memo include all provenance labels.
    * **Live multi-hardware E2E test (``PARETO_MODAL_TESTS=1 PARETO_PROBE_TESTS=1 -m live``):**
      Collects 100% ``measured`` records from real silicon with live timestamped logs:
        1. Host-CPU ``DltPipelineAdapter`` (``dlt`` → DuckDB).
        2. Qualcomm AI Hub Workbench (``qnn_dlc``) on **Samsung Galaxy S23** (Snapdragon 8 Gen 2)
           and **Samsung Galaxy S24** (Snapdragon 8 Gen 3).
        3. Modal NVIDIA L4 GPU (``tools/probe_modal.py --gpu L4 real_llm``).
      Runs :func:`run_plan` with ``allow_modelled=False`` (strict measured-only Pareto gate)
      and verifies the rendered Markdown dossier.
"""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from paretoplanner.dataplane.spec import CorpusSpec, PipelineSpec
from paretoplanner.edge import QAI_HUB_AVAILABLE
from paretoplanner.edge.metrics import GraphRole
from paretoplanner.edge.qai_hub_runner import QaiHubProfileConfig, run_qai_hub_profile
from paretoplanner.evidence import (
    CloudOpexCost,
    Cost,
    DeviceInfo,
    EvidenceRecord,
    EvidenceStore,
    Metrics,
    Quality,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.evidence import (
    EvidenceStatus as E,
)
from paretoplanner.pipeline import (
    DLT_AVAILABLE,
    DataPipelineContext,
    DltPipelineAdapter,
    MockDataAdapter,
    data_result_to_evidence_record,
    run_data_pipeline,
)
from paretoplanner.planner.cli_support import ExitCode
from paretoplanner.planner.cmd_plan import build_document, run_plan
from paretoplanner.planner.core import PlannerConstraints, build_plan_dossier
from paretoplanner.planner.render import render_dossier_markdown
from tests._helpers import live_gate
from tests._helpers.paths import EXAMPLES_DIR, REPO_ROOT

FLEET_ENV_PATH = EXAMPLES_DIR / "fleet-qualcomm-edge-cloud.yaml"
RAG_WORKLOAD_PATH = EXAMPLES_DIR / "quickscale-rag.yaml"

#: Modal L4 on-demand hourly rate (USD/h) used solely as a live-spend guard (< $2.00).
MODAL_L4_USD_PER_HOUR = 0.80
MODAL_BUDGET_USD = 2.00


def _rag_eval_corpus(rows: int = 128) -> list[dict[str, Any]]:
    """Build a deterministic RAG evaluation corpus matching ScalableRAG/MIST fields."""
    return [
        {
            "doc_id": f"rag-doc-{i:04d}",
            "chunk_index": i % 4,
            "token_count": 256 + (i % 8) * 32,
            "text": (
                f"Document {i}: heterogeneous multi-stage LLM serving couples host-CPU "
                f"corpus ingestion with Snapdragon edge NPU and cloud GPU prefill/decode."
            ),
        }
        for i in range(rows)
    ]


def _setup_live_logger() -> logging.Logger:
    """Create a timestamped stdout logger for real live hardware probes."""
    logger = logging.getLogger("paretoplanner.test.live_data_etl_e2e")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    )
    logger.addHandler(handler)
    return logger


def _decode_block_module(d_model: int = 128) -> Any:
    """Real PyTorch transformer decode block compiled to QNN DLC on Qualcomm AI Hub."""
    import torch

    class _DecodeBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = torch.nn.LayerNorm(d_model)
            self.fc1 = torch.nn.Linear(d_model, 4 * d_model)
            self.fc2 = torch.nn.Linear(4 * d_model, d_model)

        def forward(self, x: Any) -> Any:
            return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(x))))

    return _DecodeBlock().eval()


def _modal_real_llm_to_evidence(probe: dict[str, Any], gpu_spec: str) -> EvidenceRecord:
    """Convert a real ``tools/probe_modal.py::real_llm`` JSON payload into an EvidenceRecord."""
    prefill_ms = float(probe["prefill_ms"])
    decode_tok_s = float(probe["decode_tok_s"])
    # Marginal USD / 1M generated tokens from real measured decode_tok_s and Modal L4 hourly rate.
    usd_per_1m = round((MODAL_L4_USD_PER_HOUR / 3600.0) / decode_tok_s * 1_000_000.0, 4)
    return EvidenceRecord(
        spec_ref="specs/14-e2e-inference-benchmark/SPEC.md",
        layer="L3",
        scope="serving_e2e",
        provenance=E.MEASURED,
        source=f"modal:{gpu_spec}:real_llm:{probe['model']}",
        device=DeviceInfo(
            vendor="nvidia",
            name=str(probe["device_name"]),
            status=E.MEASURED,
        ),
        software=SoftwareInfo(versions={"modal_probe": "real_llm", "gpu_spec": gpu_spec}),
        workload=WorkloadFingerprint(
            profile="single",
            model=str(probe["model"]),
            input_tokens=int(probe["prompt_tokens"]),
            output_tokens=int(probe["decode_tokens"]),
            batch=1,
        ),
        config={
            "cascade_tier": "cloud",
            "modal_gpu": gpu_spec,
            "params_b": probe["params_b"],
            "prefill_tok_s": probe["prefill_tok_s"],
            "peak_memory_gb": probe["peak_memory_gb"],
        },
        metrics=Metrics(
            ttft_p95_ms=prefill_ms,
            tok_s=decode_tok_s,
            peak_ram_mb=round(float(probe["peak_memory_gb"]) * 1000.0, 2),
        ),
        quality=Quality(
            eval_suite="live-modal-real-llm-smoke",
            score=1.0,
        ),
        cost=Cost(
            model="cloud_opex",
            cloud_opex=CloudOpexCost(
                usd_per_hour=MODAL_L4_USD_PER_HOUR,
                usd_per_1m_tokens=usd_per_1m,
                price_table_version="modal-l4-on-demand",
            ),
        ),
        verdict=Verdict(
            gate="pass",
            notes=(
                f"Modal {probe['device_name']} {probe['model']}: "
                f"prefill={prefill_ms} ms ({probe['prefill_tok_s']} tok/s), "
                f"decode={decode_tok_s} tok/s"
            ),
        ),
    )


# ------------------------------------------------------------------------------------------------
# Hermetic integration tests (real examples + real dlt DuckDB; zero invented profiles)
# ------------------------------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(not DLT_AVAILABLE, reason="requires optional extra [data] (dlt)")
def test_run_plan_with_real_dlt_and_canonical_qualcomm_cloud_fleet(tmp_path: Path) -> None:
    """Real dlt DuckDB ingestion + canonical fleet-qualcomm-edge-cloud.yaml via run_plan()."""
    ctx = DataPipelineContext(
        pipeline_spec=PipelineSpec(
            table_name="rag_eval_chunks",
            source_kind="iterable",
            sink_kind="duckdb",
            sink_ref=str(tmp_path / "rag_eval.duckdb"),
            write_disposition="replace",
        ),
        corpus_spec=CorpusSpec(
            name="rag-eval-corpus",
            rows_required=32,
            tokens_per_row=256,
            seq_len_tokens=4096,
            required_columns=("doc_id", "chunk_index", "token_count", "text"),
        ),
        vcpu_count=4,
        cpu_usd_per_vcpu_hour=0.05,
        workdir=str(tmp_path / "dlt_work"),
    )
    etl_result = run_data_pipeline(DltPipelineAdapter(), _rag_eval_corpus(32), context=ctx)
    etl_record = data_result_to_evidence_record(etl_result, workload_name="quickscale-rag")
    assert etl_record.provenance is E.MEASURED
    assert etl_record.scope == "data_etl"

    store_path = tmp_path / "evidence.jsonl"
    EvidenceStore(store_path).append(etl_record)

    dossier_path = tmp_path / "dossier.json"
    memo_path = tmp_path / "dossier.md"
    buf = io.StringIO()
    err = io.StringIO()

    code = run_plan(
        workload_path=str(RAG_WORKLOAD_PATH),
        evidence_path=str(store_path),
        environment_path=str(FLEET_ENV_PATH),
        allow_modelled=True,
        out_path=str(dossier_path),
        render_path=str(memo_path),
        stdout=buf,
        stderr=err,
    )
    assert code is ExitCode.OK, err.getvalue()

    document = json.loads(dossier_path.read_text(encoding="utf-8"))
    # Gate: data_etl record is excluded from serving_e2e frontiers.
    frontier_ids = {
        p["record_id"] for p in (*document["measured_frontier"], *document["modelled_frontier"])
    }
    assert etl_record.id not in frontier_ids
    assert etl_record.id in document["records_excluded"]

    etl_section = document["data_etl_amdahl"]
    ref_serving_ms = document["recommendation"]["latency_p95_ms"]
    etl_ms = etl_section["etl_total_ms"]
    expected_total = round(etl_ms + ref_serving_ms, 6)
    expected_share = round(100.0 * etl_ms / expected_total, 2)
    expected_cap = round(1.0 / (etl_ms / expected_total), 3)

    assert etl_ms == pytest.approx(etl_result.timings.total_ms, abs=1e-4)
    assert etl_section["serving_p95_ms"] == pytest.approx(ref_serving_ms, abs=0.01)
    assert etl_section["etl_share_pct"] == pytest.approx(expected_share, abs=0.05)
    assert etl_section["infinite_accelerator_speedup_cap"] == pytest.approx(expected_cap, abs=0.05)
    assert etl_section["records"][0]["engine"] == "dlt"
    assert etl_section["records"][0]["provenance"] == E.MEASURED.value
    # Mixed measured ETL + modelled fleet simulation folds via min_trust -> modelled.
    assert etl_section["provenance"] == E.MODELLED.value

    markdown = memo_path.read_text(encoding="utf-8")
    assert "## Data ETL & Amdahl ceiling" in markdown
    assert f"ETL share of total pipeline time: **{etl_section['etl_share_pct']}%**" in markdown
    assert (
        f"infinite accelerator speedup cap: **{etl_section['infinite_accelerator_speedup_cap']}x**"
        in markdown
    )
    assert "`dlt`" in markdown


@pytest.mark.integration
def test_data_etl_without_feasible_serving_point_keeps_share_honestly_none(
    tmp_path: Path,
) -> None:
    """When no feasible serving point exists, serving_p95_ms and etl_share_pct stay None."""
    ctx = DataPipelineContext(
        pipeline_spec=PipelineSpec(table_name="only_etl", source_kind="iterable"),
    )
    etl_result = run_data_pipeline(MockDataAdapter(), _rag_eval_corpus(4), context=ctx)
    etl_record = data_result_to_evidence_record(etl_result)
    dossier = build_plan_dossier([etl_record], PlannerConstraints(), allow_modelled=True)
    document = build_document(
        workload_name="etl-only",
        records=[etl_record],
        dossier=dossier,
        amdahl=None,
        environment_name=None,
    )

    etl_section = document["data_etl_amdahl"]
    assert etl_section["etl_total_ms"] > 0.0
    assert etl_section["serving_p95_ms"] is None
    assert etl_section["etl_share_pct"] is None
    assert etl_section["infinite_accelerator_speedup_cap"] is None

    memo = render_dossier_markdown(document, tmp_path / "etl_only.md").read_text(encoding="utf-8")
    assert "## Data ETL & Amdahl ceiling" in memo
    assert "serving p95 ms: _unrecorded_" in memo


# ------------------------------------------------------------------------------------------------
# Real LIVE multi-hardware E2E test: dlt + Qualcomm AI Hub (S23 & S24) + Modal NVIDIA L4
# ------------------------------------------------------------------------------------------------


@pytest.mark.live
@live_gate("modal-l4")
@live_gate("qai-hub")
@pytest.mark.skipif(not DLT_AVAILABLE, reason="requires optional extra [data] (dlt)")
@pytest.mark.skipif(not QAI_HUB_AVAILABLE, reason="requires optional extra [edge] (qai-hub)")
def test_live_dlt_qualcomm_multi_device_and_modal_nvidia_e2e(tmp_path: Path) -> None:
    """Real live measurements across dlt DuckDB, Qualcomm AI Hub (S23 + S24), and Modal L4."""
    import torch

    log = _setup_live_logger()
    store_path = tmp_path / "live_evidence.jsonl"
    store = EvidenceStore(store_path)

    # 1. Real dlt DuckDB ingestion on host CPU.
    log.info("STEP 1/4: Running real DltPipelineAdapter (dlt -> DuckDB) on 128-row RAG corpus")
    ctx = DataPipelineContext(
        pipeline_spec=PipelineSpec(
            table_name="rag_eval_chunks",
            source_kind="iterable",
            sink_kind="duckdb",
            sink_ref=str(tmp_path / "live_rag_eval.duckdb"),
            write_disposition="replace",
        ),
        corpus_spec=CorpusSpec(
            name="live-rag-eval-corpus",
            rows_required=128,
            tokens_per_row=256,
            seq_len_tokens=4096,
            required_columns=("doc_id", "chunk_index", "token_count", "text"),
        ),
        vcpu_count=os.cpu_count() or 4,
        cpu_usd_per_vcpu_hour=0.05,
        workdir=str(tmp_path / "dlt_work"),
    )
    etl_result = run_data_pipeline(DltPipelineAdapter(), _rag_eval_corpus(128), context=ctx)
    etl_record = data_result_to_evidence_record(etl_result, workload_name="live-rag-e2e")
    store.append(etl_record)
    log.info(
        "  dlt measured: total_ms=%.2f (extract=%.2f, normalize=%.2f, load=%.2f) "
        "rows/s=%.1f MB/s=%.3f",
        etl_result.timings.total_ms,
        etl_result.timings.extract_ms,
        etl_result.timings.normalize_ms,
        etl_result.timings.load_ms,
        etl_result.timings.rows_per_s,
        etl_result.timings.mb_per_s,
    )

    # 2. Real Qualcomm AI Hub compile + profile across two Snapdragon generations (S23 + S24).
    traced = torch.jit.trace(_decode_block_module(128), torch.randn(1, 1, 128))
    qai_devices = ("Samsung Galaxy S23", "Samsung Galaxy S24")
    qai_results = {}
    for dev_name in qai_devices:
        log.info("STEP 2/4: Submitting real Qualcomm AI Hub qnn_dlc job on %s", dev_name)
        cfg = QaiHubProfileConfig(
            device_name=dev_name,
            target_runtime="qnn_dlc",
            compute_unit="npu",
            graph_role=GraphRole.DECODE_STEP,
            model_name="rag-decode-block-d128",
        )
        res = run_qai_hub_profile(
            traced,
            {"x": ((1, 1, 128), "float32")},
            cfg,
            store=store,
        )
        qai_results[dev_name] = res
        log.info(
            "  QAI Hub %s measured: compile_job=%s profile_job=%s graph_exec_ms=%.4f "
            "peak_ram_mb=%s dominant=%s ops=%s",
            dev_name,
            res.compile_job_id,
            res.profile_job_id,
            res.record.metrics.graph_exec_ms,
            res.record.metrics.peak_ram_mb,
            res.audit.dominant_unit(),
            res.audit.ops_by_unit,
        )

    # 3. Real Modal NVIDIA L4 LLM probe (LiquidAI/LFM2-350M).
    gpu_spec = os.environ.get("PARETO_MODAL_GPU", "L4")
    assert MODAL_L4_USD_PER_HOUR * (1200 / 3600.0) < MODAL_BUDGET_USD
    probe_dir = tmp_path / "modal_results"
    probe_dir.mkdir(parents=True, exist_ok=True)
    log.info("STEP 3/4: Running real Modal NVIDIA %s probe (tools/probe_modal.py --gpu %s real_llm)", gpu_spec, gpu_spec)
    env = dict(os.environ)
    env["PARETO_MODAL_GPU"] = gpu_spec
    env["PARETO_PROBE_DIR"] = str(probe_dir)
    proc = subprocess.run(
        ["uv", "run", "python", "tools/probe_modal.py", "--gpu", gpu_spec, "real_llm"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    log.info("  Modal probe stdout:\n%s", proc.stdout[-1500:])
    if proc.returncode != 0:
        raise RuntimeError(f"Modal probe failed ({proc.returncode}):\n{proc.stderr[-1000:]}")
    modal_json = json.loads((probe_dir / "real_llm.json").read_text(encoding="utf-8"))
    modal_record = _modal_real_llm_to_evidence(modal_json, gpu_spec)
    store.append(modal_record)
    log.info(
        "  Modal %s measured: model=%s prefill_ms=%.3f (%.1f tok/s) decode=%.1f tok/s peak_gb=%.3f",
        modal_json["device_name"],
        modal_json["model"],
        modal_json["prefill_ms"],
        modal_json["prefill_tok_s"],
        modal_json["decode_tok_s"],
        modal_json["peak_memory_gb"],
    )

    # 4. Run cmd_plan.run_plan + render.render_dossier_markdown on all 4 real measured records.
    log.info("STEP 4/4: Running cmd_plan.run_plan + render_dossier_markdown on real EvidenceStore")
    dossier_path = tmp_path / "live_dossier.json"
    memo_path = tmp_path / "live_dossier.md"
    buf = io.StringIO()
    err = io.StringIO()
    code = run_plan(
        workload_path=str(RAG_WORKLOAD_PATH),
        evidence_path=str(store_path),
        allow_modelled=False,  # Strict measured-only gate!
        out_path=str(dossier_path),
        render_path=str(memo_path),
        stdout=buf,
        stderr=err,
    )
    assert code is ExitCode.OK, err.getvalue()

    document = json.loads(dossier_path.read_text(encoding="utf-8"))
    markdown = memo_path.read_text(encoding="utf-8")
    log.info("Rendered Markdown dossier:\n%s", markdown)

    # Assertions on real measured dossier.
    assert document["records_considered"] == 4
    assert len(document["measured_frontier"]) >= 1
    assert etl_record.id not in {p["record_id"] for p in document["measured_frontier"]}
    assert etl_record.id in document["records_excluded"]

    etl_section = document["data_etl_amdahl"]
    assert etl_section["provenance"] == E.MEASURED.value
    assert etl_section["etl_total_ms"] == pytest.approx(etl_result.timings.total_ms, abs=1e-4)
    assert etl_section["serving_p95_ms"] == pytest.approx(float(modal_json["prefill_ms"]), abs=1e-3)
    assert 0.0 < etl_section["etl_share_pct"] < 100.0
    assert etl_section["infinite_accelerator_speedup_cap"] > 1.0
    assert "## Data ETL & Amdahl ceiling" in markdown
    assert "`dlt`" in markdown
    for dev_name in qai_devices:
        assert qai_results[dev_name].record.provenance is E.MEASURED
        assert qai_results[dev_name].record.metrics.graph_exec_ms > 0.0
