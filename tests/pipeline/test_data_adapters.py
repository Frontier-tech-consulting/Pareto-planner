"""Tests for ``DataPipelinePort``, ``DltPipelineAdapter``, ``MockDataAdapter``, and ``scope='data_etl'`` — S3.2 / #8."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from paretoplanner.dataplane.spec import CorpusSpec, PipelineSpec
from paretoplanner.evidence import CloudOpexCost, Cost, Quality
from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    DataPipelineContext,
    DataPipelineExtraError,
    DataPipelineNotEngagedError,
    DataPipelinePort,
    DataPipelineRunResult,
    DataStageTimings,
    DltPipelineAdapter,
    MockDataAdapter,
    data_result_to_evidence_record,
    reason_of,
    run_data_pipeline,
)
from paretoplanner.pipeline import data_adapters as da
from paretoplanner.planner.core import build_plan_dossier, compute_frontier, excluded_records
from paretoplanner.ports import DataPipelinePort as PortsDataPipelinePort
from tests._helpers.records import record_factory

pytestmark = pytest.mark.contract


def test_mock_data_adapter_timings_and_evidence_record_hand_arithmetic() -> None:
    """MockDataAdapter converts phase ms accurately and emits L1 scope='data_etl' modelled records."""
    adapter = MockDataAdapter(extract_ms=10.0, normalize_ms=20.0, load_ms=30.0, overhead_ms=40.0)
    assert isinstance(adapter, DataPipelinePort)
    assert DataPipelinePort is PortsDataPipelinePort

    ctx = DataPipelineContext(
        pipeline_spec=PipelineSpec(table_name="rag_chunks", source_kind="iterable"),
        corpus_spec=CorpusSpec(
            name="rag-v1",
            rows_required=2,
            tokens_per_row=128,
            seq_len_tokens=1024,
            required_columns=("doc_id", "text"),
        ),
        data_format="parquet",
        normalizer_bypass=False,
        vcpu_count=2,
        cpu_usd_per_vcpu_hour=0.20,
    )
    result = run_data_pipeline(
        adapter,
        [{"doc_id": "1", "text": "alpha"}, {"doc_id": "2", "text": "beta"}],
        context=ctx,
    )
    # Hand arithmetic: total_ms = 10 + 20 + 30 + 40 = 100.0 ms = 0.1 s -> 2 / 0.1 = 20.0 rows/s
    assert result.timings.total_ms == pytest.approx(100.0)
    assert result.timings.rows_per_s == pytest.approx(20.0)
    assert result.timings.provenance is E.MODELLED
    assert result.corpus_satisfied is True
    assert result.corpus_coverage_ratio == pytest.approx(1.0)
    assert DataPipelineRunResult.model_validate_json(result.model_dump_json()) == result

    rec = data_result_to_evidence_record(result, workload_name="rag-v1")
    assert rec.layer == "L1"
    assert rec.scope == "data_etl"
    assert rec.provenance is E.MODELLED
    assert rec.config["data_etl"]["total_ms"] == pytest.approx(100.0)


def test_data_etl_record_is_excluded_from_serving_e2e_frontiers() -> None:
    """Even with all 3 Pareto axes populated, scope='data_etl' never enters serving_e2e frontiers."""
    serving_rec = record_factory(provenance=E.MEASURED, ttft_p95_ms=50.0).model_copy(
        update={
            "source": "probe:l4",
            "quality": Quality(eval_suite="mmlu", score=0.95),
            "cost": Cost(
                model="cloud_opex",
                cloud_opex=CloudOpexCost(
                    usd_per_hour=0.8, usd_per_1m_tokens=2.0, price_table_version="v1"
                ),
            ),
        }
    )
    etl_result = run_data_pipeline(
        MockDataAdapter(),
        [{"doc_id": "1", "text": "alpha"}],
    )
    etl_rec = data_result_to_evidence_record(etl_result)
    etl_with_axes = serving_rec.model_copy(
        update={
            "id": "etl-cheapest",
            "layer": "L1",
            "scope": "data_etl",
            "provenance": E.MEASURED,
            "source": "dlt:duckdb:1",
            "quality": Quality(eval_suite="etl-check", score=1.0),
            "cost": Cost(
                model="cloud_opex",
                cloud_opex=CloudOpexCost(
                    usd_per_hour=0.1, usd_per_1m_tokens=0.01, price_table_version="v1"
                ),
            ),
            "metrics": serving_rec.metrics.model_copy(update={"ttft_p95_ms": 1.0}),
            "config": dict(etl_rec.config),
        }
    )

    frontier, dominated = compute_frontier([serving_rec, etl_with_axes])
    assert [p.record_id for p in frontier] == [serving_rec.id]
    assert dominated == []
    assert "excluded scope: data_etl" in excluded_records([serving_rec, etl_with_axes])[etl_with_axes.id]

    dossier = build_plan_dossier([serving_rec, etl_with_axes], workload_name="rag")
    assert [p.record_id for p in dossier.measured_frontier] == [serving_rec.id]
    assert dossier.recommendation is not None and dossier.recommendation.record_id == serving_rec.id


def test_dlt_pipeline_adapter_fails_cleanly_on_bare_install(monkeypatch: pytest.MonkeyPatch) -> None:
    """When dlt is absent, importing data_adapters works and DltPipelineAdapter raises missing_extra."""
    monkeypatch.setattr(da, "_dlt_version", lambda: None)
    assert DltPipelineAdapter.available() is False
    with pytest.raises(DataPipelineExtraError) as exc:
        DltPipelineAdapter()
    assert exc.value.reason == "missing_extra"
    assert exc.value.extra == "data"
    assert "[data]" in str(exc.value)


@pytest.mark.integration
@pytest.mark.requires("dlt", "duckdb")
def test_dlt_pipeline_adapter_runs_real_extract_normalize_load_to_duckdb(tmp_path: Path) -> None:
    """Real dlt 1.33.0 extract->normalize->load emits L1 scope='data_etl' measured EvidenceRecord."""
    adapter = DltPipelineAdapter()
    assert isinstance(adapter, DataPipelinePort)

    ctx = DataPipelineContext(
        pipeline_spec=PipelineSpec(
            engine="dlt",
            source_kind="iterable",
            sink_kind="duckdb",
            sink_ref=str(tmp_path / "corpus.duckdb"),
            table_name="rag_docs",
            write_disposition="replace",
        ),
        corpus_spec=CorpusSpec(
            name="rag-docs",
            rows_required=3,
            tokens_per_row=64,
            seq_len_tokens=512,
            required_columns=("doc_id", "text"),
        ),
        vcpu_count=2,
        cpu_usd_per_vcpu_hour=0.15,
        workdir=str(tmp_path),
    )
    rows = [
        {"doc_id": "d1", "text": "heterogeneous inference pipeline"},
        {"doc_id": "d2", "text": "dlt extract normalize load"},
        {"doc_id": "d3", "text": "amdahl ceiling host cpu"},
    ]
    result = run_data_pipeline(adapter, rows, context=ctx)
    assert result.loaded.rows_loaded == 3
    assert result.loaded.bytes_loaded > 0
    assert result.loaded.failed_jobs == 0
    assert result.timings.provenance is E.MEASURED
    assert result.timings.total_ms >= (
        result.timings.extract_ms + result.timings.normalize_ms + result.timings.load_ms - 1e-6
    )
    assert result.timings.rows_per_s > 0.0
    assert result.timings.mb_per_s > 0.0
    assert result.corpus_satisfied is True

    rec = data_result_to_evidence_record(result, workload_name="rag-docs")
    assert rec.layer == "L1"
    assert rec.scope == "data_etl"
    assert rec.provenance is E.MEASURED
    assert rec.source.startswith("dlt:")


def test_run_data_pipeline_fails_closed_on_zero_rows_and_unlabelled_timings() -> None:
    """Zero rows fails with DataPipelineNotEngagedError; unverified timings fail validation."""
    with pytest.raises(DataPipelineNotEngagedError) as exc_empty:
        run_data_pipeline(MockDataAdapter(), [])
    assert exc_empty.value.reason == "no_rows_loaded"

    with pytest.raises(ValidationError) as exc_unlabelled:
        DataStageTimings(
            extract_ms=1.0,
            normalize_ms=1.0,
            load_ms=1.0,
            total_ms=3.0,
            rows_processed=10,
            bytes_processed=100,
            rows_per_s=100.0,
            mb_per_s=0.01,
            provenance=E.UNVERIFIED,
        )
    assert reason_of(exc_unlabelled.value) == "unlabelled_number"
