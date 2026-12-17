"""Contract & unit tests for planner-aware ``DataPipelinePort`` — S3.2 / ticket #8."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from paretoplanner.dataplane.spec import CorpusSpec, PipelineSpec
from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    DataPipelineContext,
    DataPipelineExtraError,
    DataPipelineNotEngagedError,
    DataPipelinePort,
    DataPipelineRunResult,
    DataStageTimings,
    ExtractedBatch,
    LoadedDataset,
    NormalizedPackage,
    reason_of,
    run_data_pipeline,
)
from paretoplanner.ports import DataPipelinePort as PortsDataPipelinePort

pytestmark = pytest.mark.contract


class _StructuredFakeAdapter:
    """Structural ``DataPipelinePort`` implementer emitting serializable phase models."""

    engine = "fake-arrow"

    def __init__(self, *, failed_jobs: int = 0, drop_columns: bool = False) -> None:
        self.calls: list[str] = []
        self._failed_jobs = failed_jobs
        self._drop_columns = drop_columns
        self._loaded: LoadedDataset | None = None

    def extract(
        self, source: Any, *, context: DataPipelineContext | None = None
    ) -> ExtractedBatch:
        self.calls.append("extract")
        rows = [dict(r) for r in source]
        cols = tuple(rows[0].keys()) if rows and not self._drop_columns else ()
        total_bytes = sum(len(str(v).encode("utf-8")) for r in rows for v in r.values())
        return ExtractedBatch(
            load_id="load-001",
            table_name=context.pipeline_spec.table_name if context else "docs",
            source_kind=context.pipeline_spec.source_kind if context else "iterable",
            data_format=context.data_format if context else "records",
            rows_extracted=len(rows),
            bytes_extracted=total_bytes,
            columns=cols,
            extract_ms=10.0,
            inline_records=tuple(rows),
            normalizer_bypass=bool(context and context.normalizer_bypass),
        )

    def normalize(
        self, extracted: ExtractedBatch, *, context: DataPipelineContext | None = None
    ) -> NormalizedPackage:
        self.calls.append("normalize")
        bypass = bool(context and context.normalizer_bypass and extracted.normalizer_bypass)
        norm_rows = tuple(
            {k: str(v).strip() for k, v in r.items()} for r in extracted.inline_records
        )
        return NormalizedPackage(
            load_id=extracted.load_id,
            table_name=extracted.table_name,
            data_format=extracted.data_format,
            rows_normalized=len(norm_rows),
            bytes_normalized=extracted.bytes_extracted,
            columns=extracted.columns,
            normalize_ms=2.0 if bypass else 20.0,
            bypassed=bypass,
            inline_records=norm_rows,
            schema_hash="sha256:abc",
        )

    def load(
        self, normalized: NormalizedPackage, *, context: DataPipelineContext | None = None
    ) -> LoadedDataset:
        self.calls.append("load")
        self._loaded = LoadedDataset(
            load_id=normalized.load_id,
            destination=context.pipeline_spec.sink_ref or "memory://docs" if context else "memory://docs",
            table_name=normalized.table_name,
            rows_loaded=normalized.rows_normalized,
            bytes_loaded=normalized.bytes_normalized,
            columns=normalized.columns,
            load_ms=30.0,
            failed_jobs=self._failed_jobs,
            provenance=E.MODELLED,
        )
        return self._loaded

    def timings(self) -> DataStageTimings:
        self.calls.append("timings")
        assert self._loaded is not None
        norm_ms = 2.0 if self._loaded.bytes_loaded and self._loaded.load_ms == 30.0 else 20.0
        total_ms = 10.0 + norm_ms + 30.0
        return DataStageTimings(
            extract_ms=10.0,
            normalize_ms=norm_ms,
            load_ms=30.0,
            total_ms=total_ms,
            rows_processed=self._loaded.rows_loaded,
            bytes_processed=self._loaded.bytes_loaded,
            rows_per_s=round(self._loaded.rows_loaded / (total_ms / 1000.0), 3),
            mb_per_s=round((self._loaded.bytes_loaded / 1e6) / (total_ms / 1000.0), 6),
            provenance=E.MODELLED,
        )


def test_data_pipeline_port_context_serialization_and_corpus_coverage() -> None:
    """Context drives normalizer_bypass, JSON round-trip is lossless, and corpus coverage is computed."""
    adapter = _StructuredFakeAdapter()
    assert isinstance(adapter, DataPipelinePort)
    assert DataPipelinePort is PortsDataPipelinePort

    ctx = DataPipelineContext(
        pipeline_spec=PipelineSpec(table_name="rag_chunks", source_kind="iterable"),
        corpus_spec=CorpusSpec(
            name="rag-v1",
            rows_required=4,
            tokens_per_row=256,
            seq_len_tokens=2048,
            required_columns=("doc_id", "text"),
        ),
        data_format="parquet",
        normalizer_bypass=True,
        vcpu_count=4,
        cpu_usd_per_vcpu_hour=0.20,
    )
    result = run_data_pipeline(
        adapter,
        [{"doc_id": "1", "text": "alpha"}, {"doc_id": "2", "text": "beta"}],
        context=ctx,
    )
    assert adapter.calls == ["extract", "normalize", "load", "timings"]
    assert result.normalized.bypassed is True
    assert result.corpus_satisfied is False
    assert result.corpus_coverage_ratio == pytest.approx(0.5)
    assert result.timings.cpu_ms is not None
    assert result.timings.cpu_cost_usd is not None
    assert DataPipelineRunResult.model_validate_json(result.model_dump_json()) == result


def test_run_data_pipeline_fails_closed_on_zero_rows_missing_cols_and_failed_jobs() -> None:
    """Zero rows, missing required CorpusSpec columns, and failed jobs raise DataPipelineNotEngagedError."""
    ctx = DataPipelineContext(
        pipeline_spec=PipelineSpec(table_name="rag_chunks", source_kind="iterable"),
        corpus_spec=CorpusSpec(
            name="rag-v1",
            rows_required=1,
            tokens_per_row=128,
            seq_len_tokens=1024,
            required_columns=("doc_id", "text"),
        ),
    )

    with pytest.raises(DataPipelineNotEngagedError) as exc_empty:
        run_data_pipeline(_StructuredFakeAdapter(), [], context=ctx)
    assert exc_empty.value.reason == "no_rows_loaded"

    with pytest.raises(DataPipelineNotEngagedError) as exc_cols:
        run_data_pipeline(
            _StructuredFakeAdapter(drop_columns=True),
            [{"doc_id": "1", "text": "hi"}],
            context=ctx,
        )
    assert exc_cols.value.reason == "missing_columns"

    with pytest.raises(DataPipelineNotEngagedError) as exc_fail:
        run_data_pipeline(
            _StructuredFakeAdapter(failed_jobs=2),
            [{"doc_id": "1", "text": "hi"}],
            context=ctx,
        )
    assert exc_fail.value.reason == "etl_load_failed"


def test_data_stage_timings_is_frozen_and_rejects_unlabelled_or_inconsistent_sums() -> None:
    """DataStageTimings is frozen, enforces total_ms >= phase sum, and rejects unverified."""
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

    with pytest.raises(ValidationError) as exc_sum:
        DataStageTimings(
            extract_ms=5.0,
            normalize_ms=5.0,
            load_ms=5.0,
            total_ms=10.0,
            rows_processed=10,
            bytes_processed=100,
            rows_per_s=1000.0,
            mb_per_s=0.01,
            provenance=E.MEASURED,
        )
    assert reason_of(exc_sum.value) == "invalid_stage_timings"


def test_data_pipeline_extra_error_carries_reason_and_extra() -> None:
    """DataPipelineExtraError names the missing extra cleanly for bare-install refusals."""
    err = DataPipelineExtraError("missing_extra", extra="data", detail="dlt not installed")
    assert err.reason == "missing_extra"
    assert err.extra == "data"
    assert "[data]" in str(err)
