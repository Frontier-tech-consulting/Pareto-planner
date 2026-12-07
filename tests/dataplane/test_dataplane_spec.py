"""Declaration tests: a bad pipeline spec fails at construction with a named reason.

The declaration is the only thing an adapter reads, so a declaration that cannot mean anything (a
filesystem source with no reference, parquet into DuckDB, ``merge`` with nothing to merge on) must not
survive to run time.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from paretoplanner.dataplane import CorpusSpec, PipelineSpec

pytestmark = pytest.mark.unit


def test_corpus_spec_reports_totals_the_benchmark_needs():
    corpus = CorpusSpec(
        name="bench-512",
        rows_required=20_000,
        tokens_per_row=512,
        seq_len_tokens=512,
        bytes_per_row=80,
    )
    assert corpus.total_tokens == 20_000 * 512
    assert corpus.total_bytes == 20_000 * 80


def test_corpus_spec_rejects_a_zero_row_requirement():
    with pytest.raises(ValidationError):
        CorpusSpec(name="empty", rows_required=0, tokens_per_row=512, seq_len_tokens=512)


def test_pipeline_spec_rejects_a_missing_source_reference():
    with pytest.raises(ValidationError) as err:
        PipelineSpec(source_kind="filesystem", table_name="corpus")
    assert "missing_source_ref" in str(err.value)


def test_pipeline_spec_rejects_parquet_into_duckdb():
    """DuckDB's loader takes insert-values; claiming parquet would fail inside dlt, not here."""
    with pytest.raises(ValidationError) as err:
        PipelineSpec(
            source_kind="iterable",
            sink_kind="duckdb",
            table_name="corpus",
            file_format="parquet",
        )
    assert "unsupported_sink_format" in str(err.value)


def test_pipeline_spec_rejects_merge_without_a_primary_key():
    with pytest.raises(ValidationError) as err:
        PipelineSpec(source_kind="iterable", table_name="corpus", write_disposition="merge")
    assert "merge_without_primary_key" in str(err.value)


def test_pipeline_spec_rejects_blank_transform_sql():
    with pytest.raises(ValidationError) as err:
        PipelineSpec(source_kind="iterable", table_name="corpus", transform_sql="   ")
    assert "empty_transform_sql" in str(err.value)


def test_pipeline_spec_describe_names_source_sink_and_disposition():
    spec = PipelineSpec(
        engine="dlt",
        source_kind="filesystem",
        source_ref="gs://bucket/*.parquet",
        sink_kind="filesystem",
        sink_ref="gs://lake",
        table_name="corpus",
        file_format="parquet",
    )
    described = spec.describe()
    assert "dlt: filesystem(gs://bucket/*.parquet)" in described
    assert "filesystem(gs://lake)/parquet" in described
    assert "[replace]" in described
