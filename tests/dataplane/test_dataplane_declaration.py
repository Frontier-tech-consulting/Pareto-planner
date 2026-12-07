"""Environment tests for the data-plane *declaration* (``DataNode.pipelines``).

The declaration is the part a user edits when the model, the benchmark or the post-training corpus
changes, so it is validated at load time: a pipeline that cannot mean anything must not reach a run.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from paretoplanner.environments import DataNode, load_environment
from tests._helpers.paths import example_path

pytestmark = pytest.mark.unit


def _node(**overrides: object) -> DataNode:
    base: dict[str, object] = {
        "name": "dlt-ingest",
        "engine": "dlt",
        "vcpu_count": 8,
        "ram_gb": 64.0,
        "nvme_gb": 500.0,
        "throughput_rows_s": 5_000.0,
        "throughput_mb_s": 25.0,
    }
    base.update(overrides)
    return DataNode(**base)  # type: ignore[arg-type]


def test_an_undeclared_node_has_no_pipelines():
    assert _node().pipelines == ()
    assert _node().describe_pipelines() == ()


def test_a_pipeline_declaration_is_coerced_to_a_typed_spec():
    node = _node(
        pipelines=[
            {
                "engine": "dlt",
                "source_kind": "iterable",
                "sink_kind": "duckdb",
                "table_name": "benchmark_512",
            }
        ]
    )
    (spec,) = node.pipeline_specs()
    assert spec.table_name == "benchmark_512"
    assert "dlt:" in node.describe_pipelines()[0]


def test_two_pipelines_cannot_write_the_same_table():
    with pytest.raises(ValidationError) as err:
        _node(
            pipelines=[
                {"source_kind": "iterable", "sink_kind": "duckdb", "table_name": "corpus"},
                {"source_kind": "iterable", "sink_kind": "filesystem", "table_name": "corpus",
                 "file_format": "parquet"},
            ]
        )
    assert "duplicate_pipeline_table" in str(err.value)


def test_a_pipeline_declaration_with_a_bad_sink_format_is_rejected_at_load():
    with pytest.raises(ValidationError) as err:
        _node(
            pipelines=[
                {"source_kind": "iterable", "sink_kind": "duckdb", "table_name": "corpus",
                 "file_format": "parquet"},
            ]
        )
    assert "unsupported_sink_format" in str(err.value)


def test_the_shipped_hybrid_example_declares_its_corpora():
    env = load_environment(example_path("hybrid-edge-cloud.yaml"))
    specs = env.data_plane.pipeline_specs()
    assert len(specs) >= 2
    tables = [spec.table_name for spec in specs]
    assert len(tables) == len(set(tables))
    assert all(spec.engine in {"dlt", "dagster", "duckdb", "bigquery"} for spec in specs)
    assert env.data_plane.etl_lowered_plan().intent.value == "etl"
