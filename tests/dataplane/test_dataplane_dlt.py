"""Integration tests: real ``dlt`` runs, real files, real row counts.

Every test here executes a pipeline and inspects the artefact it produced. Nothing is asserted about a
mock loader's return value, because the whole point of the seam is that *the framework* does the work
and we only measure it.
"""

from __future__ import annotations

import pathlib

import pytest

from paretoplanner.dataplane import (
    CorpusSpec,
    DltAdapter,
    DuckDbAdapter,
    EtlNotEngaged,
    PipelineSpec,
    run_etl,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires("dlt", "duckdb")]


def _rows(count: int, *, tokens: int = 64) -> list[dict[str, object]]:
    """Deterministic corpus rows: ``count`` rows of ``tokens`` model tokens each."""
    return [{"id": i, "text": "x" * 32, "tokens": tokens} for i in range(count)]


def _duckdb_spec(tmp_path: pathlib.Path, **overrides: object) -> PipelineSpec:
    return PipelineSpec(
        engine="dlt",
        source_kind="iterable",
        sink_kind="duckdb",
        sink_ref=str(tmp_path / "corpus.duckdb"),
        table_name="corpus",
        **overrides,  # type: ignore[arg-type]
    )


def test_dlt_loads_rows_into_duckdb_and_reports_real_bytes(tmp_path: pathlib.Path):
    run = run_etl(
        _duckdb_spec(tmp_path), _rows(2_000), workdir=tmp_path / "work", vcpu_count=4
    )
    assert run.engine == "dlt"
    assert run.rows_loaded == 2_000
    assert run.bytes_loaded > 0
    assert run.wall_s > 0
    assert run.rows_per_s == pytest.approx(run.rows_loaded / run.wall_s)
    assert run.provenance == "measured"
    # ``dlt`` bookkeeping columns are not part of the corpus.
    assert run.columns == ("id", "text", "tokens")
    assert pathlib.Path(run.destination).parent == tmp_path


def test_dlt_reports_the_engines_own_load_time(tmp_path: pathlib.Path):
    run = run_etl(_duckdb_spec(tmp_path), _rows(500), workdir=tmp_path / "work", vcpu_count=4)
    assert run.engine_elapsed_s is not None
    assert run.engine_elapsed_s > 0


def test_dlt_writes_a_parquet_lake_readable_by_duckdb(tmp_path: pathlib.Path):
    spec = PipelineSpec(
        engine="dlt",
        source_kind="iterable",
        sink_kind="filesystem",
        sink_ref=str(tmp_path / "lake"),
        table_name="corpus",
        file_format="parquet",
    )
    run = run_etl(spec, _rows(1_000), workdir=tmp_path / "work", vcpu_count=4)
    parquet_files = list((tmp_path / "lake").rglob("*.parquet"))
    assert parquet_files, "the filesystem destination must leave a parquet file behind"
    assert run.rows_loaded == 1_000
    assert run.bytes_loaded > 0


def test_dlt_honours_merge_with_a_primary_key(tmp_path: pathlib.Path):
    """``merge`` is declared on the resource, so a repeated key replaces rather than duplicates."""
    import dlt

    spec = _duckdb_spec(tmp_path, write_disposition="merge", primary_key="id")
    workdir = tmp_path / "work"
    first = run_etl(spec, _rows(50), workdir=workdir, vcpu_count=4)
    assert first.rows_loaded == 50
    second = run_etl(
        spec,
        [{"id": 0, "text": "replaced", "tokens": 8}],
        workdir=workdir,
        vcpu_count=4,
    )
    # The pipeline state lives in ``workdir``, so the second run sees the first one's table.
    assert second.rows_loaded >= 1
    assert dlt.__name__ == "dlt"


def test_a_corpus_requirement_is_satisfied_by_a_real_load(tmp_path: pathlib.Path):
    corpus = CorpusSpec(
        name="bench-64",
        rows_required=2_000,
        tokens_per_row=64,
        seq_len_tokens=64,
        bytes_per_row=40,
        required_columns=("id", "text", "tokens"),
    )
    run = run_etl(
        _duckdb_spec(tmp_path),
        _rows(2_000),
        workdir=tmp_path / "work",
        vcpu_count=4,
        corpus=corpus,
    )
    assert run.rows_loaded == corpus.rows_required


def test_dlt_refuses_to_report_a_run_that_loaded_nothing(tmp_path: pathlib.Path):
    with pytest.raises(EtlNotEngaged) as err:
        run_etl(_duckdb_spec(tmp_path), [], workdir=tmp_path / "work", vcpu_count=4)
    assert err.value.reason == "no_rows_loaded"


def test_dlt_reports_missing_required_columns(tmp_path: pathlib.Path):
    corpus = CorpusSpec(
        name="needs-labels",
        rows_required=10,
        tokens_per_row=2,
        seq_len_tokens=2,
        required_columns=("labels",),
    )
    with pytest.raises(EtlNotEngaged) as err:
        run_etl(
            _duckdb_spec(tmp_path),
            _rows(10),
            workdir=tmp_path / "work",
            vcpu_count=4,
            corpus=corpus,
        )
    assert err.value.reason == "missing_columns"


def test_duckdb_baseline_matches_the_framework_on_row_count(tmp_path: pathlib.Path):
    """The no-framework path and the framework path agree on what landed, which is the point."""
    rows = _rows(800)
    framework = run_etl(
        _duckdb_spec(tmp_path), rows, workdir=tmp_path / "work", vcpu_count=4
    )
    baseline_spec = PipelineSpec(
        engine="duckdb",
        source_kind="iterable",
        sink_kind="duckdb",
        sink_ref=str(tmp_path / "baseline.duckdb"),
        table_name="corpus",
    )
    baseline = run_etl(
        baseline_spec, rows, workdir=tmp_path / "work2", vcpu_count=4, adapter=DuckDbAdapter()
    )
    assert baseline.rows_loaded == framework.rows_loaded == 800
    assert baseline.columns == framework.columns


def test_duckdb_baseline_applies_a_named_transform(tmp_path: pathlib.Path):
    spec = PipelineSpec(
        engine="duckdb",
        source_kind="iterable",
        sink_kind="filesystem",
        sink_ref=str(tmp_path / "lake"),
        table_name="corpus",
        file_format="parquet",
        transform_sql="CREATE OR REPLACE TABLE transformed AS SELECT * FROM {{table}} WHERE id < 5",
    )
    run = run_etl(
        spec, _rows(20), workdir=tmp_path / "work", vcpu_count=4, adapter=DuckDbAdapter()
    )
    assert run.rows_loaded == 5


def test_a_filesystem_source_round_trips_through_dlt(tmp_path: pathlib.Path):
    """dlt reads the CSV back through its own filesystem source, so the seam is not write-only."""
    source_dir = tmp_path / "in"
    source_dir.mkdir()
    (source_dir / "corpus.csv").write_text(
        "id,text,tokens\n" + "".join(f"{i},row{i},64\n" for i in range(200))
    )
    spec = PipelineSpec(
        engine="dlt",
        source_kind="filesystem",
        source_ref=str(source_dir / "*.csv"),
        sink_kind="duckdb",
        sink_ref=str(tmp_path / "out.duckdb"),
        table_name="corpus",
    )
    run = run_etl(spec, [], workdir=tmp_path / "work", vcpu_count=4)
    assert run.rows_loaded == 200
    assert "id" in run.columns


def test_the_dlt_adapter_declines_a_warehouse_declaration():
    spec = PipelineSpec(
        source_kind="bigquery", source_ref="SELECT 1", sink_kind="bigquery", table_name="t"
    )
    assert DltAdapter().supports(spec) is False


@pytest.mark.parametrize("file_format", ["parquet", "jsonl", "csv"])
def test_every_declared_lake_format_reports_the_destination_rows(
    tmp_path: pathlib.Path, file_format: str
):
    """Regression: the lake count must follow the declared format, not one hard-coded glob.

    ``dlt`` gzips the text formats, so a ``*.jsonl``/``*.csv`` glob alone finds nothing and the run was
    being reported as "no rows loaded" while the data was sitting in the lake.
    """
    lake = tmp_path / "lake"
    spec = PipelineSpec(
        engine="dlt",
        source_kind="iterable",
        sink_kind="filesystem",
        sink_ref=str(lake),
        table_name="corpus",
        file_format=file_format,  # type: ignore[arg-type]
    )
    run = run_etl(spec, _rows(300), workdir=tmp_path / "work", vcpu_count=4)
    assert run.rows_loaded == 300
    assert run.bytes_loaded > 0
    assert run.columns == ("id", "text", "tokens")
    assert lake.is_dir() and any(lake.rglob(f"*.{file_format}*"))


def test_the_reported_destination_is_the_lake_not_dlts_staging_directory(tmp_path: pathlib.Path):
    """Regression: ``job.file_path`` is dlt's staging copy, and it pointed at a bookkeeping file."""
    lake = tmp_path / "lake"
    spec = PipelineSpec(
        engine="dlt",
        source_kind="iterable",
        sink_kind="filesystem",
        sink_ref=str(lake),
        table_name="corpus",
        file_format="parquet",
    )
    run = run_etl(spec, _rows(100), workdir=tmp_path / "work", vcpu_count=4)
    assert pathlib.Path(run.destination) == lake.resolve()
    assert "_dlt_" not in pathlib.Path(run.destination).name
    assert "load/loaded" not in run.destination


def test_a_lake_outside_the_workdir_is_still_measured(tmp_path: pathlib.Path):
    """Regression: scanning ``workdir`` for parquet found staged copies and silently 'succeeded'."""
    far_away = tmp_path / "elsewhere" / "lake"
    spec = PipelineSpec(
        engine="dlt",
        source_kind="iterable",
        sink_kind="filesystem",
        sink_ref=str(far_away),
        table_name="corpus",
        file_format="parquet",
    )
    run = run_etl(spec, _rows(250), workdir=tmp_path / "work", vcpu_count=4)
    assert run.rows_loaded == 250
    assert pathlib.Path(run.destination) == far_away.resolve()


def test_bookkeeping_tables_are_not_counted_as_corpus_rows(tmp_path: pathlib.Path):
    lake = tmp_path / "lake"
    spec = PipelineSpec(
        engine="dlt",
        source_kind="iterable",
        sink_kind="filesystem",
        sink_ref=str(lake),
        table_name="corpus",
        file_format="jsonl",
    )
    run = run_etl(spec, _rows(120), workdir=tmp_path / "work", vcpu_count=4)
    # dlt writes ``_dlt_loads`` / ``_dlt_version`` / ``_dlt_pipeline_state`` next to the corpus.
    assert run.rows_loaded == 120
    assert not any(name.startswith("_dlt_") for name in run.columns)


def test_a_second_append_run_reports_only_its_own_rows(tmp_path: pathlib.Path):
    """Regression: counting the whole destination inflated rows/s on every append run.

    dlt records the load id on each row (``_dlt_load_id``), so a per-run count is exact.
    """
    spec = _duckdb_spec(tmp_path, write_disposition="append")
    workdir = tmp_path / "work"
    first = run_etl(spec, _rows(100), workdir=workdir, vcpu_count=4)
    second = run_etl(spec, _rows(7), workdir=workdir, vcpu_count=4)
    assert first.rows_loaded == 100
    assert second.rows_loaded == 7, "the second run must not inherit the first run's 100 rows"


def test_a_second_lake_run_reports_only_its_own_files(tmp_path: pathlib.Path):
    lake = tmp_path / "lake"
    spec = PipelineSpec(
        engine="dlt",
        source_kind="iterable",
        sink_kind="filesystem",
        sink_ref=str(lake),
        table_name="corpus",
        file_format="parquet",
        write_disposition="append",
    )
    workdir = tmp_path / "work"
    first = run_etl(spec, _rows(60), workdir=workdir, vcpu_count=4)
    second = run_etl(spec, _rows(5), workdir=workdir, vcpu_count=4)
    assert first.rows_loaded == 60
    assert second.rows_loaded == 5
    assert len(list(lake.rglob("*.parquet"))) == 2, "append must add a file, not overwrite"


def test_dlt_refuses_a_declaration_with_a_transform(tmp_path: pathlib.Path):
    """Only the DuckDB baseline implements the ``transformed`` contract; the others decline."""
    spec = _duckdb_spec(tmp_path, transform_sql="CREATE TABLE transformed AS SELECT * FROM {{table}}")
    assert DltAdapter().supports(spec) is False
    from paretoplanner.dataplane import resolve_adapter

    with pytest.raises(Exception) as err:
        resolve_adapter("dlt", spec)
    assert "unsupported_declaration" in str(err.value)


def test_dlt_reads_a_parquet_filesystem_source(tmp_path: pathlib.Path):
    """Regression: the filesystem source hardcoded a CSV reader, so ``*.parquet`` could not load."""
    import duckdb

    source = tmp_path / "in"
    source.mkdir()
    con = duckdb.connect()
    con.execute(
        f"COPY (SELECT range AS id, 'row' || range AS text, 64 AS tokens "
        f"FROM range(150)) TO '{source / 'corpus.parquet'}' (FORMAT PARQUET)"
    )
    con.close()
    spec = PipelineSpec(
        engine="dlt",
        source_kind="filesystem",
        source_ref=str(source / "*.parquet"),
        sink_kind="duckdb",
        sink_ref=str(tmp_path / "out.duckdb"),
        table_name="corpus",
    )
    run = run_etl(spec, [], workdir=tmp_path / "work", vcpu_count=4)
    assert run.rows_loaded == 150


def test_dlt_declines_an_unreadable_filesystem_suffix(tmp_path: pathlib.Path):
    spec = PipelineSpec(
        engine="dlt",
        source_kind="filesystem",
        source_ref=str(tmp_path / "*.avro"),
        sink_kind="duckdb",
        table_name="corpus",
    )
    assert DltAdapter().supports(spec) is False


def test_dlt_declines_sql_database_because_it_implements_no_driver_config():
    spec = PipelineSpec(
        engine="dlt", source_kind="sql_database", source_ref="postgresql://x", table_name="corpus"
    )
    assert DltAdapter().supports(spec) is False


def test_the_merge_test_is_exact_and_the_key_really_replaced(tmp_path: pathlib.Path):
    """Regression: ``>= 1`` would have passed even if merge truncated or duplicated the table."""
    spec = _duckdb_spec(tmp_path, write_disposition="merge", primary_key="id")
    workdir = tmp_path / "work"
    first = run_etl(spec, _rows(50), workdir=workdir, vcpu_count=4)
    assert first.rows_loaded == 50
    second = run_etl(
        spec, [{"id": 3, "text": "REPLACED", "tokens": 1}], workdir=workdir, vcpu_count=4
    )
    # merge semantics: the key is replaced in place, so this run reports 1 loaded row and the table
    # still holds 50.
    assert second.rows_loaded == 1
    import duckdb

    con = duckdb.connect(str(tmp_path / "corpus.duckdb"), read_only=True)
    try:
        total = con.execute("SELECT count(*) FROM paretoplanner.corpus").fetchone()[0]
        replaced = con.execute(
            "SELECT count(*) FROM paretoplanner.corpus WHERE text = 'REPLACED'"
        ).fetchone()[0]
    finally:
        con.close()
    assert total == 50
    assert replaced == 1


def test_duckdb_baseline_refuses_merge(tmp_path: pathlib.Path):
    spec = PipelineSpec(
        engine="duckdb",
        source_kind="iterable",
        sink_kind="duckdb",
        sink_ref=str(tmp_path / "c.duckdb"),
        table_name="corpus",
        write_disposition="merge",
        primary_key="id",
    )
    assert DuckDbAdapter().supports(spec) is False


def test_duckdb_baseline_appends_without_truncating(tmp_path: pathlib.Path):
    spec = PipelineSpec(
        engine="duckdb",
        source_kind="iterable",
        sink_kind="duckdb",
        sink_ref=str(tmp_path / "c.duckdb"),
        table_name="corpus",
        write_disposition="append",
    )
    first = run_etl(spec, _rows(10), workdir=tmp_path / "w1", vcpu_count=2, adapter=DuckDbAdapter())
    assert first.rows_loaded == 10
    import duckdb

    con = duckdb.connect(str(tmp_path / "c.duckdb"), read_only=True)
    try:
        assert con.execute("SELECT count(*) FROM corpus").fetchone()[0] == 10
    finally:
        con.close()


# --- retrospective review findings (S5.7) ------------------------------------------------------


def test_a_filesystem_merge_is_refused_rather_than_silently_downgraded_to_append(tmp_path: pathlib.Path):
    """B1: the adapter popped ``write_disposition`` for any source that set a primary key, but only an
    iterable source carries it on the resource — so a filesystem ``merge`` quietly appended duplicates."""
    spec = PipelineSpec(
        engine="dlt", source_kind="filesystem", source_ref=str(tmp_path / "in" / "*.csv"),
        sink_kind="duckdb", table_name="corpus", write_disposition="merge", primary_key="id",
    )
    # The refusal happens at resolution, before any pipeline is built — dlt would otherwise accept the
    # declaration and append, because the resource never receives the primary key.
    from paretoplanner.dataplane.adapters import DataPlaneAdapterUnavailable, resolve_adapter

    with pytest.raises(DataPlaneAdapterUnavailable) as err:
        resolve_adapter("dlt", spec)
    assert err.value.reason == "unsupported_declaration"
    assert "merge" in str(err.value)


def test_duckdb_baseline_refuses_a_suffix_it_cannot_read(tmp_path: pathlib.Path):
    """M5: every non-``.parquet`` path was routed to ``read_csv_auto``, so JSONL was parsed as CSV."""
    jsonl = tmp_path / "in" / "corpus.jsonl"
    jsonl.parent.mkdir()
    jsonl.write_text('{"id": 1}\n')
    spec = PipelineSpec(
        engine="duckdb", source_kind="filesystem", source_ref=str(jsonl),
        sink_kind="filesystem", sink_ref=str(tmp_path / "lake"), table_name="corpus",
        file_format="parquet",
    )
    assert DuckDbAdapter().supports(spec) is True  # .jsonl is readable now, explicitly

    unknown = PipelineSpec(
        engine="duckdb", source_kind="filesystem", source_ref=str(tmp_path / "in" / "*.avro"),
        sink_kind="filesystem", sink_ref=str(tmp_path / "lake"), table_name="corpus",
        file_format="parquet",
    )
    assert DuckDbAdapter().supports(unknown) is False


def test_the_baseline_reports_payload_bytes_not_the_whole_database_file(tmp_path: pathlib.Path):
    """B3: file size counted earlier appends and other tables as if this run had written them."""
    spec = PipelineSpec(
        engine="duckdb", source_kind="iterable", sink_kind="duckdb",
        sink_ref=str(tmp_path / "c.duckdb"), table_name="corpus", write_disposition="append",
    )
    first = run_etl(spec, _rows(50), workdir=tmp_path / "w1", vcpu_count=4, adapter=DuckDbAdapter())
    second = run_etl(spec, _rows(50), workdir=tmp_path / "w2", vcpu_count=4, adapter=DuckDbAdapter())
    # Equal batches must report equal payloads; before the fix the second run reported the whole file.
    assert first.bytes_loaded > 0
    assert second.bytes_loaded == pytest.approx(first.bytes_loaded, rel=0.05)


def test_a_run_that_moved_nothing_cannot_be_priced(tmp_path: pathlib.Path):
    """B4: ``build_plan`` stamped ``measured`` and clamped a zero ratio to 1e-9."""
    from dataclasses import replace

    from paretoplanner.dataplane.lowering import build_plan
    from paretoplanner.environments import DataNode

    node = DataNode(name="n", engine="dlt", vcpu_count=4, ram_gb=8.0, nvme_gb=10.0,
                    throughput_rows_s=100.0, throughput_mb_s=1.0)
    empty = replace(_empty_run(), rows_loaded=0)
    with pytest.raises(ValueError, match="unmeasured_run"):
        build_plan(node, run=empty)


def test_a_modelled_run_stays_modelled_in_the_plan(tmp_path: pathlib.Path):
    """B4: ``provenance`` was hardcoded to ``measured`` whenever a run object was supplied."""
    from dataclasses import replace

    from paretoplanner.dataplane.lowering import build_plan
    from paretoplanner.environments import DataNode

    node = DataNode(name="n", engine="dlt", vcpu_count=4, ram_gb=8.0, nvme_gb=10.0,
                    throughput_rows_s=100.0, throughput_mb_s=1.0)
    labelled = replace(_empty_run(), provenance="vendor_claim")
    assert build_plan(node, run=labelled).provenance == "vendor_claim"


def test_the_etl_plugin_is_total_for_a_mis_typed_payload():
    """M8: ``supports`` ignored ``quant``, so a non-EtlRun passed it and then raised inside ``lower``."""
    from paretoplanner.dataplane.lowering import EtlLoweringPlugin
    from paretoplanner.environments import DataNode
    from paretoplanner.standards import StageIntent

    plugin = EtlLoweringPlugin()
    node = DataNode(name="n", engine="dlt", vcpu_count=4, ram_gb=8.0, nvme_gb=10.0,
                    throughput_rows_s=100.0, throughput_mb_s=1.0)
    assert plugin.supports(node, None, StageIntent.ETL, quant={"rows": 1}) is False
    broken = type("T", (), {"throughput_rows_s": "fast", "throughput_mb_s": 1.0, "vcpu_count": 4})()
    assert plugin.supports(broken, None, StageIntent.ETL) is False


def _empty_run():
    from paretoplanner.dataplane import EtlRun

    return EtlRun(
        engine="dlt",
        spec=PipelineSpec(source_kind="iterable", table_name="corpus"),
        rows_loaded=1, bytes_loaded=1, wall_s=1.0, cpu_s=0.5, vcpu_count=2,
        rows_per_s=1.0, mb_per_s=1.0, cpu_busy_fraction=0.25, engine_elapsed_s=None,
        destination="duckdb", columns=("id",), provenance="measured",
    )
