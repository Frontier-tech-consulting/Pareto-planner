"""Declared ETL pipeline and corpus specs — the configuration an adapter executes.

A :class:`PipelineSpec` is the *only* thing an adapter reads, so a corpus can be re-pointed from DuckDB
to BigQuery, or from Parquet to insert-values, without touching a single planner path. A
:class:`CorpusSpec` states what the *model* needs, which is what makes the ETL stage checkable: a
pipeline that loads 10x fewer rows than the benchmark requires has not failed, it has simply not
produced a corpus.

Units are in every field name (``_bytes``, ``_rows``, ``_tokens``, ``_s``) and quantities are SI.
Invalid declarations fail closed at construction with a named reason, never at run time.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from paretoplanner.runtime.kv_cache import Provenance

#: Where rows come from.
SourceKind = Literal["iterable", "filesystem", "rest_api", "sql_database", "bigquery"]

#: Where rows land.
SinkKind = Literal["duckdb", "filesystem", "bigquery"]

#: On-disk format for a filesystem sink. ``insert_values`` is DuckDB's own loader format.
FileFormat = Literal["insert_values", "parquet", "jsonl", "csv"]

#: Write disposition understood by every adapter (``merge`` needs a primary key).
WriteDisposition = Literal["append", "replace", "merge"]

#: File formats each sink can actually consume, so a bad pairing fails at declaration time.
SINK_FILE_FORMATS: dict[str, tuple[str, ...]] = {
    "duckdb": ("insert_values",),
    "filesystem": ("parquet", "jsonl", "csv"),
    "bigquery": ("insert_values",),
}


class CorpusSpec(BaseModel):
    """What a model or post-training benchmark needs from the data plane.

    The ETL stage is only useful if it produces *this* corpus; stating the requirement is what turns a
    throughput number into a verdict.

    Attributes:
        name: Corpus identifier recorded on records and in the dossier.
        rows_required: Rows the benchmark consumes (``>= 1``).
        tokens_per_row: Model tokens produced per row (``>= 1``).
        seq_len_tokens: Sequence length the model packs rows into (``>= 1``).
        bytes_per_row: Payload size of one row, in bytes (``>= 0``), used for MB/s accounting.
        required_columns: Column names the model/benchmark reads. A run that cannot produce them is
            reported as incomplete rather than silently accepted.
        provenance: Trust tier of the corpus requirement (default ``vendor_claim``).
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    rows_required: int = Field(ge=1)
    tokens_per_row: int = Field(ge=1)
    seq_len_tokens: int = Field(ge=1)
    bytes_per_row: int = Field(default=0, ge=0)
    required_columns: tuple[str, ...] = ()
    provenance: Provenance = "vendor_claim"

    @property
    def total_tokens(self) -> int:
        """Tokens the benchmark consumes across all required rows."""
        return self.rows_required * self.tokens_per_row

    @property
    def total_bytes(self) -> int:
        """Declared payload size of the whole corpus, in bytes (0 when ``bytes_per_row`` is unset)."""
        return self.rows_required * self.bytes_per_row


class PipelineSpec(BaseModel):
    """One declared ETL pipeline: engine, source, sink, format, transform.

    Attributes:
        engine: Adapter key — ``dlt``, ``dagster``, ``bigquery`` or ``duckdb``.
        source_kind: Where rows come from.
        source_ref: Table name, bucket URL, endpoint path, file glob or SQL. Empty only for
            ``iterable`` sources, where the caller supplies rows directly.
        sink_kind: Where rows land.
        sink_ref: DuckDB path, bucket URL or ``project.dataset.table``. Empty means "do not write":
            a read-only BigQuery declaration leaves ``sink_ref`` blank rather than inventing a table.
        table_name: Destination table/asset name.
        file_format: On-disk format for a filesystem sink; validated against ``sink_kind``.
        write_disposition: ``append``, ``replace`` or ``merge``.
        batch_rows: Rows per extract batch (``>= 1``); forwarded to the adapter where it supports it.
        transform_sql: Optional SQL applied after the load. It runs against ``table_name`` and must
            create a table named ``transformed``, which then replaces ``table_name`` — a named contract,
            because "some SQL was applied" would make the destination unverifiable.
        primary_key: Column used by ``merge``; required when ``write_disposition == "merge"``.
        provenance: Trust tier of the *declaration* (its numbers), not of a measured run.
    """

    model_config = ConfigDict(frozen=True)

    engine: str = Field(default="dlt", min_length=1)
    source_kind: SourceKind = "iterable"
    source_ref: str = ""
    sink_kind: SinkKind = "duckdb"
    sink_ref: str = ""
    table_name: str = Field(min_length=1)
    file_format: FileFormat = "insert_values"
    write_disposition: WriteDisposition = "replace"
    batch_rows: int = Field(default=10_000, ge=1)
    transform_sql: str | None = None
    primary_key: str = ""
    provenance: Provenance = "modelled"

    @model_validator(mode="after")
    def _validate_declaration(self) -> PipelineSpec:
        if self.source_kind != "iterable" and not self.source_ref:
            raise ValueError(
                f"missing_source_ref: source_kind={self.source_kind!r} needs a source_ref "
                "(table, URL, glob or SQL)"
            )
        allowed = SINK_FILE_FORMATS[self.sink_kind]
        if self.file_format not in allowed:
            raise ValueError(
                f"unsupported_sink_format: sink_kind={self.sink_kind!r} accepts {allowed}, "
                f"got file_format={self.file_format!r}"
            )
        if self.write_disposition == "merge" and not self.primary_key:
            raise ValueError(
                "merge_without_primary_key: write_disposition='merge' needs a primary_key column"
            )
        if self.transform_sql is not None and not self.transform_sql.strip():
            raise ValueError("empty_transform_sql: omit the field instead of passing whitespace")
        return self

    def describe(self) -> str:
        """One-line audit string, safe to log and to put in a dossier."""
        src = self.source_ref or self.source_kind
        fmt = f"/{self.file_format}" if self.sink_kind == "filesystem" else ""
        return (
            f"{self.engine}: {self.source_kind}({src}) -> {self.sink_kind}"
            f"({self.sink_ref or self.table_name}){fmt} [{self.write_disposition}]"
        )


__all__ = [
    "SINK_FILE_FORMATS",
    "CorpusSpec",
    "FileFormat",
    "PipelineSpec",
    "SinkKind",
    "SourceKind",
    "WriteDisposition",
]
