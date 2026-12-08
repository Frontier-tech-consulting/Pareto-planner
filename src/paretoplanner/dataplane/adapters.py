"""Real data-plane adapters: ``dlt``, Dagster, BigQuery and DuckDB — no stubs, clean degradation.

Each adapter is a thin, honest binding to an installed framework. It never re-implements the
framework's loading logic and never claims a capability it does not have:

* :class:`DltAdapter` — ``dlt.pipeline(...).run(...)`` for extract/normalise/load. Serves iterable and
  filesystem sources into DuckDB or a Parquet/JSONL/CSV lake. Verified against ``dlt`` 1.33.0
  (``LoadInfo.load_packages[].jobs["completed_jobs"][].file_size`` gives real bytes, ``.elapsed``
  gives the engine's own load time).
* :class:`DagsterAdapter` — the *DAG* surface: one ``@dg.asset`` per pipeline, materialised in-process
  with :func:`dagster.materialize`. It delegates the actual move to a nested adapter and reports the
  measured rows/bytes as asset metadata, so a schedule or sensor can gate on them. Verified against
  ``dagster`` 1.13.32 (``ExecuteInProcessResult.asset_materializations_for_node``).
* :class:`BigQueryAdapter` — ``google-cloud-bigquery`` client. Reads with ``Client.query_and_wait``
  rather than ``Client.query(...).result()``: the latter has a documented unbounded wait when a
  ``jobs.getQueryResults`` response is lost, which is exactly the failure a batch ETL job cannot
  tolerate. Verified against ``google-cloud-bigquery`` 3.47.1.
* :class:`DuckDbAdapter` — the no-framework baseline: ``duckdb`` ``read_parquet``/``read_csv_auto`` in,
  ``COPY ... TO`` out. This is what runs when nothing else is installed, so the seam degrades to a real
  implementation rather than to an error.

Availability is decided by **distribution** (``importlib.metadata``), not by import name, mirroring
:mod:`paretoplanner.standards.kernel_backends`: an installed-but-shadowed package cannot masquerade as
either framework. A missing distribution sets ``available() == False`` and the registry reports a named
reason with the candidate list.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from paretoplanner.dataplane.spec import PipelineSpec, SinkKind, SourceKind


def _distribution_version(distribution: str) -> str | None:
    """Installed version of ``distribution``, or ``None`` when it is not installed.

    ``importlib.metadata`` answers *which distribution is installed*, which import name cannot:
    ``google-cloud-bigquery`` imports as ``google.cloud.bigquery``, and a vendored or shadowed module
    would otherwise look installed while the wheel is absent.
    """
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _missing_framework_dependency(exc: BaseException) -> str | None:
    """Find a framework "extra is not installed" error anywhere in ``exc``'s chain.

    ``dlt`` wraps a ``MissingDependencyException`` inside a ``PipelineStepFailed`` whose ``exception``
    attribute holds the cause, and the install hint (``dlt[gs]``) is in the message. Walking the chain
    keeps that hint while turning the failure into a named refusal instead of a traceback.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ == "MissingDependencyException":
            return str(current).strip().splitlines()[0]
        nxt = getattr(current, "exception", None) or current.__cause__ or current.__context__
        current = nxt if isinstance(nxt, BaseException) else None
    return None


#: ``dlt.sources.filesystem`` reader per file suffix. Verified against dlt 1.33.0, whose
#: ``filesystem`` module exports exactly ``read_csv``, ``read_csv_duckdb``, ``read_jsonl`` and
#: ``read_parquet``.
_FILESYSTEM_READERS: dict[str, str] = {
    "csv": "read_csv_duckdb",
    "jsonl": "read_jsonl",
    "parquet": "read_parquet",
}


#: DuckDB reader per file suffix the baseline adapter can read (case-insensitive).
_DUCKDB_FILE_READERS: dict[str, str] = {
    "parquet": "read_parquet",
    "csv": "read_csv_auto",
    "jsonl": "read_json_auto",
}


def _filesystem_suffix(source_ref: str) -> str:
    """Lower-case suffix of a filesystem ``source_ref`` (``gs://b/*.parquet`` -> ``parquet``)."""
    name = source_ref.rsplit("/", 1)[-1]
    if "*" in name:
        name = name.split("*", 1)[1]
    if "." not in name:
        return ""
    return name.rsplit(".", 1)[-1].lower()  # suffixes are case-insensitive on real lakes


class DataPlaneAdapterUnavailable(ValueError):
    """Raised when no adapter can execute a declaration.

    Attributes:
        reason: ``unknown_engine``, ``not_installed`` or ``unsupported_declaration``.
        engine: The requested adapter key.
        candidates: Adapters that *are* installed, so a caller sees what it could use instead.
        detail: Human-readable specifics (missing distribution, unsupported sink, ...).
    """

    def __init__(
        self,
        reason: str,
        *,
        engine: str,
        candidates: tuple[str, ...] = (),
        detail: str = "",
    ) -> None:
        self.reason = reason
        self.engine = engine
        self.candidates = candidates
        self.detail = detail
        listing = f"; installed adapters: {list(candidates)}" if candidates else ""
        suffix = f" ({detail})" if detail else ""
        super().__init__(f"{reason}: adapter {engine!r}{suffix}{listing}")


@dataclass(frozen=True)
class AdapterProbe:
    """What one adapter can actually do in *this* environment.

    Attributes:
        adapter: Adapter key.
        distribution: Distribution the adapter binds (``dlt``, ``dagster``, ...).
        version: Installed version, or ``None`` when absent.
        available: Whether the adapter can run at all here.
        capabilities: Observed capabilities, e.g. ``("duckdb_sink", "parquet_lake")``.
        notes: Why the adapter is unavailable, when it is.
    """

    adapter: str
    distribution: str
    version: str | None
    available: bool
    capabilities: tuple[str, ...] = ()
    notes: str = ""

    @property
    def describe(self) -> str:
        """One-line audit string."""
        ver = self.version or "not installed"
        return f"{self.adapter} ({self.distribution} {ver}): {', '.join(self.capabilities) or 'none'}"


@dataclass(frozen=True)
class AdapterOutcome:
    """What an adapter's run actually produced — the numbers the engagement gate reads.

    Attributes:
        rows_loaded: Rows written to the destination (``0`` means nothing moved).
        bytes_loaded: Payload bytes written (``0`` means nothing moved).
        destination: Where the rows landed (path, URL or ``project.dataset.table``).
        engine_elapsed_s: The framework's own reported load time, when it reports one.
        columns: Column names observed at the destination, when the adapter can list them.
        notes: One-line rationale for the record.
    """

    rows_loaded: int
    bytes_loaded: int
    destination: str
    engine_elapsed_s: float | None = None
    columns: tuple[str, ...] = ()
    notes: str = ""


@runtime_checkable
class DataPlaneAdapter(Protocol):
    """Contract every data-plane adapter satisfies (structural; third parties need not subclass)."""

    key: str

    def available(self) -> bool:
        """Whether the backing distribution is installed."""
        ...

    def supports(self, spec: PipelineSpec) -> bool:
        """Whether this adapter can execute ``spec`` as declared."""
        ...

    def probe(self) -> AdapterProbe:
        """Report installed version and observed capabilities, without touching the network."""
        ...

    def run(
        self, spec: PipelineSpec, rows: Iterable[Mapping[str, Any]], *, workdir: Path
    ) -> AdapterOutcome:
        """Execute the pipeline and report what actually moved."""
        ...


class DltAdapter:
    """``dlt`` (data load tool): declared source -> declared destination, normalised and loaded.

    ``dlt`` owns extraction, schema inference, normalisation and loading; this adapter only maps our
    declaration onto its call surface and reads the real result back. Byte counts come from the load
    job's ``file_size`` (not from an estimate), so the engagement gate is measuring the artefact that
    was actually written.
    """

    key = "dlt"
    distribution = "dlt"
    #: ``sql_database`` is deliberately absent: ``dlt.sources.sql_database`` needs a driver and a
    #: credential per dialect, so claiming it would make ``supports()`` lie. It is a declaration this
    #: adapter refuses rather than one it pretends to serve.
    source_kinds: tuple[SourceKind, ...] = ("iterable", "filesystem", "rest_api")
    sink_kinds: tuple[SinkKind, ...] = ("duckdb", "filesystem")

    def available(self) -> bool:
        """``dlt`` installed."""
        return _distribution_version(self.distribution) is not None

    def supports(self, spec: PipelineSpec) -> bool:
        """Source, sink and format inside what this adapter binds.

        ``transform_sql`` is refused: only the DuckDB baseline executes the ``transformed`` contract, and
        a declaration whose transform is silently skipped would produce a corpus nobody validated.
        """
        if spec.transform_sql is not None:
            return False
        # ``merge`` needs the primary key on the *resource*, which only the iterable path builds. A file or
        # API source would silently append instead of upserting, duplicating every repeated key.
        if spec.write_disposition == "merge" and spec.source_kind != "iterable":
            return False
        if not (spec.source_kind in self.source_kinds and spec.sink_kind in self.sink_kinds):
            return False
        if spec.source_kind == "filesystem":
            return _filesystem_suffix(spec.source_ref) in _FILESYSTEM_READERS
        return True

    def probe(self) -> AdapterProbe:
        """Installed version plus the destinations this adapter binds."""
        version = _distribution_version(self.distribution)
        if version is None:
            return AdapterProbe(
                adapter=self.key,
                distribution=self.distribution,
                version=None,
                available=False,
                notes="install the [data] extra: pip install 'paretoplanner[data]'",
            )
        capabilities = [
            *(f"{kind}_sink" for kind in self.sink_kinds),
            *(f"{kind}_source" for kind in self.source_kinds),
        ]
        return AdapterProbe(
            adapter=self.key,
            distribution=self.distribution,
            version=version,
            available=True,
            capabilities=tuple(capabilities),
        )

    # -- call-surface helpers ------------------------------------------------------------------

    def _destination(self, spec: PipelineSpec, workdir: Path) -> Any:
        """Build the ``dlt`` destination object for the declared sink."""
        import dlt

        if spec.sink_kind == "duckdb":
            target = spec.sink_ref or str(workdir / f"{spec.table_name}.duckdb")
            return dlt.destinations.duckdb(credentials=target)
        bucket = spec.sink_ref or str(workdir / "lake")
        return dlt.destinations.filesystem(bucket_url=bucket)

    def _source(self, spec: PipelineSpec, rows: Iterable[Mapping[str, Any]]) -> Any:
        """Build the ``dlt`` source (or pass the caller's rows straight through)."""
        import dlt

        if spec.source_kind == "iterable":
            if spec.primary_key:
                # ``merge`` needs the key on the resource, not on the pipeline: dlt reads the write
                # disposition from the resource and keys the upsert on the declared column.
                return dlt.resource(
                    rows,
                    name=spec.table_name,
                    primary_key=spec.primary_key,
                    write_disposition=spec.write_disposition,
                )
            return rows
        if spec.source_kind == "filesystem":
            from dlt.sources import filesystem as fs_factory

            reader_name = _FILESYSTEM_READERS.get(_filesystem_suffix(spec.source_ref))
            if reader_name is None:
                raise DataPlaneAdapterUnavailable(
                    "unsupported_declaration",
                    engine=self.key,
                    detail=(
                        f"no dlt reader for {spec.source_ref!r}; "
                        f"supported suffixes: {sorted(_FILESYSTEM_READERS)}"
                    ),
                )
            reader = getattr(fs_factory, reader_name)
            glob = spec.source_ref.rsplit("/", 1)[-1] if "/" in spec.source_ref else spec.source_ref
            bucket = spec.source_ref[: -len(glob)] if glob != spec.source_ref else "."
            return (fs_factory.filesystem(bucket_url=bucket or ".", file_glob=glob) | reader()).with_name(
                spec.table_name
            )
        if spec.source_kind == "rest_api":
            from dlt.sources.rest_api import rest_api_source

            return rest_api_source(json.loads(spec.source_ref))
        raise DataPlaneAdapterUnavailable(
            "unsupported_declaration",
            engine=self.key,
            detail=f"source_kind={spec.source_kind!r} needs an explicit dlt resource config",
        )

    # -- execution -----------------------------------------------------------------------------

    def run(
        self, spec: PipelineSpec, rows: Iterable[Mapping[str, Any]], *, workdir: Path
    ) -> AdapterOutcome:
        """Execute the declared pipeline and read the load result back from ``dlt``."""
        import dlt

        if not self.supports(spec):
            raise DataPlaneAdapterUnavailable(
                "unsupported_declaration",
                engine=self.key,
                detail=(
                    f"source_kind={spec.source_kind!r} / sink_kind={spec.sink_kind!r} outside "
                    f"{self.source_kinds} -> {self.sink_kinds}"
                ),
            )
        pipelines_dir = workdir / "dlt"
        pipelines_dir.mkdir(parents=True, exist_ok=True)
        pipeline = dlt.pipeline(
            pipeline_name=f"paretoplanner_{spec.table_name}",
            destination=self._destination(spec, workdir),
            # A fixed, normalisation-safe dataset name: deriving it from a path produced names such as
            # ``c.duckdb`` that dlt silently rewrote, which then appeared in every log line.
            dataset_name="paretoplanner",
            pipelines_dir=str(pipelines_dir),
        )
        run_kwargs: dict[str, Any] = {
            "table_name": spec.table_name,
            "write_disposition": spec.write_disposition,
        }
        if spec.sink_kind == "filesystem":
            run_kwargs["loader_file_format"] = spec.file_format
        source = self._source(spec, rows)
        # ``_source`` attaches ``primary_key`` + ``write_disposition`` to the *resource* only for an
        # iterable source. Popping the keyword for any other source silently downgraded a ``merge`` to
        # dlt's default ``append``, which duplicates rows instead of replacing them.
        resource_owns_disposition = spec.primary_key and spec.source_kind == "iterable"
        if resource_owns_disposition:
            run_kwargs.pop("write_disposition")
        try:
            info = pipeline.run(source, **run_kwargs)
        except Exception as exc:  # noqa: BLE001 - narrowed to a named refusal below
            missing = _missing_framework_dependency(exc)
            if missing is not None:
                raise DataPlaneAdapterUnavailable(
                    "missing_extra",
                    engine=self.key,
                    detail=f"dlt needs another extra for this declaration: {missing}",
                ) from exc
            raise
        if info.has_failed_jobs:
            raise RuntimeError(
                f"dlt job failed for {spec.table_name!r}: "
                f"{[job.failed_message for package in (info.load_packages or []) for job in package.jobs['failed_jobs']]}"
            )

        # A run can produce several load packages (one per resource). Reading only the first dropped
        # later packages' bytes and, worse, reported their failures as an empty list.
        packages = info.load_packages or []
        jobs = [job for package in packages for job in package.jobs["completed_jobs"]]
        engine_elapsed = sum(float(job.elapsed or 0.0) for job in jobs) or None
        rows_loaded, columns = self._count_rows(pipeline, spec, workdir, info)
        if spec.sink_kind == "duckdb":
            destination = spec.sink_ref or str(workdir / f"{spec.table_name}.duckdb")
            bytes_loaded = sum(int(job.file_size or 0) for job in jobs)
        else:
            # The *lake*, never the staging directory: ``job.file_path`` is dlt's staging copy, and
            # reporting it named a bookkeeping file as the destination. Bytes come from this run's files.
            lake_root = self._lake_root(spec, workdir)
            destination = str(lake_root)
            _, _, bytes_loaded = self._count_lake_rows(spec, lake_root, self._load_ids(info))
        notes = (
            f"dlt {_distribution_version(self.distribution)}; "
            f"primary_key={spec.primary_key or 'none'}"
        )
        return AdapterOutcome(
            rows_loaded=rows_loaded,
            bytes_loaded=bytes_loaded,
            destination=destination,
            engine_elapsed_s=engine_elapsed,
            columns=columns,
            notes=notes,
        )

    @staticmethod
    def _lake_root(spec: PipelineSpec, workdir: Path) -> Path:
        """Where the filesystem destination writes: the declared bucket URL, else ``workdir/lake``."""
        return Path(spec.sink_ref) if spec.sink_ref else workdir / "lake"

    @staticmethod
    def _load_ids(info: Any) -> tuple[str, ...]:
        """Load ids this run produced — how a per-run count is separated from earlier runs."""
        return tuple(str(load_id) for load_id in (info.loads_ids or ()))

    def _count_rows(
        self, pipeline: Any, spec: PipelineSpec, workdir: Path, info: Any
    ) -> tuple[int, tuple[str, ...]]:
        """Rows **this run** loaded, plus the columns at the destination.

        Counting the whole destination would inflate ``rows_per_s`` on every ``append``/``merge`` run by
        however much was already there, so the count is restricted to this run's load ids — which dlt
        writes into ``_dlt_load_id`` (DuckDB) and into the loaded file names (lake).
        """
        load_ids = self._load_ids(info)
        if spec.sink_kind == "duckdb":
            destination = Path(spec.sink_ref or (workdir / f"{spec.table_name}.duckdb"))
            if not destination.is_file():
                return 0, ()
            import duckdb

            con = duckdb.connect(str(destination), read_only=True)
            try:
                tables = {
                    row[0]
                    for row in con.execute(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema NOT IN ('information_schema', 'pg_catalog')"
                    ).fetchall()
                }
                if spec.table_name not in tables:
                    return 0, ()
                schema = con.execute(
                    "SELECT table_schema FROM information_schema.tables WHERE table_name = ? "
                    "AND table_schema NOT IN ('information_schema', 'pg_catalog')",
                    [spec.table_name],
                ).fetchone()[0]
                columns = tuple(
                    row[0]
                    for row in con.execute(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = ? AND table_name = ?",
                        [schema, spec.table_name],
                    ).fetchall()
                    if not str(row[0]).startswith("_dlt_")
                )
                qualified = f'"{schema}"."{spec.table_name}"'
                if load_ids and "_dlt_load_id" in {
                    row[0]
                    for row in con.execute(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = ? AND table_name = ?",
                        [schema, spec.table_name],
                    ).fetchall()
                }:
                    placeholders = ",".join("?" for _ in load_ids)
                    rows = con.execute(
                        f"SELECT count(*) FROM {qualified} WHERE _dlt_load_id IN ({placeholders})",
                        list(load_ids),
                    ).fetchone()[0]
                else:
                    rows = con.execute(f"SELECT count(*) FROM {qualified}").fetchone()[0]
            finally:
                con.close()
            return int(rows), columns

        lake_root = self._lake_root(spec, workdir)
        rows, columns, _ = self._count_lake_rows(spec, lake_root, load_ids)
        return rows, columns

    def _count_lake_rows(
        self, spec: PipelineSpec, lake_root: Path, load_ids: tuple[str, ...] = ()
    ) -> tuple[int, tuple[str, ...], int]:
        """Rows, columns and destination bytes of **this run's** files in a file lake.

        ``dlt`` names each loaded file ``<load_id>.<hash>.<ext>``, and gzips the text formats, so both the
        bare and the gzipped name are collected; its own ``_dlt_*`` bookkeeping tables are excluded.
        """
        import duckdb

        if not lake_root.exists():
            return 0, (), 0
        extension = spec.file_format
        patterns = (f"*.{extension}", f"*.{extension}.gz")
        files = sorted(
            {
                str(path)
                for pattern in patterns
                for path in lake_root.rglob(pattern)
                if not any(part.startswith("_dlt_") for part in path.parts)
                and (not load_ids or path.name.startswith(tuple(load_ids)))
            }
        )
        if not files:
            return 0, (), 0
        reader = {"parquet": "read_parquet", "jsonl": "read_json_auto", "csv": "read_csv_auto"}[
            extension
        ]
        kwargs = ", union_by_name=true" if extension == "parquet" else ""
        con = duckdb.connect()
        try:
            rows = int(con.execute(f"SELECT count(*) FROM {reader}({files!r}{kwargs})").fetchone()[0])
            columns = tuple(
                str(row[0])
                for row in con.execute(f"DESCRIBE SELECT * FROM {reader}({files!r}{kwargs})").fetchall()
                if not str(row[0]).startswith("_dlt_")
            )
        finally:
            con.close()
        return rows, columns, sum(Path(path).stat().st_size for path in files)


class DagsterAdapter:
    """Dagster: the DAG/asset surface over a real loader.

    This adapter owns *orchestration*, not loading. It builds one ``@dg.asset`` whose body delegates to
    a nested loader adapter (``dlt`` by default, DuckDB when ``dlt`` is absent) and materialises it
    in-process, so schedules, sensors, retries and lineage all hang off the pipeline while the rows
    still move through a real library. Rows and bytes are attached as asset metadata, which is what
    makes the run auditable from the Dagster side.
    """

    key = "dagster"
    distribution = "dagster"
    source_kinds: tuple[SourceKind, ...] = ("iterable", "filesystem", "rest_api", "sql_database")
    sink_kinds: tuple[SinkKind, ...] = ("duckdb", "filesystem")

    def __init__(self, inner: DataPlaneAdapter | None = None) -> None:
        self._inner = inner

    def available(self) -> bool:
        """Dagster *and* its nested loader installed — ``available()`` and ``probe()`` must agree.

        Checking only Dagster let ``resolve_adapter("dagster")`` succeed on a host without dlt/duckdb, and
        the run died inside Dagster with ``ModuleNotFoundError``.
        """
        if _distribution_version(self.distribution) is None:
            return False
        return self._loader().available()

    def supports(self, spec: PipelineSpec) -> bool:
        """Whatever the nested loader can actually execute — never a capability Dagster does not add."""
        if spec.source_kind not in self.source_kinds or spec.sink_kind not in self.sink_kinds:
            return False
        return self._loader().supports(spec)

    def probe(self) -> AdapterProbe:
        """Installed Dagster version plus the nested loader's capabilities."""
        version = _distribution_version(self.distribution)
        if version is None:
            return AdapterProbe(
                adapter=self.key,
                distribution=self.distribution,
                version=None,
                available=False,
                notes="install the [data] extra: pip install 'paretoplanner[data]'",
            )
        inner = self._loader()
        inner_probe = inner.probe() if inner.available() else None
        capabilities = tuple(f"orchestrates:{c}" for c in (inner_probe.capabilities if inner_probe else ()))
        notes = "" if inner_probe else f"nested loader {inner.key!r} is not installed"
        return AdapterProbe(
            adapter=self.key,
            distribution=self.distribution,
            version=version,
            available=inner_probe is not None,
            capabilities=capabilities,
            notes=notes,
        )

    def _loader(self) -> DataPlaneAdapter:
        """The nested loader: the injected one, ``dlt`` when installed, else DuckDB."""
        if self._inner is not None:
            return self._inner
        dlt_adapter = DltAdapter()
        return dlt_adapter if dlt_adapter.available() else DuckDbAdapter()

    def run(
        self, spec: PipelineSpec, rows: Iterable[Mapping[str, Any]], *, workdir: Path
    ) -> AdapterOutcome:
        """Materialise one asset whose body runs the nested loader."""
        import dagster as dg

        loader = self._loader()
        materialised: dict[str, Any] = {}

        # No return annotation: this module uses ``from __future__ import annotations``, so dagster
        # receives the annotation as the *string* ``"dg.MaterializeResult"`` and cannot resolve the
        # locally imported ``dg``. The asset returns a MaterializeResult without one.
        @dg.asset(name=spec.table_name, group_name=f"paretoplanner_{spec.sink_kind}")
        def _pipeline_asset():
            outcome = loader.run(spec, rows, workdir=workdir)
            materialised["outcome"] = outcome
            return dg.MaterializeResult(
                metadata={
                    "rows_loaded": outcome.rows_loaded,
                    "bytes_loaded": outcome.bytes_loaded,
                    "destination": outcome.destination,
                    "loader": loader.key,
                }
            )

        result = dg.materialize([_pipeline_asset])
        if not result.success:
            raise RuntimeError(f"dagster materialization failed for asset {spec.table_name!r}")
        materialization = result.asset_materializations_for_node(spec.table_name)[0]
        meta = {key: value.value for key, value in materialization.metadata.items()}
        outcome = materialised["outcome"]
        return AdapterOutcome(
            rows_loaded=int(meta.get("rows_loaded", outcome.rows_loaded)),
            bytes_loaded=int(meta.get("bytes_loaded", outcome.bytes_loaded)),
            destination=str(meta.get("destination", outcome.destination)),
            engine_elapsed_s=outcome.engine_elapsed_s,
            columns=outcome.columns,
            notes=f"dagster {_distribution_version(self.distribution)} over {loader.key}",
        )


class BigQueryAdapter:
    """Google BigQuery: query a warehouse table in, load rows out.

    **Probing never touches the network.** :meth:`probe` reports the installed version and whether
    credentials are configured by looking for ``GOOGLE_APPLICATION_CREDENTIALS`` / the ADC file. Any
    actual job (``query_and_wait``, ``load_table_from_file``) is a live operation and must be gated by
    the caller — a probe that silently authenticated would be a network call disguised as a check.
    """

    key = "bigquery"
    distribution = "google-cloud-bigquery"
    source_kinds: tuple[SourceKind, ...] = ("bigquery",)
    sink_kinds: tuple[SinkKind, ...] = ("bigquery",)

    #: Default ADC file location the ``gcloud auth application-default login`` command writes.
    ADC_PATH = "~/.config/gcloud/application_default_credentials.json"

    def available(self) -> bool:
        """Client library installed."""
        return _distribution_version(self.distribution) is not None

    def supports(self, spec: PipelineSpec) -> bool:
        """BigQuery source and sink, a declared destination, and no ``merge``.

        A read-only declaration (empty ``sink_ref``) is refused: ``run_etl`` measures a *load*, so reporting
        rows that were only read would stamp ``provenance="measured"`` on work that never happened.
        """
        if spec.write_disposition == "merge":
            return False
        if spec.transform_sql is not None:
            return False
        if not spec.sink_ref:
            return False
        return spec.source_kind in self.source_kinds and spec.sink_kind in self.sink_kinds

    @staticmethod
    def credentials_configured() -> bool:
        """Whether ADC looks configured, by filesystem inspection only (no metadata-server call)."""
        if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
            return True
        return Path(os.path.expanduser(BigQueryAdapter.ADC_PATH)).is_file()

    def probe(self) -> AdapterProbe:
        """Installed version, job APIs bound, and credential *presence* (never a network round-trip)."""
        version = _distribution_version(self.distribution)
        if version is None:
            return AdapterProbe(
                adapter=self.key,
                distribution=self.distribution,
                version=None,
                available=False,
                notes="install the [data] extra: pip install 'paretoplanner[data]'",
            )
        creds = self.credentials_configured()
        return AdapterProbe(
            adapter=self.key,
            distribution=self.distribution,
            version=version,
            available=creds,
            capabilities=("query_and_wait", "load_table_from_file", "query_job_config"),
            notes="" if creds else "application default credentials not found (jobs would fail auth)",
        )

    def _client(self) -> Any:
        """Construct a client; credential resolution failure surfaces as a named error."""
        from google.cloud import bigquery

        project = os.environ.get("GOOGLE_CLOUD_PROJECT") or None
        try:
            return bigquery.Client(project=project)
        except Exception as exc:  # noqa: BLE001 - re-raised with a named reason
            raise DataPlaneAdapterUnavailable(
                "missing_credentials",
                engine=self.key,
                detail=f"BigQuery client could not resolve credentials: {type(exc).__name__}",
            ) from exc

    def run(
        self, spec: PipelineSpec, rows: Iterable[Mapping[str, Any]], *, workdir: Path
    ) -> AdapterOutcome:
        """Read with ``query_and_wait`` (bounded wait), then load the (transformed) rows back.

        ``Client.query(...).result()`` is avoided deliberately: when a ``jobs.getQueryResults`` response
        is lost the client has no read timeout and can block indefinitely, which a batch ETL stage
        cannot tolerate.
        """
        from google.cloud import bigquery

        client = self._client()
        query_job_config = bigquery.QueryJobConfig()
        iterator = client.query_and_wait(
            spec.source_ref, job_config=query_job_config, location=os.environ.get("BIGQUERY_LOCATION")
        )
        payload = [dict(row.items()) for row in iterator]
        bytes_in = len(json.dumps(payload, default=str).encode())
        # An empty ``sink_ref`` means read-only: no fully-qualified destination was declared, so the
        # adapter must not invent one (a load into a bare table name would fail at the API, after the
        # query had already been billed).
        destination = spec.sink_ref or "(read-only)"
        if spec.sink_kind == "bigquery" and spec.sink_ref:
            # ``merge`` is refused in ``supports()`` rather than mapped onto ``WRITE_APPEND``: an upsert
            # that silently becomes an append duplicates rows, which is worse than refusing.
            load_config = bigquery.LoadJobConfig(
                source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
                write_disposition=(
                    "WRITE_TRUNCATE" if spec.write_disposition == "replace" else "WRITE_APPEND"
                ),
                autodetect=True,
            )
            buffer = "".join(json.dumps(row, default=str) + "\n" for row in payload).encode()
            import io

            client.load_table_from_file(io.BytesIO(buffer), destination, job_config=load_config).result(
                timeout=600
            )
        columns = tuple(payload[0].keys()) if payload else ()
        return AdapterOutcome(
            rows_loaded=len(payload),
            bytes_loaded=bytes_in,
            destination=destination,
            engine_elapsed_s=None,
            columns=columns,
            notes=f"bigquery {_distribution_version(self.distribution)}; read via query_and_wait",
        )


def _payload_bytes(connection: Any, spec: PipelineSpec) -> int:
    """Serialised size of one table, in bytes — the honest stand-in for "bytes this run wrote".

    ``COPY … TO``/``ATTACH`` write pages, so the file is shared across runs and tables. Measuring the table
    itself keeps ``mb_per_s`` a property of the data, not of history.

    Args:
        connection: Open DuckDB connection holding ``spec.table_name``.
        spec: The declaration, for the table name (and the write disposition, which decides whether the
            table is this run's alone).

    Returns:
        Byte size of the table's payload, or ``0`` when it cannot be measured.
    """
    try:
        row = connection.execute(
            f"SELECT sum(length(CAST(to_json(t) AS VARCHAR))) FROM {spec.table_name} AS t"
        ).fetchone()
        return int(row[0] or 0) if row else 0
    except Exception:  # noqa: BLE001 - measurement must not fail the run
        return 0


class DuckDbAdapter:
    """The no-framework baseline: ``duckdb`` reads the source, ``COPY`` writes the sink.

    This is what runs when neither ``dlt`` nor Dagster is installed, so the seam degrades to a real
    implementation instead of an error. It also serves as the reference against which a framework
    adapter's overhead can be compared.
    """

    key = "duckdb"
    distribution = "duckdb"
    source_kinds: tuple[SourceKind, ...] = ("iterable", "filesystem")
    sink_kinds: tuple[SinkKind, ...] = ("duckdb", "filesystem")

    def available(self) -> bool:
        """``duckdb`` installed."""
        return _distribution_version(self.distribution) is not None

    def supports(self, spec: PipelineSpec) -> bool:
        """Iterable/filesystem sources into DuckDB or a file lake.

        ``merge`` is refused: this baseline has no upsert. ``append`` is implemented for a DuckDB sink
        (``INSERT INTO`` an existing table) and for a lake (a new file per run, which is what append means
        for a file lake); a ``replace`` truncates or overwrites.

        A filesystem source is only accepted for a suffix this adapter can actually read, and an iterable
        source requires ``pyarrow`` — claiming either without the capability turned into a misparse or a
        ``ModuleNotFoundError`` at run time.
        """
        if spec.source_kind not in self.source_kinds or spec.sink_kind not in self.sink_kinds:
            return False
        if spec.write_disposition == "merge":
            return False
        if spec.source_kind == "filesystem":
            return _filesystem_suffix(spec.source_ref) in _DUCKDB_FILE_READERS
        return _distribution_version("pyarrow") is not None

    def probe(self) -> AdapterProbe:
        """Installed version plus the copy formats bound."""
        version = _distribution_version(self.distribution)
        if version is None:
            return AdapterProbe(
                adapter=self.key,
                distribution=self.distribution,
                version=None,
                available=False,
                notes="install the [data] extra: pip install 'paretoplanner[data]'",
            )
        return AdapterProbe(
            adapter=self.key,
            distribution=self.distribution,
            version=version,
            available=True,
            capabilities=("read_parquet", "read_csv_auto", "copy_to_parquet", "create_table"),
        )

    def run(
        self, spec: PipelineSpec, rows: Iterable[Mapping[str, Any]], *, workdir: Path
    ) -> AdapterOutcome:
        """Register the rows (or the source files) and copy them to the declared sink."""
        if not self.supports(spec):
            raise DataPlaneAdapterUnavailable(
                "unsupported_declaration",
                engine=self.key,
                detail=f"{spec.describe()} is outside this baseline's capability",
            )
        import duckdb

        con = duckdb.connect()
        try:
            if spec.source_kind == "filesystem":
                reader = _DUCKDB_FILE_READERS.get(_filesystem_suffix(spec.source_ref))
                if reader is None:
                    raise DataPlaneAdapterUnavailable(
                        "unsupported_declaration",
                        engine=self.key,
                        detail=(
                            f"cannot read {spec.source_ref!r}; supported suffixes: "
                            f"{sorted(_DUCKDB_FILE_READERS)}"
                        ),
                    )
                con.execute(
                    f"CREATE OR REPLACE TABLE {spec.table_name} AS SELECT * FROM {reader}(?)",
                    [spec.source_ref],
                )
            else:
                payload = [dict(row) for row in rows]
                if payload:
                    import pyarrow as pa

                    con.register("incoming", pa.Table.from_pylist(payload))
                    con.execute(
                        f"CREATE OR REPLACE TABLE {spec.table_name} AS SELECT * FROM incoming"
                    )
                else:
                    # Nothing to load: build the empty shape so the engagement gate reports 0 rows
                    # rather than raising on a missing table.
                    con.execute(f"CREATE OR REPLACE TABLE {spec.table_name} (empty INTEGER)")
            if spec.transform_sql:
                con.execute(spec.transform_sql.replace("{{table}}", spec.table_name))
                con.execute(f"CREATE OR REPLACE TABLE {spec.table_name} AS SELECT * FROM transformed")
            rows_loaded = int(
                con.execute(f"SELECT count(*) FROM {spec.table_name}").fetchone()[0]
            )
            columns = tuple(
                str(r[0])
                for r in con.execute(f"DESCRIBE SELECT * FROM {spec.table_name}").fetchall()
            )
            if spec.sink_kind == "duckdb":
                destination = spec.sink_ref or str(workdir / f"{spec.table_name}.duckdb")
                con.execute(f"ATTACH '{destination}' AS sink_db")
                if spec.write_disposition == "append":
                    exists = con.execute(
                        "SELECT count(*) FROM information_schema.tables "
                        "WHERE table_name = ? AND table_catalog = 'sink_db'",
                        [spec.table_name],
                    ).fetchone()[0]
                    if exists:
                        con.execute(
                            f"INSERT INTO sink_db.{spec.table_name} SELECT * FROM {spec.table_name}"
                        )
                    else:
                        con.execute(
                            f"CREATE TABLE sink_db.{spec.table_name} AS SELECT * FROM {spec.table_name}"
                        )
                else:
                    con.execute(
                        f"CREATE OR REPLACE TABLE sink_db.{spec.table_name} AS "
                        f"SELECT * FROM {spec.table_name}"
                    )
                con.execute("DETACH sink_db")
            else:
                bucket = Path(spec.sink_ref or str(workdir / "lake"))
                bucket.mkdir(parents=True, exist_ok=True)
                # ``append`` must not overwrite: each run gets its own file, named by start time.
                suffix = f".{time.time_ns()}" if spec.write_disposition == "append" else ""
                destination = str(bucket / f"{spec.table_name}{suffix}.{spec.file_format}")
                fmt = {"parquet": "PARQUET", "csv": "CSV", "jsonl": "JSON"}.get(
                    spec.file_format, "PARQUET"
                )
                con.execute(f"COPY {spec.table_name} TO '{destination}' (FORMAT {fmt})")
            # The payload this run wrote, not the size of the database file: on an ``append`` the file also
            # holds every earlier run and other tables, which would inflate ``mb_per_s`` for ever.
            size_bytes = _payload_bytes(con, spec)
        finally:
            con.close()
        return AdapterOutcome(
            rows_loaded=rows_loaded,
            bytes_loaded=size_bytes,
            destination=destination,
            engine_elapsed_s=None,
            columns=columns,
            notes=f"duckdb {_distribution_version(self.distribution)} baseline (no framework)",
        )


#: Registry of data-plane adapters, in resolution order (framework first, baseline last).
ADAPTERS: tuple[DataPlaneAdapter, ...] = (
    DltAdapter(),
    DagsterAdapter(),
    BigQueryAdapter(),
    DuckDbAdapter(),
)

#: Adapters keyed by ``PipelineSpec.engine``.
_ADAPTERS_BY_KEY: Mapping[str, DataPlaneAdapter] = {adapter.key: adapter for adapter in ADAPTERS}


def available_adapters() -> tuple[str, ...]:
    """Adapter keys whose backing distribution is installed."""
    return tuple(adapter.key for adapter in ADAPTERS if adapter.available())


def adapter_availability() -> dict[str, bool]:
    """Report, per adapter key, whether it can run here (mirrors ``describe_integrations``)."""
    return {adapter.key: adapter.available() for adapter in ADAPTERS}


def describe_adapters() -> dict[str, str]:
    """One audit string per adapter, for logs and the dossier."""
    return {adapter.key: adapter.probe().describe for adapter in ADAPTERS}


def resolve_adapter(engine: str, spec: PipelineSpec | None = None) -> DataPlaneAdapter:
    """Return the adapter for ``engine``, failing closed with the candidate list.

    Args:
        engine: Adapter key declared on :class:`~paretoplanner.dataplane.spec.PipelineSpec`.
        spec: Declaration to validate against, when the caller has one.

    Returns:
        The registered, installed adapter.

    Raises:
        DataPlaneAdapterUnavailable: ``unknown_engine`` when the key is not registered,
            ``not_installed`` when the distribution is absent, or ``unsupported_declaration`` when the
            adapter cannot execute the declaration.
    """
    if engine not in _ADAPTERS_BY_KEY:
        raise DataPlaneAdapterUnavailable(
            "unknown_engine", engine=engine, candidates=available_adapters()
        )
    adapter = _ADAPTERS_BY_KEY[engine]
    if not adapter.available():
        raise DataPlaneAdapterUnavailable(
            "not_installed",
            engine=engine,
            candidates=available_adapters(),
            detail=f"distribution {adapter.distribution!r} is not installed",
        )
    if spec is not None and not adapter.supports(spec):
        raise DataPlaneAdapterUnavailable(
            "unsupported_declaration",
            engine=engine,
            candidates=available_adapters(),
            detail=f"{engine!r} declined {spec.describe()}",
        )
    return adapter


__all__ = [
    "ADAPTERS",
    "AdapterOutcome",
    "AdapterProbe",
    "BigQueryAdapter",
    "DagsterAdapter",
    "DataPlaneAdapter",
    "DataPlaneAdapterUnavailable",
    "DltAdapter",
    "DuckDbAdapter",
    "adapter_availability",
    "available_adapters",
    "describe_adapters",
    "resolve_adapter",
]
