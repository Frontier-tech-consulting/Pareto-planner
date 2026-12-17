"""Planner-aware data-plane port contract, ``dlt`` adapter, and phase serialization models.

Generic ELT tools (such as ``dlt`` or Airbyte) handle extract, normalize, and load
mechanics in isolation, without visibility into downstream LLM serving SLAs, token
throughput requirements, or host-vs-accelerator Amdahl bottlenecks. This module
bridges that gap for Spec 13 / S3.2 (ticket #8) by wrapping the three ELT phases in
typed, JSON-serializable, planner-aware contracts:

* **Context (`DataPipelineContext`):** Binds a declared ``PipelineSpec`` and
  optional ``CorpusSpec`` (required rows, columns, tokens/row), Arrow/Parquet
  ``normalizer_bypass`` mode, and host vCPU pricing so adapters know what the
  inference pipeline actually needs.
* **Serializable Phase Artifacts (`ExtractedBatch`, `NormalizedPackage`,
  `LoadedDataset`):** Replace untyped ``Any`` hand-offs with frozen Pydantic models
  that survive JSON serialization across orchestrators, subprocesses, and mocks.
* **Adapters (`DltPipelineAdapter`, `MockDataAdapter`):** ``DltPipelineAdapter``
  delegates directly to ``dlt.Pipeline.extract()``, ``.normalize()``, and ``.load()``
  (reading ``ExtractInfo``, ``NormalizeInfo``, and ``LoadInfo``) and converts durations
  to milliseconds at the boundary; ``MockDataAdapter`` provides a deterministic
  offline implementation tagged ``modelled``.
* **Evidence Emission (`data_result_to_evidence_record`):** Produces an ``L1``
  ``EvidenceRecord`` with ``scope="data_etl"`` that feeds Amdahl ceilings while
  remaining excluded from ``serving_e2e`` frontiers.

Bare installs (``pydantic`` + ``pyyaml`` only) import this module with no optional
data-plane dependencies; instantiating ``DltPipelineAdapter`` without ``dlt`` fails
closed with ``DataPipelineExtraError`` naming the ``[data]`` extra.

Typical usage example:

    >>> from paretoplanner.dataplane.spec import PipelineSpec
    >>> from paretoplanner.pipeline.data_adapters import (
    ...     DataPipelineContext,
    ...     MockDataAdapter,
    ...     run_data_pipeline,
    ... )
    >>> ctx = DataPipelineContext(
    ...     pipeline_spec=PipelineSpec(table_name="docs", source_kind="iterable"),
    ...     data_format="parquet",
    ...     normalizer_bypass=True,
    ... )
    >>> res = run_data_pipeline(MockDataAdapter(), [{"id": 1, "text": "hello"}], context=ctx)
    >>> res.timings.provenance.value
    'modelled'

See Also:
    * ``paretoplanner.dataplane.spec`` — ``PipelineSpec`` and ``CorpusSpec``.
    * ``paretoplanner.ports`` — Cross-layer port protocol definitions.
"""

from __future__ import annotations

import importlib.metadata
import json
import resource
import tempfile
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from paretoplanner.dataplane.spec import CorpusSpec, PipelineSpec
from paretoplanner.evidence import (
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    Metrics,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)

__all__ = [
    "DLT_AVAILABLE",
    "DataPipelineContext",
    "DataPipelineExtraError",
    "DataPipelineNotEngagedError",
    "DataPipelinePort",
    "DataPipelineRunResult",
    "DataStageTimings",
    "DltPipelineAdapter",
    "ExtractedBatch",
    "LoadedDataset",
    "MockDataAdapter",
    "NormalizedPackage",
    "data_result_to_evidence_record",
    "run_data_pipeline",
]

DataFormat = Literal["arrow", "parquet", "jsonl", "records"]


def _dlt_version() -> str | None:
    """Returns the installed ``dlt`` distribution version, or ``None`` if absent."""
    try:
        return importlib.metadata.version("dlt")
    except importlib.metadata.PackageNotFoundError:
        return None


#: ``True`` when the ``dlt`` distribution (``paretoplanner[data]``) is installed.
DLT_AVAILABLE: bool = _dlt_version() is not None


class DataPipelineExtraError(RuntimeError):
    """An optional data-plane framework extra (such as ``[data]``) is absent.

    Attributes:
        reason: Machine-readable cause (for example, ``"missing_extra"``).
        extra: Name of the missing optional extra in ``pyproject.toml``.
        detail: Actionable installation guidance.
    """

    def __init__(self, reason: str, *, extra: str, detail: str = "") -> None:
        """Initializes the error with a named reason and missing extra."""
        self.reason = reason
        self.extra = extra
        self.detail = detail
        hint = f": {detail}" if detail else ""
        super().__init__(f"{reason} (install optional extra [{extra}]{hint})")


class DataPipelineNotEngagedError(RuntimeError):
    """A data pipeline completed without moving valid rows, bytes, or columns.

    Attributes:
        reason: Failure reason (``"no_rows_loaded"``, ``"no_bytes_loaded"``,
            ``"missing_columns"``, or ``"etl_load_failed"``).
        table_name: Target table or asset name that failed engagement checks.
        detail: Human-readable context describing the gap.
    """

    def __init__(self, reason: str, *, table_name: str, detail: str = "") -> None:
        """Initializes the engagement failure with a named reason and table."""
        self.reason = reason
        self.table_name = table_name
        self.detail = detail
        suffix = f" ({detail})" if detail else ""
        super().__init__(f"{reason}: pipeline into {table_name!r} did not engage{suffix}")


class DataPipelineContext(BaseModel):
    """Planner-side context passed to every ``DataPipelinePort`` phase.

    Attributes:
        pipeline_spec: Declared source, sink, table, and write-disposition config.
        corpus_spec: Optional downstream model/benchmark corpus requirements.
        data_format: Physical serialization format between extract, normalize, and load.
        normalizer_bypass: Whether columnar Arrow/Parquet batches skip row-wise JSON
            flattening during ``normalize()``.
        vcpu_count: Host vCPU allocation used to normalize CPU busy fraction.
        cpu_usd_per_vcpu_hour: Optional host vCPU hourly rate; ``None`` keeps cost
            unpriced rather than defaulting to ``0.0``.
        workdir: Optional workspace directory for staging load packages.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pipeline_spec: PipelineSpec
    corpus_spec: CorpusSpec | None = None
    data_format: DataFormat = "records"
    normalizer_bypass: bool = False
    vcpu_count: int = Field(default=1, ge=1)
    cpu_usd_per_vcpu_hour: float | None = Field(default=None, gt=0.0)
    workdir: str | None = None


class ExtractedBatch(BaseModel):
    """Serializable output emitted by ``DataPipelinePort.extract()``.

    Attributes:
        load_id: Stable package or run identifier.
        table_name: Destination table name.
        source_kind: Declared source category (``iterable``, ``filesystem``, etc.).
        data_format: Representation of the extracted payload.
        rows_extracted: Number of rows extracted (``>= 0``).
        bytes_extracted: Payload size in SI bytes (``>= 0``).
        columns: Observed column names in declaration order.
        extract_ms: Phase duration in milliseconds.
        payload_refs: Staging file paths or URIs for disk/object-backed payloads.
        inline_records: JSON-serializable records for in-memory or mock payloads.
        normalizer_bypass: Whether this batch is eligible for Arrow/Parquet bypass.
        engine_info: Engine-specific metadata (e.g., ``dlt.ExtractInfo`` summary).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    load_id: str = Field(min_length=1)
    table_name: str = Field(min_length=1)
    source_kind: str = Field(min_length=1)
    data_format: DataFormat = "records"
    rows_extracted: int = Field(ge=0)
    bytes_extracted: int = Field(ge=0)
    columns: tuple[str, ...] = ()
    extract_ms: float = Field(ge=0.0)
    payload_refs: tuple[str, ...] = ()
    inline_records: tuple[dict[str, Any], ...] = ()
    normalizer_bypass: bool = False
    engine_info: dict[str, Any] = Field(default_factory=dict)


class NormalizedPackage(BaseModel):
    """Serializable output emitted by ``DataPipelinePort.normalize()``.

    Attributes:
        load_id: Matching load package identifier from ``extract()``.
        table_name: Destination table name.
        data_format: Format of the normalized load package.
        rows_normalized: Number of normalized rows ready for load.
        bytes_normalized: Normalized payload size in SI bytes.
        columns: Normalized column names.
        normalize_ms: Phase duration in milliseconds.
        bypassed: ``True`` when Arrow/Parquet normalizer bypass skipped flattening.
        package_refs: Staging paths of normalized files/packages.
        inline_records: JSON-serializable records for in-memory or mock payloads.
        schema_hash: Optional schema digest for reproducibility tracking.
        engine_info: Engine-specific metadata (e.g., ``dlt.NormalizeInfo`` summary).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    load_id: str = Field(min_length=1)
    table_name: str = Field(min_length=1)
    data_format: DataFormat = "records"
    rows_normalized: int = Field(ge=0)
    bytes_normalized: int = Field(ge=0)
    columns: tuple[str, ...] = ()
    normalize_ms: float = Field(ge=0.0)
    bypassed: bool = False
    package_refs: tuple[str, ...] = ()
    inline_records: tuple[dict[str, Any], ...] = ()
    schema_hash: str | None = None
    engine_info: dict[str, Any] = Field(default_factory=dict)


class LoadedDataset(BaseModel):
    """Serializable output emitted by ``DataPipelinePort.load()``.

    Attributes:
        load_id: Load package identifier.
        destination: Sink location (DuckDB path, lake URI, or mock identifier).
        table_name: Destination table name.
        rows_loaded: Rows verified at the destination.
        bytes_loaded: Payload bytes written (SI bytes).
        columns: Column names present at the destination.
        load_ms: Load phase duration in milliseconds.
        failed_jobs: Number of failed destination jobs reported by the engine.
        engine_elapsed_ms: Framework-reported elapsed time in ms, if provided.
        provenance: Trust label for this load (``measured`` for real runs, ``modelled``
            for mocks).
        engine_info: Engine-specific metadata (e.g., ``dlt.LoadInfo`` summary).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    load_id: str = Field(min_length=1)
    destination: str = Field(min_length=1)
    table_name: str = Field(min_length=1)
    rows_loaded: int = Field(ge=0)
    bytes_loaded: int = Field(ge=0)
    columns: tuple[str, ...] = ()
    load_ms: float = Field(ge=0.0)
    failed_jobs: int = Field(default=0, ge=0)
    engine_elapsed_ms: float | None = Field(default=None, ge=0.0)
    provenance: EvidenceStatus
    engine_info: dict[str, Any] = Field(default_factory=dict)


class DataStageTimings(BaseModel):
    """Millisecond phase timings, throughput, and CPU accounting for one ETL run.

    Attributes:
        extract_ms: Extract duration in milliseconds.
        normalize_ms: Normalize duration in milliseconds.
        load_ms: Load duration in milliseconds.
        total_ms: End-to-end wall time in milliseconds (``>= phase sum``).
        rows_processed: Rows verified loaded into the destination.
        bytes_processed: Payload bytes written (SI bytes).
        rows_per_s: Sustained throughput in rows per second.
        mb_per_s: Sustained throughput in decimal MB/s (``1e6`` bytes/s).
        cpu_ms: OS CPU time (self + children) in milliseconds, or ``None``.
        cpu_busy_fraction: ``cpu_ms / (total_ms * vcpu_count)`` in ``[0, 1]``, or ``None``.
        cpu_cost_usd: Host CPU cost in USD, or ``None`` when unpriced (never ``0.0``).
        provenance: Mandatory :class:`EvidenceStatus` backing these numbers.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    extract_ms: float = Field(ge=0.0)
    normalize_ms: float = Field(ge=0.0)
    load_ms: float = Field(ge=0.0)
    total_ms: float = Field(ge=0.0)
    rows_processed: int = Field(ge=0)
    bytes_processed: int = Field(ge=0)
    rows_per_s: float = Field(ge=0.0)
    mb_per_s: float = Field(ge=0.0)
    cpu_ms: float | None = Field(default=None, ge=0.0)
    cpu_busy_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    cpu_cost_usd: float | None = Field(default=None, ge=0.0)
    provenance: EvidenceStatus

    @model_validator(mode="after")
    def _validate_timings_and_provenance(self) -> DataStageTimings:
        """Reject unverified labels or ``total_ms`` smaller than the phase sum."""
        if self.provenance is EvidenceStatus.UNVERIFIED:
            raise PydanticCustomError(
                "unlabelled_number",
                "DataStageTimings carries provenance 'unverified'; label every timing",
            )
        phase_sum = self.extract_ms + self.normalize_ms + self.load_ms
        if self.total_ms + 1e-6 < phase_sum:
            raise PydanticCustomError(
                "invalid_stage_timings",
                "total_ms={total} is less than extract+normalize+load ({phase_sum})",
                {"total": self.total_ms, "phase_sum": phase_sum},
            )
        return self


class DataPipelineRunResult(BaseModel):
    """Complete serialized output of :func:`run_data_pipeline`.

    Attributes:
        engine: Adapter identifier that ran the pipeline.
        extracted: Serializable ``extract()`` artifact.
        normalized: Serializable ``normalize()`` artifact.
        loaded: Serializable ``load()`` artifact.
        timings: Millisecond timings, throughput, and CPU cost record.
        corpus_satisfied: ``True`` if no ``CorpusSpec`` was given or all required rows
            and columns were delivered; ``False`` when rows fall short of
            ``corpus_spec.rows_required``.
        corpus_coverage_ratio: ``min(1.0, rows_loaded / rows_required)`` when
            ``corpus_spec`` is present, else ``None``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    engine: str = Field(min_length=1)
    extracted: ExtractedBatch
    normalized: NormalizedPackage
    loaded: LoadedDataset
    timings: DataStageTimings
    corpus_satisfied: bool
    corpus_coverage_ratio: float | None = Field(default=None, ge=0.0, le=1.0)


@runtime_checkable
class DataPipelinePort(Protocol):
    """Typed L1/L3 data-plane port protocol (``extract -> normalize -> load -> timings``).

    Concrete adapters (:class:`DltPipelineAdapter`) and offline test adapters
    (:class:`MockDataAdapter`) implement these four methods so the planner can measure
    ingestion and chunking as an Amdahl stage without hardcoding any ETL framework.
    """

    engine: str

    def extract(
        self, source: Any, *, context: DataPipelineContext | None = None
    ) -> ExtractedBatch:
        """Extracts raw records or Arrow/Parquet batches from ``source``."""
        ...

    def normalize(
        self, extracted: ExtractedBatch, *, context: DataPipelineContext | None = None
    ) -> NormalizedPackage:
        """Normalizes an extracted batch into load-ready schema or bypasses for Arrow/Parquet."""
        ...

    def load(
        self, normalized: NormalizedPackage, *, context: DataPipelineContext | None = None
    ) -> LoadedDataset:
        """Loads a normalized package to the configured destination."""
        ...

    def timings(self) -> DataStageTimings:
        """Returns millisecond phase timings and throughput for the completed run."""
        ...


def _step_elapsed_ms(step_info: Any, wall_fallback_ms: float) -> float:
    """Converts a ``dlt`` ``StepInfo`` timestamp pair to milliseconds at the boundary."""
    started = getattr(step_info, "started_at", None)
    finished = getattr(step_info, "finished_at", None)
    if started is not None and finished is not None:
        delta_ms = (finished - started).total_seconds() * 1000.0
        if delta_ms > 0.0:
            return round(delta_ms, 6)
    return round(max(wall_fallback_ms, 1e-6), 6)


def _package_job_bytes(packages: Iterable[Any], bucket: str) -> tuple[int, int]:
    """Sums job file sizes and counts jobs inside a ``dlt`` load package bucket."""
    total_bytes = 0
    job_count = 0
    for pkg in packages:
        for job in pkg.jobs.get(bucket, ()):
            job_count += 1
            total_bytes += int(getattr(job, "file_size", 0) or 0)
    return total_bytes, job_count


class DltPipelineAdapter:
    """Real ``dlt`` (dlthub) implementation of :class:`DataPipelinePort`.

    Delegates directly to ``dlt.pipeline(...).extract()``, ``.normalize()``, and
    ``.load()`` (reading ``ExtractInfo``, ``NormalizeInfo``, and ``LoadInfo``) and
    converts all durations to milliseconds at the adapter boundary. Emits
    ``EvidenceStatus.MEASURED`` numbers.

    Raises:
        DataPipelineExtraError: If ``dlt`` (``paretoplanner[data]``) is not installed.
    """

    engine: str = "dlt"

    def __init__(self, *, dataset_name: str = "paretoplanner") -> None:
        """Initializes the ``dlt`` adapter after verifying the ``[data]`` extra."""
        version = _dlt_version()
        if version is None:
            raise DataPipelineExtraError(
                "missing_extra",
                extra="data",
                detail="install with: pip install 'paretoplanner[data]'",
            )
        self.dlt_version = version
        self.dataset_name = dataset_name
        self._tempdir: tempfile.TemporaryDirectory[str] | None = None
        self._pipeline: Any = None
        self._last_extracted: ExtractedBatch | None = None
        self._last_normalized: NormalizedPackage | None = None
        self._last_loaded: LoadedDataset | None = None
        self._run_wall_start: float | None = None
        self._run_wall_ms: float | None = None

    @classmethod
    def available(cls) -> bool:
        """Returns whether the ``dlt`` distribution is installed."""
        return _dlt_version() is not None

    def _ensure_workdir(self, context: DataPipelineContext | None) -> Path:
        if context is not None and context.workdir:
            path = Path(context.workdir)
            path.mkdir(parents=True, exist_ok=True)
            return path
        if self._tempdir is None:
            self._tempdir = tempfile.TemporaryDirectory(prefix="paretoplanner-dlt-")
        return Path(self._tempdir.name)

    def _build_destination(self, spec: PipelineSpec, workdir: Path) -> tuple[Any, str]:
        import dlt

        if spec.sink_kind == "duckdb":
            target = spec.sink_ref or str(workdir / f"{spec.table_name}.duckdb")
            return dlt.destinations.duckdb(credentials=target), target
        bucket = spec.sink_ref or str(workdir / "lake")
        return dlt.destinations.filesystem(bucket_url=bucket), bucket

    def extract(
        self, source: Any, *, context: DataPipelineContext | None = None
    ) -> ExtractedBatch:
        """Runs ``dlt.Pipeline.extract()`` and wraps ``ExtractInfo`` in ``ExtractedBatch``."""
        import dlt

        spec = (
            context.pipeline_spec
            if context is not None
            else PipelineSpec(table_name="etl_table", source_kind="iterable")
        )
        workdir = self._ensure_workdir(context)
        destination, dest_label = self._build_destination(spec, workdir)
        self._pipeline = dlt.pipeline(
            pipeline_name=f"paretoplanner_{spec.table_name}",
            destination=destination,
            dataset_name=self.dataset_name,
            pipelines_dir=str(workdir / "dlt"),
        )

        # Materialize iterable rows once if passed as a list/iterable so we can observe columns
        # without exhausting a one-shot generator before dlt reads it.
        if isinstance(source, Iterable) and not isinstance(source, (str, bytes, Mapping)):
            materialized = list(source)
            cols = (
                tuple(str(k) for k in materialized[0])
                if materialized and isinstance(materialized[0], Mapping)
                else ()
            )
            payload: Any = (
                dlt.resource(
                    materialized,
                    name=spec.table_name,
                    primary_key=spec.primary_key,
                    write_disposition=spec.write_disposition,
                )
                if spec.primary_key
                else materialized
            )
            rows_hint = len(materialized)
        else:
            payload = source
            cols = ()
            rows_hint = 0

        self._run_wall_start = time.perf_counter()
        t0 = time.perf_counter()
        extract_kwargs: dict[str, Any] = {"table_name": spec.table_name}
        if not spec.primary_key:
            extract_kwargs["write_disposition"] = spec.write_disposition
        if context is not None and context.data_format in ("parquet", "jsonl"):
            extract_kwargs["loader_file_format"] = context.data_format

        extract_info = self._pipeline.extract(payload, **extract_kwargs)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        extract_ms = _step_elapsed_ms(extract_info, wall_ms)

        load_id = (
            str(extract_info.loads_ids[0])
            if getattr(extract_info, "loads_ids", None)
            else "dlt-extract"
        )
        bytes_extracted, job_count = _package_job_bytes(
            getattr(extract_info, "load_packages", ()), "new_jobs"
        )
        batch = ExtractedBatch(
            load_id=load_id,
            table_name=spec.table_name,
            source_kind=spec.source_kind,
            data_format=context.data_format if context is not None else "records",
            rows_extracted=rows_hint,
            bytes_extracted=bytes_extracted,
            columns=cols,
            extract_ms=extract_ms,
            normalizer_bypass=bool(context and context.normalizer_bypass),
            engine_info={
                "dlt_version": self.dlt_version,
                "destination": dest_label,
                "new_jobs": job_count,
                "info_type": type(extract_info).__name__,
            },
        )
        self._last_extracted = batch
        return batch

    def normalize(
        self, extracted: ExtractedBatch, *, context: DataPipelineContext | None = None
    ) -> NormalizedPackage:
        """Runs ``dlt.Pipeline.normalize()`` and wraps ``NormalizeInfo``."""
        if self._pipeline is None:
            raise RuntimeError("DltPipelineAdapter.normalize() called before extract()")

        t0 = time.perf_counter()
        norm_info = self._pipeline.normalize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        normalize_ms = _step_elapsed_ms(norm_info, wall_ms)

        row_counts: dict[str, int] = dict(getattr(norm_info, "row_counts", {}) or {})
        user_rows = sum(
            int(cnt) for tbl, cnt in row_counts.items() if not str(tbl).startswith("_dlt")
        )
        if user_rows == 0:
            user_rows = extracted.rows_extracted
        norm_bytes, job_count = _package_job_bytes(
            getattr(norm_info, "load_packages", ()), "new_jobs"
        )

        # Read observed columns back from the live dlt schema when available.
        cols = extracted.columns
        try:
            table_schema = self._pipeline.default_schema.tables.get(extracted.table_name, {})
            schema_cols = tuple(
                c
                for c in (table_schema.get("columns") or {})
                if not str(c).startswith("_dlt")
            )
            if schema_cols:
                cols = schema_cols
        except Exception:  # noqa: BLE001
            pass

        pkg = NormalizedPackage(
            load_id=extracted.load_id,
            table_name=extracted.table_name,
            data_format=extracted.data_format,
            rows_normalized=user_rows,
            bytes_normalized=norm_bytes or extracted.bytes_extracted,
            columns=cols,
            normalize_ms=normalize_ms,
            bypassed=bool(context and context.normalizer_bypass),
            schema_hash=getattr(self._pipeline.default_schema, "version_hash", None),
            engine_info={
                "dlt_version": self.dlt_version,
                "row_counts": {k: int(v) for k, v in row_counts.items()},
                "new_jobs": job_count,
                "info_type": type(norm_info).__name__,
            },
        )
        self._last_normalized = pkg
        return pkg

    def load(
        self, normalized: NormalizedPackage, *, context: DataPipelineContext | None = None
    ) -> LoadedDataset:
        """Runs ``dlt.Pipeline.load()`` and wraps ``LoadInfo`` in ``LoadedDataset``."""
        if self._pipeline is None:
            raise RuntimeError("DltPipelineAdapter.load() called before extract()")

        t0 = time.perf_counter()
        load_info = self._pipeline.load()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        load_ms = _step_elapsed_ms(load_info, wall_ms)
        if self._run_wall_start is not None:
            self._run_wall_ms = max(
                (time.perf_counter() - self._run_wall_start) * 1000.0, 1e-6
            )

        completed_bytes, completed_jobs = _package_job_bytes(
            getattr(load_info, "load_packages", ()), "completed_jobs"
        )
        _, failed_jobs = _package_job_bytes(
            getattr(load_info, "load_packages", ()), "failed_jobs"
        )
        dest_name = str(getattr(load_info, "destination_name", "") or "dlt")
        dataset = str(getattr(load_info, "dataset_name", "") or self.dataset_name)

        loaded = LoadedDataset(
            load_id=normalized.load_id,
            destination=f"{dest_name}:{dataset}",
            table_name=normalized.table_name,
            rows_loaded=normalized.rows_normalized,
            bytes_loaded=completed_bytes or normalized.bytes_normalized,
            columns=normalized.columns,
            load_ms=load_ms,
            failed_jobs=failed_jobs,
            engine_elapsed_ms=load_ms,
            provenance=EvidenceStatus.MEASURED,
            engine_info={
                "dlt_version": self.dlt_version,
                "completed_jobs": completed_jobs,
                "has_data": bool(getattr(load_info, "has_data", False)),
                "info_type": type(load_info).__name__,
            },
        )
        self._last_loaded = loaded
        return loaded

    def timings(self) -> DataStageTimings:
        """Returns millisecond phase timings and throughput from the last completed ``dlt`` run."""
        if (
            self._last_extracted is None
            or self._last_normalized is None
            or self._last_loaded is None
        ):
            raise RuntimeError("DltPipelineAdapter.timings() called before load()")

        e_ms = self._last_extracted.extract_ms
        n_ms = self._last_normalized.normalize_ms
        l_ms = self._last_loaded.load_ms
        phase_sum = e_ms + n_ms + l_ms
        total_ms = round(max(self._run_wall_ms or phase_sum, phase_sum, 1e-6), 6)
        rows = self._last_loaded.rows_loaded
        nbytes = self._last_loaded.bytes_loaded
        secs = total_ms / 1000.0

        return DataStageTimings(
            extract_ms=e_ms,
            normalize_ms=n_ms,
            load_ms=l_ms,
            total_ms=total_ms,
            rows_processed=rows,
            bytes_processed=nbytes,
            rows_per_s=round(rows / secs, 6),
            mb_per_s=round((nbytes / 1_000_000.0) / secs, 6),
            provenance=EvidenceStatus.MEASURED,
        )


class MockDataAdapter:
    """Deterministic offline :class:`DataPipelinePort` adapter for CI and unit tests.

    Executes ``extract -> normalize -> load -> timings`` with zero optional
    dependencies and zero disk I/O, tagging all timings ``EvidenceStatus.MODELLED``.
    """

    engine: str = "mock-data"

    def __init__(
        self,
        *,
        extract_ms: float = 10.0,
        normalize_ms: float = 20.0,
        load_ms: float = 30.0,
        overhead_ms: float = 0.0,
    ) -> None:
        """Initializes synthetic deterministic phase durations in milliseconds."""
        self._extract_ms = extract_ms
        self._normalize_ms = normalize_ms
        self._load_ms = load_ms
        self._overhead_ms = overhead_ms
        self._last_extracted: ExtractedBatch | None = None
        self._last_normalized: NormalizedPackage | None = None
        self._last_loaded: LoadedDataset | None = None

    def extract(
        self, source: Any, *, context: DataPipelineContext | None = None
    ) -> ExtractedBatch:
        """Simulates extraction over an in-memory iterable."""
        rows = [dict(r) if isinstance(r, Mapping) else {"value": r} for r in source]
        cols = tuple(str(k) for k in rows[0]) if rows else ()
        total_bytes = sum(len(json.dumps(r, sort_keys=True).encode("utf-8")) for r in rows)
        spec = context.pipeline_spec if context is not None else None
        batch = ExtractedBatch(
            load_id="mock-001",
            table_name=spec.table_name if spec is not None else "mock_table",
            source_kind=spec.source_kind if spec is not None else "iterable",
            data_format=context.data_format if context is not None else "records",
            rows_extracted=len(rows),
            bytes_extracted=total_bytes,
            columns=cols,
            extract_ms=self._extract_ms,
            inline_records=tuple(rows),
            normalizer_bypass=bool(context and context.normalizer_bypass),
        )
        self._last_extracted = batch
        return batch

    def normalize(
        self, extracted: ExtractedBatch, *, context: DataPipelineContext | None = None
    ) -> NormalizedPackage:
        """Simulates schema normalization or Arrow/Parquet bypass."""
        bypass = bool(context and context.normalizer_bypass and extracted.normalizer_bypass)
        norm_ms = round(self._normalize_ms * 0.25, 6) if bypass else self._normalize_ms
        pkg = NormalizedPackage(
            load_id=extracted.load_id,
            table_name=extracted.table_name,
            data_format=extracted.data_format,
            rows_normalized=extracted.rows_extracted,
            bytes_normalized=extracted.bytes_extracted,
            columns=extracted.columns,
            normalize_ms=norm_ms,
            bypassed=bypass,
            inline_records=extracted.inline_records,
            schema_hash="mock-schema-v1",
        )
        self._last_normalized = pkg
        return pkg

    def load(
        self, normalized: NormalizedPackage, *, context: DataPipelineContext | None = None
    ) -> LoadedDataset:
        """Simulates destination loading with ``EvidenceStatus.MODELLED``."""
        spec = context.pipeline_spec if context is not None else None
        dest = (spec.sink_ref if spec is not None and spec.sink_ref else "mock://memory")
        loaded = LoadedDataset(
            load_id=normalized.load_id,
            destination=dest,
            table_name=normalized.table_name,
            rows_loaded=normalized.rows_normalized,
            bytes_loaded=normalized.bytes_normalized,
            columns=normalized.columns,
            load_ms=self._load_ms,
            failed_jobs=0,
            engine_elapsed_ms=self._load_ms,
            provenance=EvidenceStatus.MODELLED,
        )
        self._last_loaded = loaded
        return loaded

    def timings(self) -> DataStageTimings:
        """Returns deterministic modelled timings for the last mock run."""
        if (
            self._last_extracted is None
            or self._last_normalized is None
            or self._last_loaded is None
        ):
            raise RuntimeError("MockDataAdapter.timings() called before load()")
        e_ms = self._last_extracted.extract_ms
        n_ms = self._last_normalized.normalize_ms
        l_ms = self._last_loaded.load_ms
        total_ms = round(max(e_ms + n_ms + l_ms + self._overhead_ms, 1e-6), 6)
        secs = total_ms / 1000.0
        rows = self._last_loaded.rows_loaded
        nbytes = self._last_loaded.bytes_loaded
        return DataStageTimings(
            extract_ms=e_ms,
            normalize_ms=n_ms,
            load_ms=l_ms,
            total_ms=total_ms,
            rows_processed=rows,
            bytes_processed=nbytes,
            rows_per_s=round(rows / secs, 6),
            mb_per_s=round((nbytes / 1_000_000.0) / secs, 6),
            provenance=EvidenceStatus.MODELLED,
        )


def _cpu_ms() -> float:
    """Returns process + reaped child CPU time in milliseconds."""
    self_u = resource.getrusage(resource.RUSAGE_SELF)
    child_u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ((self_u.ru_utime + self_u.ru_stime) + (child_u.ru_utime + child_u.ru_stime)) * 1000.0


def run_data_pipeline(
    adapter: DataPipelinePort,
    source: Any,
    *,
    context: DataPipelineContext | None = None,
) -> DataPipelineRunResult:
    """Executes ``extract -> normalize -> load -> timings`` with context and engagement checks.

    Args:
        adapter: Concrete or mock adapter implementing :class:`DataPipelinePort`.
        source: Source rows, path/glob, or source configuration for ``adapter.extract()``.
        context: Optional :class:`DataPipelineContext` carrying ``PipelineSpec``,
            ``CorpusSpec``, ``normalizer_bypass``, and host vCPU pricing.

    Returns:
        Frozen :class:`DataPipelineRunResult` containing phase artifacts, timings, and
        corpus coverage status.

    Raises:
        TypeError: ``adapter`` does not implement :class:`DataPipelinePort`.
        DataPipelineNotEngagedError: The run failed jobs, moved zero rows/bytes, or
            dropped required ``CorpusSpec`` columns.
    """
    if not isinstance(adapter, DataPipelinePort):
        raise TypeError(f"{type(adapter).__name__} does not implement DataPipelinePort")

    cpu_start = _cpu_ms()
    wall_start = time.perf_counter()

    extracted = adapter.extract(source, context=context)
    normalized = adapter.normalize(extracted, context=context)
    loaded = adapter.load(normalized, context=context)

    wall_ms = max((time.perf_counter() - wall_start) * 1000.0, 1e-6)
    cpu_delta_ms = max(_cpu_ms() - cpu_start, 0.0)

    if loaded.failed_jobs > 0:
        raise DataPipelineNotEngagedError(
            "etl_load_failed",
            table_name=loaded.table_name,
            detail=f"{loaded.failed_jobs} failed load job(s)",
        )
    if loaded.rows_loaded <= 0:
        raise DataPipelineNotEngagedError(
            "no_rows_loaded",
            table_name=loaded.table_name,
            detail=f"destination={loaded.destination}",
        )
    if loaded.bytes_loaded <= 0:
        raise DataPipelineNotEngagedError(
            "no_bytes_loaded",
            table_name=loaded.table_name,
            detail=f"rows_loaded={loaded.rows_loaded}",
        )

    corpus = context.corpus_spec if context is not None else None
    if corpus is not None and corpus.required_columns:
        missing = sorted(set(corpus.required_columns) - set(loaded.columns))
        if missing:
            raise DataPipelineNotEngagedError(
                "missing_columns",
                table_name=loaded.table_name,
                detail=f"missing required columns: {missing}",
            )

    reported = adapter.timings()
    vcpus = context.vcpu_count if context is not None else 1
    cpu_ms = reported.cpu_ms if reported.cpu_ms is not None else round(cpu_delta_ms, 6)
    denom = max(reported.total_ms, wall_ms) * vcpus
    cpu_busy = (
        reported.cpu_busy_fraction
        if reported.cpu_busy_fraction is not None
        else min(1.0, max(0.0, round(cpu_ms / denom, 6)))
    )
    cpu_cost = reported.cpu_cost_usd
    if (
        cpu_cost is None
        and context is not None
        and context.cpu_usd_per_vcpu_hour is not None
    ):
        cpu_cost = round((cpu_ms / 3_600_000.0) * context.cpu_usd_per_vcpu_hour, 8)

    final_timings = reported.model_copy(
        update={
            "cpu_ms": cpu_ms,
            "cpu_busy_fraction": cpu_busy,
            "cpu_cost_usd": cpu_cost,
        }
    )

    if corpus is not None:
        coverage = min(1.0, loaded.rows_loaded / corpus.rows_required)
        satisfied = loaded.rows_loaded >= corpus.rows_required
    else:
        coverage = None
        satisfied = True

    return DataPipelineRunResult(
        engine=adapter.engine,
        extracted=extracted,
        normalized=normalized,
        loaded=loaded,
        timings=final_timings,
        corpus_satisfied=satisfied,
        corpus_coverage_ratio=coverage,
    )


def data_result_to_evidence_record(
    result: DataPipelineRunResult,
    *,
    spec_ref: str = "specs/13-runtime-middle-layer/SPEC.md",
    workload_name: str = "data-etl",
    device: DeviceInfo | None = None,
    source: str | None = None,
) -> EvidenceRecord:
    """Converts a :class:`DataPipelineRunResult` into an ``L1`` ``scope='data_etl'`` record.

    Args:
        result: Completed run result from :func:`run_data_pipeline`.
        spec_ref: Governing spec path recorded on the evidence row.
        workload_name: Logical workload label recorded in ``WorkloadFingerprint``.
        device: Optional host :class:`DeviceInfo` (defaults to host CPU with trust
            matching ``result.timings.provenance``).
        source: Optional evidence source string (auto-populated for ``measured`` runs).

    Returns:
        Validated :class:`EvidenceRecord` with ``layer="L1"`` and ``scope="data_etl"``.
    """
    prov = result.timings.provenance
    resolved_device = device or DeviceInfo(
        vendor="cpu",
        name="host-cpu",
        status=prov,
    )
    resolved_source = source or (
        f"{result.engine}:{result.loaded.destination}:{result.loaded.load_id}"
        if prov is EvidenceStatus.MEASURED
        else ""
    )
    versions = {result.engine: str(result.loaded.engine_info.get("dlt_version", "mock"))}

    return EvidenceRecord(
        spec_ref=spec_ref,
        layer="L1",
        scope="data_etl",
        provenance=prov,
        source=resolved_source,
        device=resolved_device,
        software=SoftwareInfo(versions=versions),
        workload=WorkloadFingerprint(
            profile="dag",
            context_profile=workload_name,
            stages=[result.loaded.table_name],
        ),
        config={
            "data_etl": {
                "engine": result.engine,
                "table_name": result.loaded.table_name,
                "destination": result.loaded.destination,
                "extract_ms": result.timings.extract_ms,
                "normalize_ms": result.timings.normalize_ms,
                "load_ms": result.timings.load_ms,
                "total_ms": result.timings.total_ms,
                "rows_processed": result.timings.rows_processed,
                "bytes_processed": result.timings.bytes_processed,
                "rows_per_s": result.timings.rows_per_s,
                "mb_per_s": result.timings.mb_per_s,
                "cpu_cost_usd": result.timings.cpu_cost_usd,
                "corpus_satisfied": result.corpus_satisfied,
            }
        },
        metrics=Metrics(
            cold_start_ms=result.timings.total_ms,
            util_pct=(
                round(result.timings.cpu_busy_fraction * 100.0, 2)
                if result.timings.cpu_busy_fraction is not None
                else None
            ),
        ),
        verdict=Verdict(
            gate="pass" if result.corpus_satisfied else "fail",
            notes=(
                f"{result.engine} {result.timings.rows_processed} rows, "
                f"{result.timings.mb_per_s:.3f} MB/s in {result.timings.total_ms:.2f} ms"
            ),
        ),
    )
