"""Planner-aware data-plane port contract and phase serialization models.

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
* **Port & Runner (`DataPipelinePort`, `run_data_pipeline`):** Enforces
  ``extract -> normalize -> load -> timings``, records OS wall and CPU clocks
  (``RUSAGE_SELF`` + ``RUSAGE_CHILDREN``), and fails closed via
  ``DataPipelineNotEngagedError`` if zero rows/bytes move or required corpus
  columns are missing.

Bare installs (``pydantic`` + ``pyyaml`` only) import this module with no optional
data-plane dependencies; adapters requiring ``dlt`` fail closed with
``DataPipelineExtraError`` naming the ``[data]`` extra.

Typical usage example:

    >>> from paretoplanner.dataplane.spec import PipelineSpec
    >>> from paretoplanner.pipeline.data_adapters import DataPipelineContext
    >>> ctx = DataPipelineContext(
    ...     pipeline_spec=PipelineSpec(table_name="docs", source_kind="iterable"),
    ...     data_format="parquet",
    ...     normalizer_bypass=True,
    ... )
    >>> ctx.normalizer_bypass
    True

See Also:
    * ``paretoplanner.dataplane.spec`` — ``PipelineSpec`` and ``CorpusSpec``.
    * ``paretoplanner.ports`` — Cross-layer port protocol definitions.
"""

from __future__ import annotations

import resource
import time
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from paretoplanner.dataplane.spec import CorpusSpec, PipelineSpec
from paretoplanner.evidence import EvidenceStatus

__all__ = [
    "DataPipelineContext",
    "DataPipelineExtraError",
    "DataPipelineNotEngagedError",
    "DataPipelinePort",
    "DataPipelineRunResult",
    "DataStageTimings",
    "ExtractedBatch",
    "LoadedDataset",
    "NormalizedPackage",
    "run_data_pipeline",
]

DataFormat = Literal["arrow", "parquet", "jsonl", "records"]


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

    Concrete adapters (``DltPipelineAdapter``) and offline test adapters
    (``MockDataAdapter``) implement these four methods so the planner can measure
    ingestion and chunking as an Amdahl stage without hardcoding any ETL framework.
    """

    engine: str

    def extract(
        self, source: Any, *, context: DataPipelineContext | None = None
    ) -> ExtractedBatch:
        """Extracts raw records or Arrow/Parquet batches from ``source``.

        Args:
            source: Iterable of records, filesystem URI/glob, or source configuration.
            context: Optional planner context carrying ``PipelineSpec`` and format flags.

        Returns:
            Serializable :class:`ExtractedBatch` describing extracted rows and payload refs.
        """
        ...

    def normalize(
        self, extracted: ExtractedBatch, *, context: DataPipelineContext | None = None
    ) -> NormalizedPackage:
        """Normalizes an extracted batch into load-ready schema or bypasses for Arrow/Parquet.

        Args:
            extracted: Output from :meth:`extract`.
            context: Optional planner context (``normalizer_bypass`` controls flattening).

        Returns:
            Serializable :class:`NormalizedPackage` ready for destination loading.
        """
        ...

    def load(
        self, normalized: NormalizedPackage, *, context: DataPipelineContext | None = None
    ) -> LoadedDataset:
        """Loads a normalized package to the configured destination.

        Args:
            normalized: Output from :meth:`normalize`.
            context: Optional planner context specifying destination and disposition.

        Returns:
            Serializable :class:`LoadedDataset` reporting destination counts and status.
        """
        ...

    def timings(self) -> DataStageTimings:
        """Returns millisecond phase timings and throughput for the completed run."""
        ...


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

    Orchestrates the three ELT phases, verifies serializable phase contracts, enforces
    fail-closed engagement checks (failed jobs, zero rows, zero bytes, or missing
    ``CorpusSpec.required_columns``), and returns a complete
    :class:`DataPipelineRunResult`.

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
