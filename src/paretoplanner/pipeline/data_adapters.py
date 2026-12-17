"""Data-plane adapter port contract — S3.2 / ticket #8 (subtask 1: ``DataPipelinePort``).

Defines the typed :class:`DataPipelinePort` protocol (``extract``, ``normalize``, ``load``,
``timings``) and the frozen :class:`DataStageTimings` model shared by ``dlt``
(``DltPipelineAdapter``) and offline mock adapters (``MockDataAdapter``).

Bare installs (``pydantic + pyyaml`` only) import this module with zero optional data-plane
dependencies; concrete adapters requiring ``dlt`` fail closed with :class:`DataPipelineExtraError`
naming the ``[data]`` extra when invoked without it.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from paretoplanner.evidence import EvidenceStatus

__all__ = [
    "DataPipelineExtraError",
    "DataPipelinePort",
    "DataStageTimings",
    "run_data_pipeline",
]


class DataPipelineExtraError(RuntimeError):
    """Raised when an optional data-plane framework extra (e.g., ``[data]``) is absent.

    Attributes:
        reason: Machine-readable cause (for example, ``"missing_extra"``).
        extra: Optional dependency extra name (for example, ``"data"``).
        detail: Actionable installation hint.
    """

    def __init__(self, reason: str, *, extra: str, detail: str = "") -> None:
        self.reason = reason
        self.extra = extra
        self.detail = detail
        hint = f": {detail}" if detail else ""
        super().__init__(f"{reason} (install optional extra [{extra}]{hint})")


class DataStageTimings(BaseModel):
    """Measured or modelled phase timings and throughput for one data-ETL run.

    All durations carry ``_ms`` (milliseconds) and all throughput / volume fields carry their SI
    unit in the field name.

    Attributes:
        extract_ms: Time spent in ``extract()`` in milliseconds.
        normalize_ms: Time spent in ``normalize()`` in milliseconds.
        load_ms: Time spent in ``load()`` in milliseconds.
        total_ms: End-to-end wall time in milliseconds (``>= extract_ms + normalize_ms + load_ms``).
        rows_processed: Total rows moved into the sink.
        bytes_processed: Total payload bytes moved (SI bytes).
        rows_per_s: Sustained throughput in rows per second.
        mb_per_s: Sustained throughput in decimal MB/s (``1e6`` bytes/s).
        cpu_cost_usd: Host CPU cost in USD, or ``None`` when unpriced (never ``0.0`` as unknown).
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
    cpu_cost_usd: float | None = Field(default=None, ge=0.0)
    provenance: EvidenceStatus

    @model_validator(mode="after")
    def _validate_timings_and_provenance(self) -> DataStageTimings:
        """Ensure phase durations do not exceed ``total_ms`` and numbers are labelled."""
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


@runtime_checkable
class DataPipelinePort(Protocol):
    """L1/L3 data-plane port contract (``extract -> normalize -> load -> timings``).

    Every data-pipeline adapter (``DltPipelineAdapter``, ``MockDataAdapter``) implements these
    four methods so the planner and Amdahl bottleneck pass stay independent of the ETL engine.
    """

    engine: str

    def extract(self, source: Any) -> Any:
        """Extract raw records or Arrow/Parquet batches from ``source``."""
        ...

    def normalize(self, extracted: Any) -> Any:
        """Normalize extracted payloads into load-ready schema/batches."""
        ...

    def load(self, normalized: Any) -> Any:
        """Load normalized batches to the configured destination and return load metadata."""
        ...

    def timings(self) -> DataStageTimings:
        """Return millisecond-converted phase timings and throughput for the completed run."""
        ...


def run_data_pipeline(adapter: DataPipelinePort, source: Any) -> DataStageTimings:
    """Execute ``extract -> normalize -> load -> timings`` through any :class:`DataPipelinePort`.

    Args:
        adapter: Concrete or mock adapter satisfying :class:`DataPipelinePort`.
        source: Source descriptor or iterable handed to ``adapter.extract()``.

    Returns:
        Frozen :class:`DataStageTimings` produced by ``adapter.timings()``.
    """
    extracted = adapter.extract(source)
    normalized = adapter.normalize(extracted)
    adapter.load(normalized)
    return adapter.timings()
