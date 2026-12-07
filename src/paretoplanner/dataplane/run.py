"""Execute a declared pipeline and measure it — wall time, CPU time, rows and bytes.

The measurement rule that governs this module: **a run in which nothing moved measures nothing.** A
pipeline that "succeeded" while loading zero rows (an empty source, a filter that excluded everything, a
destination that silently dropped the write) has produced no data-plane number; :class:`EtlNotEngaged`
names which of rows, bytes or columns came back empty so the caller cannot mistake it for a slow
pipeline.

Two clocks are read, and both are reported:

* **wall time** — what the accelerator waits for, the Amdahl term.
* **CPU time** — ``RUSAGE_SELF`` plus ``RUSAGE_CHILDREN`` (user+system), so a loader that farms work out
  to worker processes is still counted. Divided by ``wall_time * vcpu_count`` this gives the fraction of
  the host actually kept busy, which is the honest ``eff_flops`` dial for a host-throughput stage: it
  distinguishes a CPU-bound ETL step from one idling on network or disk.

Nothing here is estimated. When the framework reports its own load time (``dlt`` does), it is carried
through as ``engine_elapsed_s`` for the dossier to compare against our wall clock.
"""

from __future__ import annotations

import os
import resource
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paretoplanner.dataplane.adapters import AdapterOutcome, DataPlaneAdapter, resolve_adapter
from paretoplanner.dataplane.spec import CorpusSpec, PipelineSpec
from paretoplanner.runtime.kv_cache import Provenance


class EtlNotEngaged(RuntimeError):
    """Raised when a pipeline ran but demonstrably moved no data.

    Attributes:
        reason: ``no_rows_loaded``, ``no_bytes_loaded``, ``missing_columns`` or ``zero_elapsed``.
        table_name: Destination table that failed the check.
        detail: Human-readable specifics.
    """

    def __init__(self, reason: str, *, table_name: str, detail: str = "") -> None:
        self.reason = reason
        self.table_name = table_name
        self.detail = detail
        suffix = f" ({detail})" if detail else ""
        super().__init__(f"{reason}: pipeline into {table_name!r} did not move data{suffix}")


@dataclass(frozen=True)
class EtlRun:
    """One measured pipeline execution — the record the ETL stage is priced from.

    Attributes:
        engine: Adapter that executed the declaration.
        spec: The declaration that was executed.
        rows_loaded: Rows present at the destination after the run.
        bytes_loaded: Payload bytes written (framework-reported, not estimated).
        wall_s: Wall-clock duration of the run, in seconds.
        cpu_s: CPU time consumed (self + reaped children), in seconds.
        vcpu_count: vCPUs the run was entitled to, used to normalise CPU time.
        rows_per_s: ``rows_loaded / wall_s``.
        mb_per_s: ``bytes_loaded / wall_s`` in decimal MB/s.
        cpu_busy_fraction: ``cpu_s / (wall_s * vcpu_count)`` clamped to ``[0, 1]``, or
            ``None`` when CPU time could not be measured (never 0.0-as-unknown).
        engine_elapsed_s: The framework's own reported load time, when it reports one.
        destination: Where the rows landed.
        columns: Column names observed at the destination (framework bookkeeping excluded).
        provenance: Always ``measured`` — this record only exists after a real run.
        notes: Free-form rationale, including adapter notes.
    """

    engine: str
    spec: PipelineSpec
    rows_loaded: int
    bytes_loaded: int
    wall_s: float
    cpu_s: float
    vcpu_count: int
    rows_per_s: float
    mb_per_s: float
    cpu_busy_fraction: float | None
    engine_elapsed_s: float | None
    destination: str
    columns: tuple[str, ...]
    provenance: Provenance
    notes: str = ""

    def describe(self) -> str:
        """One-line audit string for logs and the dossier."""
        return (
            f"{self.engine} -> {self.spec.sink_kind}({self.destination}): "
            f"{self.rows_loaded} rows, {self.bytes_loaded} bytes in {self.wall_s:.4f} s "
            f"({self.rows_per_s:.1f} rows/s, {self.mb_per_s:.3f} MB/s, "
            f"cpu_busy={'-' if self.cpu_busy_fraction is None else f'{self.cpu_busy_fraction:.2f}'}) "
            f"[{self.provenance}]"
        )


def _cpu_seconds() -> float:
    """Total CPU seconds for this process plus reaped children (user + system)."""
    self_usage = resource.getrusage(resource.RUSAGE_SELF)
    child_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (self_usage.ru_utime + self_usage.ru_stime) + (child_usage.ru_utime + child_usage.ru_stime)


def check_engagement(
    outcome: AdapterOutcome,
    *,
    wall_s: float,
    corpus: CorpusSpec | None = None,
) -> None:
    """Fail closed when a run demonstrably moved nothing.

    Args:
        outcome: What the adapter reported.
        wall_s: Measured wall time of the run.
        corpus: Optional requirement; when supplied, its ``required_columns`` must all be present.

    Raises:
        EtlNotEngaged: ``no_rows_loaded``, ``no_bytes_loaded``, ``missing_columns`` or ``zero_elapsed``.
    """
    if wall_s <= 0.0:
        raise EtlNotEngaged("zero_elapsed", table_name=outcome.destination, detail="clock did not advance")
    if outcome.rows_loaded <= 0:
        raise EtlNotEngaged(
            "no_rows_loaded",
            table_name=outcome.destination,
            detail="the destination table is empty",
        )
    if outcome.bytes_loaded <= 0:
        raise EtlNotEngaged(
            "no_bytes_loaded",
            table_name=outcome.destination,
            detail="the loader reported no payload bytes",
        )
    if corpus is not None and corpus.required_columns:
        missing = [c for c in corpus.required_columns if c not in outcome.columns]
        if missing:
            raise EtlNotEngaged(
                "missing_columns",
                table_name=outcome.destination,
                detail=f"corpus {corpus.name!r} needs {list(corpus.required_columns)}, missing {missing}",
            )


def run_etl(
    spec: PipelineSpec,
    rows: Iterable[Mapping[str, Any]],
    *,
    workdir: Path,
    vcpu_count: int | None = None,
    corpus: CorpusSpec | None = None,
    adapter: DataPlaneAdapter | None = None,
) -> EtlRun:
    """Execute ``spec`` through its adapter and return the measured run.

    Args:
        spec: The pipeline declaration.
        rows: Source rows for iterable sources (ignored by file/warehouse sources).
        workdir: Scratch directory for the pipeline's state, DuckDB file and lake.
        vcpu_count: vCPUs to normalise CPU time against; defaults to the host's CPU count.
        corpus: Optional requirement, checked for columns before the run is accepted.
        adapter: Explicit adapter (tests inject fakes); resolved from ``spec.engine`` otherwise.

    Returns:
        The measured :class:`EtlRun`, with ``provenance == "measured"``.

    Raises:
        DataPlaneAdapterUnavailable: When no installed adapter can execute the declaration.
        EtlNotEngaged: When the run moved no rows or bytes, or is missing required columns.
    """
    chosen = adapter or resolve_adapter(spec.engine, spec)
    workdir.mkdir(parents=True, exist_ok=True)
    cpus = vcpu_count if vcpu_count is not None else (os.cpu_count() or 1)
    if cpus < 1:
        # CPU time is normalised by the vCPU count, so a zero would divide by zero instead of pricing.
        raise ValueError(f"invalid_vcpu_count: vcpu_count must be >= 1, got {cpus!r}")

    cpu_before = _cpu_seconds()
    wall_before = time.perf_counter()
    outcome = chosen.run(spec, rows, workdir=workdir)
    wall_s = time.perf_counter() - wall_before
    cpu_s = max(_cpu_seconds() - cpu_before, 0.0)

    check_engagement(outcome, wall_s=wall_s, corpus=corpus)

    busy: float | None = None
    if wall_s > 0 and cpu_s > 0:
        busy = min(max(cpu_s / (wall_s * cpus), 0.0), 1.0)
    return EtlRun(
        engine=chosen.key,
        spec=spec,
        rows_loaded=outcome.rows_loaded,
        bytes_loaded=outcome.bytes_loaded,
        wall_s=wall_s,
        cpu_s=cpu_s,
        vcpu_count=cpus,
        rows_per_s=outcome.rows_loaded / wall_s,
        mb_per_s=(outcome.bytes_loaded / 1e6) / wall_s,
        cpu_busy_fraction=busy,
        engine_elapsed_s=outcome.engine_elapsed_s,
        destination=outcome.destination,
        columns=outcome.columns,
        provenance="measured",
        notes=outcome.notes,
    )


__all__ = ["EtlNotEngaged", "EtlRun", "check_engagement", "run_etl"]
