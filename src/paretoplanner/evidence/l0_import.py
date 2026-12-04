"""Planner-owned L0 JSONL importer (Spec 01 — Custom Triton Kernel Optimizer).

Reads structured ``l0_evidence.jsonl`` emitted by ``make evidence``
(``kernel-engineering/ohlala-v1-model/infra/app.py::emit_evidence``), validates
every row against the Spec 01 data contract (``scope="kernel_l0"``,
discriminated L0 kernel metrics, typed ``L0Controls``, parity-passing verdict,
and ``(kernel, config_winner, shape)`` key), and appends validated
``EvidenceRecord`` rows into ``paretoplanner.evidence.EvidenceStore``.

``ohlala_kernels`` stays dependency-clean: it writes plain JSONL and never
imports ``paretoplanner``. Schema validation and ingestion live here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from paretoplanner.evidence import (
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    EvidenceStore,
    FlashAttnL0Metrics,
    L0Controls,
    L0KernelMetrics,
    Metrics,
    Quality,
    RMSNormL0Metrics,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.gates import GateResult


class L0EvidenceKey(BaseModel):
    """Canonical key for an L0 kernel evidence row."""

    kernel: str = Field(min_length=1)
    config_winner: str = Field(min_length=1)
    shape: str = Field(min_length=1)

    def as_tuple(self) -> tuple[str, str, str]:
        return (self.kernel, self.config_winner, self.shape)


class L0EvidenceRow(BaseModel):
    """Strict input contract for one line of ``l0_evidence.jsonl``."""

    spec_ref: str = Field(default="specs/01-triton-kernel-optimizer", min_length=1)
    layer: Literal["L0"] = "L0"
    scope: Literal["kernel_l0"] = "kernel_l0"
    provenance: Literal["measured"] = "measured"
    source: str = Field(min_length=1)
    device: DeviceInfo
    software: SoftwareInfo
    workload: WorkloadFingerprint
    key: L0EvidenceKey
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: L0KernelMetrics
    quality: Quality
    controls: L0Controls
    verdict: Verdict
    third_opinion: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _metrics_kind_matches_key(self) -> L0EvidenceRow:
        if self.device.status == EvidenceStatus.ARCH_READY:
            raise ValueError(
                f"measured L0 row cannot reference arch_ready device {self.device.name!r}"
            )
        return self


def l0_row_to_record(row: L0EvidenceRow) -> EvidenceRecord:
    """Convert one validated ``L0EvidenceRow`` into a canonical ``EvidenceRecord``.

    Refuses non-passing rows: Spec 01 mandates that ``paretoplanner.evidence``
    contains L0 rows **only for parity-passing** iterations.
    """
    if row.verdict.gate != "pass":
        raise ValueError(
            f"refusing to ingest non-passing L0 row {row.key.as_tuple()!r}: "
            f"verdict.gate={row.verdict.gate!r}"
        )

    if isinstance(row.metrics, RMSNormL0Metrics):
        metrics = Metrics(
            dram_pct=row.metrics.dram_roofline_pct,
            l0=row.metrics,
        )
    elif isinstance(row.metrics, FlashAttnL0Metrics):
        metrics = Metrics(
            graph_exec_ms=row.metrics.latency_p50_ms,
            l0=row.metrics,
        )
    else:  # pragma: no cover - exhaustive discriminated union
        raise TypeError(f"unsupported L0 metrics type: {type(row.metrics)!r}")

    merged_config: dict[str, Any] = {
        **row.config,
        "kernel": row.key.kernel,
        "config_winner": row.key.config_winner,
        "shape": row.key.shape,
    }
    if row.third_opinion is not None:
        merged_config["third_opinion"] = row.third_opinion

    return EvidenceRecord(
        spec_ref=row.spec_ref,
        layer="L0",
        scope="kernel_l0",
        provenance=EvidenceStatus.MEASURED,
        source=row.source,
        device=row.device,
        software=row.software,
        workload=row.workload,
        config=merged_config,
        metrics=metrics,
        quality=row.quality,
        cost=None,
        controls=row.controls.to_control_tags(),
        l0_controls=row.controls,
        verdict=row.verdict,
    )


def import_l0_jsonl(
    jsonl_path: str | Path,
    store: EvidenceStore,
    *,
    skip_failed: bool = False,
) -> list[EvidenceRecord]:
    """Validate and ingest ``l0_evidence.jsonl`` into ``store``.

    By default (``skip_failed=False``), any row with ``verdict.gate != "pass"``
    raises ``ValueError`` (fail-closed). Set ``skip_failed=True`` to drop
    failing rows while still validating schema on every line.
    """
    path = Path(jsonl_path)
    ingested: list[EvidenceRecord] = []
    seen_keys: set[tuple[str, str, str]] = set()

    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc

            row = L0EvidenceRow.model_validate(payload)
            if row.verdict.gate != "pass":
                if skip_failed:
                    continue
                raise ValueError(
                    f"{path}:{line_no}: refusing non-passing L0 row "
                    f"{row.key.as_tuple()!r} (verdict.gate={row.verdict.gate!r})"
                )

            key_tuple = row.key.as_tuple()
            if key_tuple in seen_keys:
                raise ValueError(
                    f"{path}:{line_no}: duplicate L0 evidence key {key_tuple!r}"
                )
            seen_keys.add(key_tuple)

            record = l0_row_to_record(row)
            store.append(record)
            ingested.append(record)

    return ingested


def validate_l0_evidence_gate(records: list[EvidenceRecord]) -> GateResult:
    """Evaluate Spec 01 §6 ``G-evidence`` over a set of ingested L0 records.

    The spill rule is deliberately the blanket ``ir_spill_count == 0`` for v0.1.
    Spec 01's review (finding #17) replaces it with a per-``head_dim`` budget for
    flash-attention; that budget needs measured per-shape data before it can be a
    threshold, so shipping a fabricated number here would be worse than shipping
    the strict rule. Refining it later is a deliberate change with its own test.
    """
    if not records:
        return GateResult("G-evidence", False, "no L0 evidence records present")

    errors: list[str] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for idx, rec in enumerate(records):
        if rec.layer != "L0" or rec.scope != "kernel_l0":
            errors.append(f"record[{idx}]: expected layer=L0, scope=kernel_l0")
        if rec.provenance != EvidenceStatus.MEASURED:
            errors.append(f"record[{idx}]: provenance={rec.provenance!r} (expected 'measured')")
        if rec.verdict.gate != "pass":
            errors.append(f"record[{idx}]: non-passing verdict {rec.verdict.gate!r}")
        if rec.cost is not None:
            errors.append(f"record[{idx}]: L0 record must omit serving cost")
        if rec.quality is None:
            errors.append(f"record[{idx}]: quality block missing")
        if rec.metrics.l0 is None:
            errors.append(f"record[{idx}]: discriminated metrics.l0 missing")
        if rec.l0_controls is None:
            errors.append(f"record[{idx}]: typed l0_controls missing")
        elif rec.l0_controls.ir_spill_count != 0:
            # A kernel that spills registers did not meet its IR audit, whatever its
            # timing says. Presence-only validation let a 7-spill row through before
            # this check existed; a test pins it now.
            errors.append(
                f"record[{idx}]: ir_spill_count={rec.l0_controls.ir_spill_count} "
                "(G-evidence requires 0 register spills)"
            )
        key = (
            str(rec.config.get("kernel", "")),
            str(rec.config.get("config_winner", "")),
            str(rec.config.get("shape", "")),
        )
        if not all(key):
            errors.append(f"record[{idx}]: missing (kernel, config_winner, shape) key in config")
        elif key in seen_keys:
            errors.append(f"record[{idx}]: duplicate key {key!r}")
        else:
            seen_keys.add(key)

    if errors:
        return GateResult("G-evidence", False, "; ".join(errors))
    return GateResult(
        "G-evidence",
        True,
        f"{len(records)} measured kernel_l0 record(s) validated across {len(seen_keys)} unique key(s)",
    )


__all__ = [
    "L0EvidenceKey",
    "L0EvidenceRow",
    "import_l0_jsonl",
    "l0_row_to_record",
    "validate_l0_evidence_gate",
]
