"""Contract & unit tests for ``DataPipelinePort`` — S3.2 / ticket #8 (subtask 1)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    DataPipelineExtraError,
    DataPipelinePort,
    DataStageTimings,
    reason_of,
    run_data_pipeline,
)
from paretoplanner.ports import DataPipelinePort as PortsDataPipelinePort

pytestmark = pytest.mark.contract


class _FakeDataAdapter:
    """Minimal structural implementer verifying ``@runtime_checkable DataPipelinePort``."""

    engine = "fake"

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._rows = 0
        self._bytes = 0

    def extract(self, source: Any) -> list[dict[str, Any]]:
        self.calls.append("extract")
        rows = list(source)
        self._rows = len(rows)
        return rows

    def normalize(self, extracted: Any) -> list[dict[str, Any]]:
        self.calls.append("normalize")
        return [{"text": str(r["text"]).strip()} for r in extracted]

    def load(self, normalized: Any) -> dict[str, int]:
        self.calls.append("load")
        self._bytes = sum(len(r["text"].encode("utf-8")) for r in normalized)
        return {"rows": len(normalized), "bytes": self._bytes}

    def timings(self) -> DataStageTimings:
        self.calls.append("timings")
        return DataStageTimings(
            extract_ms=10.0,
            normalize_ms=20.0,
            load_ms=30.0,
            total_ms=65.0,
            rows_processed=self._rows,
            bytes_processed=self._bytes,
            rows_per_s=round(self._rows / 0.065, 3),
            mb_per_s=round((self._bytes / 1e6) / 0.065, 6),
            cpu_cost_usd=None,
            provenance=E.MODELLED,
        )


def test_data_pipeline_port_runtime_checkable_and_sequence() -> None:
    """DataPipelinePort accepts structural implementers and runs extract->normalize->load->timings."""
    adapter = _FakeDataAdapter()
    assert isinstance(adapter, DataPipelinePort)
    assert DataPipelinePort is PortsDataPipelinePort

    # Incomplete object missing `timings` must NOT satisfy DataPipelinePort.
    class _Incomplete:
        engine = "bad"

        def extract(self, source: Any) -> Any:
            return source

        def normalize(self, extracted: Any) -> Any:
            return extracted

        def load(self, normalized: Any) -> Any:
            return normalized

    assert not isinstance(_Incomplete(), DataPipelinePort)

    timings = run_data_pipeline(adapter, [{"text": "hello"}, {"text": "world"}])
    assert adapter.calls == ["extract", "normalize", "load", "timings"]
    assert timings.total_ms == pytest.approx(65.0)
    assert timings.rows_processed == 2
    assert timings.bytes_processed == 10
    assert timings.cpu_cost_usd is None
    assert timings.provenance is E.MODELLED


def test_data_stage_timings_is_frozen_and_rejects_unlabelled_or_inconsistent_sums() -> None:
    """DataStageTimings is frozen, enforces total_ms >= phase sum, and rejects unverified."""
    valid = DataStageTimings(
        extract_ms=1.0,
        normalize_ms=2.0,
        load_ms=3.0,
        total_ms=6.0,
        rows_processed=10,
        bytes_processed=1000,
        rows_per_s=1666.67,
        mb_per_s=0.166667,
        provenance=E.MEASURED,
    )
    with pytest.raises(ValidationError):
        valid.load_ms = 9.0

    with pytest.raises(ValidationError) as exc_unlabelled:
        DataStageTimings(
            extract_ms=1.0,
            normalize_ms=1.0,
            load_ms=1.0,
            total_ms=3.0,
            rows_processed=10,
            bytes_processed=100,
            rows_per_s=100.0,
            mb_per_s=0.01,
            provenance=E.UNVERIFIED,
        )
    assert reason_of(exc_unlabelled.value) == "unlabelled_number"

    with pytest.raises(ValidationError) as exc_sum:
        DataStageTimings(
            extract_ms=5.0,
            normalize_ms=5.0,
            load_ms=5.0,
            total_ms=10.0,
            rows_processed=10,
            bytes_processed=100,
            rows_per_s=1000.0,
            mb_per_s=0.01,
            provenance=E.MEASURED,
        )
    assert reason_of(exc_sum.value) == "invalid_stage_timings"


def test_data_pipeline_extra_error_carries_reason_and_extra() -> None:
    """DataPipelineExtraError names the missing extra cleanly for bare-install refusals."""
    err = DataPipelineExtraError("missing_extra", extra="data", detail="dlt not installed")
    assert err.reason == "missing_extra"
    assert err.extra == "data"
    assert "[data]" in str(err)
