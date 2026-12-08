"""Contract tests: the adapter protocol, the registry's failure modes, and no-network probing.

These run with **no framework installed** (every dependency is injected or monkeypatched), so the
degradation path is exercised on every CI run rather than only on a developer machine that happens to
have ``dlt`` in its environment.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from paretoplanner.dataplane import (
    ADAPTERS,
    AdapterOutcome,
    BigQueryAdapter,
    DagsterAdapter,
    DataPlaneAdapter,
    DataPlaneAdapterUnavailable,
    DltAdapter,
    DuckDbAdapter,
    PipelineSpec,
    adapter_availability,
    describe_adapters,
    resolve_adapter,
    run_etl,
)
from paretoplanner.dataplane import adapters as adapters_module

pytestmark = pytest.mark.contract


class _FakeAdapter:
    """A minimal structural adapter: proves the seam needs no subclass and no installed framework."""

    key = "fake"
    distribution = "fake-distribution"

    def __init__(self, outcome: AdapterOutcome) -> None:
        self._outcome = outcome
        self.calls: list[PipelineSpec] = []

    def available(self) -> bool:
        return True

    def supports(self, spec: PipelineSpec) -> bool:
        return True

    def probe(self) -> Any:
        from paretoplanner.dataplane import AdapterProbe

        return AdapterProbe(
            adapter=self.key,
            distribution=self.distribution,
            version="0.0.0-fake",
            available=True,
            capabilities=("everything",),
        )

    def run(self, spec: PipelineSpec, rows: Any, *, workdir: pathlib.Path) -> AdapterOutcome:
        self.calls.append(spec)
        return self._outcome


def test_all_registered_adapters_satisfy_the_protocol():
    for adapter in ADAPTERS:
        assert isinstance(adapter, DataPlaneAdapter), adapter.key
        assert isinstance(adapter.key, str) and adapter.key


def test_adapter_keys_are_unique():
    keys = [adapter.key for adapter in ADAPTERS]
    assert len(keys) == len(set(keys))


def test_an_unregistered_engine_fails_closed_with_the_candidate_list():
    with pytest.raises(DataPlaneAdapterUnavailable) as err:
        resolve_adapter("spark")
    assert err.value.reason == "unknown_engine"
    assert isinstance(err.value.candidates, tuple)


def test_a_missing_distribution_reports_not_installed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters_module, "_distribution_version", lambda name: None)
    assert adapter_availability() == {"dlt": False, "dagster": False, "bigquery": False, "duckdb": False}
    with pytest.raises(DataPlaneAdapterUnavailable) as err:
        resolve_adapter("dlt")
    assert err.value.reason == "not_installed"
    assert "dlt" in str(err.value)


def test_a_probe_of_a_missing_distribution_names_the_extra(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters_module, "_distribution_version", lambda name: None)
    probe = DltAdapter().probe()
    assert probe.available is False
    assert probe.version is None
    assert "[data]" in probe.notes


def test_describe_adapters_covers_every_registered_adapter():
    described = describe_adapters()
    assert set(described) == {adapter.key for adapter in ADAPTERS}
    assert all(isinstance(value, str) and value for value in described.values())


def test_supports_is_narrow_per_adapter():
    """Each adapter declares what it serves, so a declaration cannot reach the wrong library."""
    bigquery_source = PipelineSpec(
        source_kind="bigquery", source_ref="SELECT 1", sink_kind="bigquery", table_name="t",
        sink_ref="proj.dataset.table",
    )
    assert BigQueryAdapter().supports(bigquery_source)
    # A read-only declaration is refused: run_etl measures a load, not a read.
    read_only = PipelineSpec(
        source_kind="bigquery", source_ref="SELECT 1", sink_kind="bigquery", table_name="t"
    )
    assert BigQueryAdapter().supports(read_only) is False
    assert not DltAdapter().supports(bigquery_source)
    assert not DuckDbAdapter().supports(bigquery_source)

    filesystem_source = PipelineSpec(
        source_kind="filesystem", source_ref="/tmp/*.parquet", sink_kind="filesystem",
        table_name="t", file_format="parquet",
    )
    assert DltAdapter().supports(filesystem_source)
    assert DuckDbAdapter().supports(filesystem_source)
    assert not BigQueryAdapter().supports(filesystem_source)


def test_resolve_adapter_rejects_an_unsupported_declaration(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters_module, "_distribution_version", lambda name: "1.0.0")
    spec = PipelineSpec(
        source_kind="bigquery", source_ref="SELECT 1", sink_kind="bigquery", table_name="t"
    )
    with pytest.raises(DataPlaneAdapterUnavailable) as err:
        resolve_adapter("duckdb", spec)
    assert err.value.reason == "unsupported_declaration"


def test_bigquery_probe_never_imports_the_client(monkeypatch: pytest.MonkeyPatch):
    """A probe that silently authenticated would be a network call disguised as a health check.

    Asserting "the library was not imported" works with *and* without the library installed, so this
    protects the bare CI job too (patching ``Client`` required importing it).
    """
    import sys

    monkeypatch.setattr(adapters_module, "_distribution_version", lambda name: "3.47.1")
    monkeypatch.delitem(sys.modules, "google.cloud.bigquery", raising=False)
    probe = BigQueryAdapter().probe()
    assert probe.version == "3.47.1"
    assert "query_and_wait" in probe.capabilities
    assert "google.cloud.bigquery" not in sys.modules


def test_bigquery_probe_reports_credentials_by_filesystem_only(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adapters_module, "_distribution_version", lambda name: "3.47.1")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setenv("HOME", "/nonexistent-home")
    probe = BigQueryAdapter().probe()
    assert probe.available is False
    assert "application default credentials" in probe.notes


def test_dagster_probe_reports_the_nested_loader(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        adapters_module, "_distribution_version", lambda name: "1.13.32" if name == "dagster" else "1.33.0"
    )
    probe = DagsterAdapter().probe()
    assert probe.available is True
    assert any(cap.startswith("orchestrates:") for cap in probe.capabilities)


def test_run_etl_accepts_an_injected_adapter(tmp_path: pathlib.Path):
    """The seam is dependency-inverted: a third-party adapter runs with no registry entry."""
    fake = _FakeAdapter(
        AdapterOutcome(rows_loaded=10, bytes_loaded=1_000, destination=str(tmp_path / "out"))
    )
    spec = PipelineSpec(source_kind="iterable", sink_kind="duckdb", table_name="corpus")
    run = run_etl(spec, [], workdir=tmp_path, vcpu_count=2, adapter=fake)
    assert fake.calls == [spec]
    assert run.provenance == "measured"
    assert run.rows_loaded == 10
    assert run.rows_per_s > 0


def test_run_etl_refuses_a_run_that_moved_no_rows(tmp_path: pathlib.Path):
    from paretoplanner.dataplane import EtlNotEngaged

    fake = _FakeAdapter(AdapterOutcome(rows_loaded=0, bytes_loaded=0, destination="nowhere"))
    spec = PipelineSpec(source_kind="iterable", sink_kind="duckdb", table_name="corpus")
    with pytest.raises(EtlNotEngaged) as err:
        run_etl(spec, [], workdir=tmp_path, vcpu_count=2, adapter=fake)
    assert err.value.reason == "no_rows_loaded"


def test_run_etl_refuses_bytes_without_rows(tmp_path: pathlib.Path):
    from paretoplanner.dataplane import EtlNotEngaged

    fake = _FakeAdapter(AdapterOutcome(rows_loaded=5, bytes_loaded=0, destination="nowhere"))
    spec = PipelineSpec(source_kind="iterable", sink_kind="duckdb", table_name="corpus")
    with pytest.raises(EtlNotEngaged) as err:
        run_etl(spec, [], workdir=tmp_path, vcpu_count=2, adapter=fake)
    assert err.value.reason == "no_bytes_loaded"


def test_run_etl_refuses_a_corpus_missing_required_columns(tmp_path: pathlib.Path):
    from paretoplanner.dataplane import CorpusSpec, EtlNotEngaged

    fake = _FakeAdapter(
        AdapterOutcome(rows_loaded=5, bytes_loaded=10, destination="out", columns=("id",))
    )
    spec = PipelineSpec(source_kind="iterable", sink_kind="duckdb", table_name="corpus")
    corpus = CorpusSpec(
        name="needs-labels",
        rows_required=5,
        tokens_per_row=2,
        seq_len_tokens=2,
        required_columns=("id", "labels"),
    )
    with pytest.raises(EtlNotEngaged) as err:
        run_etl(spec, [], workdir=tmp_path, vcpu_count=2, corpus=corpus, adapter=fake)
    assert err.value.reason == "missing_columns"
