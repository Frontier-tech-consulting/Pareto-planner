"""Dagster and BigQuery adapters: the DAG surface, and the warehouse path's no-network contract.

Dagster is exercised for real (it materialises in-process in milliseconds, so there is nothing to mock).
BigQuery is exercised **offline only** here: a warehouse job needs credentials and bills bytes scanned,
so it sits behind the ``bigquery`` live gate. What *is* asserted unconditionally is that probing it never
touches the network and never constructs a client.
"""

from __future__ import annotations

import pathlib

import pytest

from paretoplanner.dataplane import (
    BigQueryAdapter,
    DagsterAdapter,
    PipelineSpec,
    run_etl,
)

pytestmark = pytest.mark.integration


@pytest.mark.requires("dagster", "dlt")
def test_dagster_materialises_an_asset_and_reports_the_measured_rows(tmp_path: pathlib.Path):
    spec = PipelineSpec(
        engine="dagster",
        source_kind="iterable",
        sink_kind="duckdb",
        sink_ref=str(tmp_path / "corpus.duckdb"),
        table_name="corpus",
    )
    rows = [{"id": i, "text": "x" * 16, "tokens": 32} for i in range(300)]
    run = run_etl(spec, rows, workdir=tmp_path / "work", vcpu_count=4)

    assert run.engine == "dagster"
    assert run.rows_loaded == 300
    assert run.bytes_loaded > 0
    assert "dagster" in run.notes
    # The nested loader did the moving; Dagster owned the orchestration.
    assert "dlt" in run.notes or "duckdb" in run.notes


@pytest.mark.requires("dagster")
def test_dagster_probe_names_the_nested_loader(monkeypatch: pytest.MonkeyPatch):
    from paretoplanner.dataplane import adapters as adapters_module

    monkeypatch.setattr(
        adapters_module,
        "_distribution_version",
        lambda name: {"dagster": "1.13.32", "dlt": "1.33.0"}.get(name),
    )
    probe = DagsterAdapter().probe()
    assert probe.available is True
    assert probe.version == "1.13.32"
    assert any(cap.endswith("_sink") for cap in probe.capabilities)


def test_bigquery_is_unavailable_without_application_default_credentials(
    monkeypatch: pytest.MonkeyPatch,
):
    from paretoplanner.dataplane import adapters as adapters_module

    monkeypatch.setattr(adapters_module, "_distribution_version", lambda name: "3.47.1")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setenv("HOME", "/nonexistent-home")
    probe = BigQueryAdapter().probe()
    assert probe.available is False
    assert probe.capabilities  # the API surface is still reported: it *is* installed


def test_bigquery_probe_does_not_even_import_the_client_library(monkeypatch: pytest.MonkeyPatch):
    """Stronger than patching ``Client``: probing must not import the library at all.

    Importing it is the first step towards resolving credentials (and therefore towards the metadata
    server), so the absence of the import is the property worth asserting — and it holds whether or not
    the library is installed, which is what lets this test run on the bare CI job.
    """
    import sys

    from paretoplanner.dataplane import adapters as adapters_module

    monkeypatch.setattr(adapters_module, "_distribution_version", lambda name: "3.47.1")
    monkeypatch.setattr(
        adapters_module.BigQueryAdapter, "credentials_configured", staticmethod(lambda: True)
    )
    monkeypatch.delitem(sys.modules, "google.cloud.bigquery", raising=False)
    assert BigQueryAdapter().probe().available is True
    assert "google.cloud.bigquery" not in sys.modules


@pytest.mark.live
@pytest.mark.requires("google.cloud.bigquery")
def test_bigquery_runs_one_trivial_job_behind_the_live_gate(tmp_path: pathlib.Path):
    from tests._helpers.live import LIVE_GATES

    gate = LIVE_GATES["bigquery"]
    if not gate.is_open():
        pytest.skip(gate.closed_reason())
    spec = PipelineSpec(
        engine="bigquery",
        source_kind="bigquery",
        source_ref="SELECT 1 AS id, 'row' AS text",
        sink_kind="bigquery",
        sink_ref="",
        table_name="pareto_probe",
        write_disposition="append",
    )
    # ``sink_ref`` empty means "do not write back"; the run must still report what it read.
    outcome = BigQueryAdapter().run(spec, [], workdir=tmp_path)
    assert outcome.rows_loaded == 1
    assert "id" in outcome.columns
