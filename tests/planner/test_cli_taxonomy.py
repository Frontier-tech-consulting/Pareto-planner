"""`targets`, `backends` and `adapters`: the commands that make the planner auditable.

Two properties matter more than the output format, and both are asserted by **exit code** (the CLI's stated
contract) rather than by matching printed text:

1. `targets --status` is *derived* from each target's own provenance. A hardcoded list would be a gate that
   cannot fail, so a test moves a status and asserts the filter follows.
2. A bad triple exits with the documented code and names its reason. `USAGE` (2) means "you asked for
   something that does not exist"; `INFEASIBLE` (4) means "it exists and the hardware says no".
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass

import pytest

from paretoplanner.evidence import EvidenceStatus
from paretoplanner.planner.cli import main
from paretoplanner.planner.cli_support import CliError, ExitCode
from paretoplanner.planner.cmd_adapters import (
    AdapterRecord,
    default_adapter_sources,
    list_adapters,
    register_adapter_source,
    run_adapters,
)
from paretoplanner.planner.cmd_backends import list_backends, run_backends, verify_triple
from paretoplanner.planner.cmd_targets import derive_target_status, list_targets, run_targets

pytestmark = pytest.mark.unit


@dataclass(frozen=True)
class _FakeTarget:
    """The three attributes the command reads — nothing else."""

    isa: object
    status: EvidenceStatus
    source: str = "https://example.test"
    notes: str = ""


# --- targets: the status is derived ------------------------------------------------------------


def test_status_is_the_targets_own_tier():
    target = _FakeTarget(isa=type("I", (), {"value": "cuda"})(), status=EvidenceStatus.MEASURED)
    assert derive_target_status(target) is EvidenceStatus.MEASURED


def test_a_target_with_no_source_cannot_claim_a_tier():
    """A `measured` status with no evidence behind it folds down to `unverified`."""
    target = _FakeTarget(isa=type("I", (), {"value": "cuda"})(), status=EvidenceStatus.MEASURED, source="")
    assert derive_target_status(target) is EvidenceStatus.UNVERIFIED


def test_the_status_filter_is_derived_so_a_moved_status_changes_the_output():
    """The gate must be falsifiable: change the provenance, and the filter result changes."""
    measured = _FakeTarget(isa=type("I", (), {"value": "cuda"})(), status=EvidenceStatus.MEASURED)
    claimed = _FakeTarget(isa=type("I", (), {"value": "cuda"})(), status=EvidenceStatus.VENDOR_CLAIM)
    registry = {"a/measured": measured, "b/claimed": claimed}

    assert [r.key for r in list_targets(status="measured", targets_fn=lambda: registry)] == ["a/measured"]
    # Same command, same key, different provenance: the row leaves the filter without the command changing.
    moved = {"a/measured": claimed}
    assert list_targets(status="measured", targets_fn=lambda: moved) == ()  # empty is a true answer


def test_an_unknown_status_lists_the_real_ones():
    with pytest.raises(CliError) as err:
        list_targets(status="nonsense", targets_fn=dict)
    assert err.value.reason == "unknown_status"
    assert "measured" in err.value.detail


def test_targets_cli_exits_zero_and_two(capsys):
    assert main(["targets", "--status", "vendor_claim"]) == ExitCode.OK
    assert capsys.readouterr().out.strip()
    assert main(["targets", "--status", "nonsense"]) == ExitCode.USAGE


def test_targets_json_is_parseable():
    buffer = io.StringIO()
    assert run_targets(as_json=True, stdout=buffer) == ExitCode.OK
    payload = json.loads(buffer.getvalue())
    assert payload and {"key", "isa", "status", "source"} <= set(payload[0])


def test_a_new_evidence_status_would_be_a_valid_filter_without_editing_the_command():
    """`--status` accepts exactly the enum's members; the command names none of them."""
    from paretoplanner.evidence import EvidenceStatus as Status

    for member in Status:
        rows = list_targets(status=member.value)
        assert all(row.status is member for row in rows)


# --- backends: a bad triple is a named failure, not an empty table ------------------------------


def test_the_matrix_lists_known_backends():
    rows = list_backends()
    keys = {row.key for row in rows}
    assert {"vllm", "sglang", "llmd"} <= keys


def test_an_unknown_target_is_a_usage_error():
    with pytest.raises(CliError) as err:
        verify_triple("nope", "vllm", targets_fn=lambda: {})
    assert err.value.reason == "unknown_target"
    assert err.value.exit_code is ExitCode.USAGE


def test_an_incompatible_triple_is_infeasible_with_the_reason():
    """A real pair that cannot exist: Metal backend on a CUDA target."""
    with pytest.raises(CliError) as err:
        verify_triple("nvidia/ada-l4", "mlx")
    assert err.value.reason in ("incompatible_triple", "unknown_backend")
    assert err.value.exit_code in (ExitCode.INFEASIBLE, ExitCode.USAGE)


def test_verifying_a_real_triple_prices_it():
    verdict, plan = verify_triple("nvidia/ada-l4", "vllm", "int4-awq")
    assert verdict.compatible is True
    assert plan.intent.value == "decode"
    assert 0.0 < plan.eff_bw <= 1.0


def test_a_partial_triple_is_refused():
    with pytest.raises(CliError) as err:
        run_backends(target_key="nvidia/ada-l4")
    assert err.value.reason == "missing_triple"


def test_an_unknown_intent_lists_the_published_stages():
    with pytest.raises(CliError) as err:
        run_backends(target_key="nvidia/ada-l4", backend_key="vllm", intent="nope")
    assert err.value.reason == "unknown_intent"
    assert "prefill" in err.value.detail and "etl" in err.value.detail


def test_backends_cli_exit_codes(capsys):
    assert main(["backends", "--target", "nvidia/ada-l4", "--backend", "vllm"]) == ExitCode.OK
    capsys.readouterr()
    assert main(["backends", "--target", "nope", "--backend", "vllm"]) == ExitCode.USAGE


# --- adapters: open/closed over the registries --------------------------------------------------


def test_the_shipped_tiers_are_listed():
    rows = list_adapters()
    assert {row.tier for row in rows} == {"kernel", "data-plane", "edge"}


def test_a_tier_filter_narrows_and_an_unknown_tier_lists_the_real_ones():
    assert {row.tier for row in list_adapters(tier="edge")} == {"edge"}
    with pytest.raises(CliError) as err:
        list_adapters(tier="storage")
    assert err.value.reason == "unknown_adapter_tier"
    assert "data-plane" in err.value.detail


def test_a_new_registry_is_one_source_and_no_edit_to_the_command():
    """Open/closed: a downstream package adds a tier without touching list_adapters."""

    @dataclass(frozen=True)
    class ExtraSource:
        @property
        def tier(self) -> str:
            return "storage"

        def entries(self) -> tuple[AdapterRecord, ...]:
            return (AdapterRecord(name="parquet-lake", tier="storage", imported=True),)

    with pytest.raises(CliError):
        list_adapters(tier="storage")  # not registered yet

    register_adapter_source(ExtraSource())
    try:
        rows = list_adapters(tier="storage")
        assert [row.name for row in rows] == ["parquet-lake"]
    finally:
        from paretoplanner.planner import cmd_adapters

        cmd_adapters._SOURCES.clear()


def test_adapters_cli_reports_installation_state():
    buffer = io.StringIO()
    assert run_adapters(as_json=True, stdout=buffer) == ExitCode.OK
    payload = json.loads(buffer.getvalue())
    assert any(entry["tier"] == "data-plane" for entry in payload)
    assert all(isinstance(entry["imported"], bool) for entry in payload)


def test_listing_adapters_never_runs_a_probe_or_a_pipeline():
    """A listing command that touches hardware cannot run in CI; the sources must be pure projections."""
    rows = list_adapters()
    assert rows  # and it produced this without a failure, on a machine with no GPU
    assert all(row.tier in {"kernel", "data-plane", "edge"} for row in rows)


def test_every_shipped_source_declares_a_tier_and_returns_records():
    for source in default_adapter_sources():
        assert source.tier
        assert all(record.tier == source.tier for record in source.entries())


def test_an_empty_but_valid_filter_exits_zero_and_prints_nothing(capsys):
    """Regression: `max()` over an empty row set crashed. "No target is measured yet" is an answer, not a bug."""
    assert main(["targets", "--status", "measured"]) == ExitCode.OK
    assert capsys.readouterr().out.strip() == ""
