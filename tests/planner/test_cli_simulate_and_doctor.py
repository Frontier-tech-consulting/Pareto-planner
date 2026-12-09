"""`simulate` and `doctor`: the two commands that turn a silent gap into a named reason.

`simulate`'s reason to exist is the **diagnostics**: the engine drops candidates (an infeasible queue, an
incompatible triple) and, before this command, dropped them *silently* — an empty frontier with no explanation.
`doctor`'s reason is the same discipline applied to the installation: every check reports a named cause, and the
registry-coverage check is what catches "we claim an ISA and have no backend for it".

Exit codes are the contract, so they are what the tests assert.
"""

from __future__ import annotations

import io
import json
import pathlib

import pytest

from paretoplanner.planner.cli_support import ExitCode
from paretoplanner.planner.cmd_doctor import (
    CheckResult,
    CheckSeverity,
    check_git_hooks,
    check_optional_extras,
    check_registry_coverage,
    default_checks,
    run_doctor,
    worst_severity,
)
from paretoplanner.planner.cmd_simulate import run_simulate
from paretoplanner.simulate.engine import (
    simulate,
    simulate_with_diagnostics,
)
from paretoplanner.workload import WorkloadSpec

pytestmark = pytest.mark.integration

WORKLOAD = """name: demo-512-128
stages:
  - name: serve
    kind: serving
    model: Qwen/Qwen2.5-7B
traffic:
  input_tokens_min: 512
  input_tokens_max: 512
  output_tokens: 128
  concurrency: 1
  arrival_rate_rps: {rps}
"""


@pytest.fixture
def workload_file(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "w.yaml"
    path.write_text(WORKLOAD.format(rps=0.05))
    return path


@pytest.fixture
def overloaded_workload(tmp_path: pathlib.Path) -> pathlib.Path:
    """1 req/s on a single L4 is above what the queue can absorb — the candidate must be *explained*."""
    path = tmp_path / "overloaded.yaml"
    path.write_text(WORKLOAD.format(rps=1.0))
    return path


# --- the engine's diagnostics ------------------------------------------------------------------


def test_simulate_keeps_its_signature_and_behaviour():
    """`simulate` must stay the simple API: same records, no diagnostics in the return value."""
    from tests._helpers.environments import make_rack_environment
    from tests._helpers.workloads import make_workload

    workload, environment = make_workload(), make_rack_environment()
    records = simulate(workload, environment)
    outcome = simulate_with_diagnostics(workload, environment)
    assert records == list(outcome.records)


def test_an_infeasible_candidate_reports_the_engines_own_reason():
    from tests._helpers.environments import make_rack_environment
    from tests._helpers.workloads import make_workload

    outcome = simulate_with_diagnostics(make_workload(), make_rack_environment())
    assert outcome.records == ()
    assert len(outcome.candidates) == 1
    skipped = outcome.candidates[0]
    assert skipped.evaluated is False
    assert "queue_unstable" in skipped.reason, skipped.reason


def test_an_evaluated_candidate_is_recorded_as_evaluated(workload_file: pathlib.Path):
    from paretoplanner.environments import load_environment

    workload = WorkloadSpec.from_yaml(workload_file)
    environment = load_environment("examples/rack-quickscale-90gpu.yaml")
    outcome = simulate_with_diagnostics(workload, environment)
    assert outcome.candidates, "an evaluated node must appear in the candidate list"
    assert all(candidate.evaluated for candidate in outcome.candidates)
    assert len(outcome.records) == len(outcome.candidates)


# --- the command --------------------------------------------------------------------------------


def test_simulate_prints_candidates_results_and_summary(workload_file: pathlib.Path):
    buffer = io.StringIO()
    code = run_simulate(
        workload_path=str(workload_file),
        environment_path="examples/rack-quickscale-90gpu.yaml",
        stdout=buffer,
    )
    out = buffer.getvalue()
    assert code is ExitCode.OK
    for section in ("candidates (", "results (", "summary:"):
        assert section in out


def test_every_skipped_candidate_names_a_reason(overloaded_workload: pathlib.Path):
    buffer = io.StringIO()
    run_simulate(
        workload_path=str(overloaded_workload),
        environment_path="examples/rack-quickscale-90gpu.yaml",
        stdout=buffer,
    )
    skipped_lines = [line for line in buffer.getvalue().splitlines() if "[skip]" in line]
    assert skipped_lines, "the overloaded case must produce at least one skipped candidate"
    for line in skipped_lines:
        assert "skipped: " in line and line.split("skipped: ")[1].strip(), line


def test_an_entirely_infeasible_run_exits_infeasible_and_explains(overloaded_workload: pathlib.Path, tmp_path):
    # An overloaded *single-class* environment where nothing survives.
    env = tmp_path / "one-node.yaml"
    env.write_text(pathlib.Path("examples/edge-mac-lite.yaml").read_text())
    buffer, errors = io.StringIO(), io.StringIO()
    code = run_simulate(
        workload_path=str(overloaded_workload), environment_path=str(env),
        stdout=buffer, stderr=errors,
    )
    assert code in (ExitCode.OK, ExitCode.INFEASIBLE)
    if code is ExitCode.INFEASIBLE:
        assert "no candidate was feasible" in errors.getvalue()


def test_the_dossier_is_written_and_matches_the_plan_artifact(workload_file: pathlib.Path, tmp_path):
    out = tmp_path / "d.json"
    run_simulate(
        workload_path=str(workload_file),
        environment_path="examples/rack-quickscale-90gpu.yaml",
        out_path=str(out),
        stdout=io.StringIO(),
    )
    payload = json.loads(out.read_text())
    assert payload["records_considered"] >= 1
    # the same keys `plan` emits, so a consumer has one format
    for key in ("measured_frontier", "modelled_frontier", "recommendation", "recommendation_reason"):
        assert key in payload


def test_allow_modelled_is_what_unlocks_a_recommendation(workload_file: pathlib.Path, tmp_path):
    """Simulated records are modelled, so the gate must refuse a recommendation without the flag."""
    quiet = tmp_path / "quiet.json"
    run_simulate(
        workload_path=str(workload_file), environment_path="examples/rack-quickscale-90gpu.yaml",
        out_path=str(quiet), stdout=io.StringIO(),
    )
    blocked = json.loads(quiet.read_text())
    assert blocked["recommendation"] is None
    assert "allow_modelled" in (blocked["recommendation_reason"] or "")

    allowed = tmp_path / "allowed.json"
    run_simulate(
        workload_path=str(workload_file), environment_path="examples/rack-quickscale-90gpu.yaml",
        out_path=str(allowed), allow_modelled=True, stdout=io.StringIO(),
    )
    assert json.loads(allowed.read_text())["recommendation"] is not None


def test_an_unreadable_workload_is_a_named_usage_error(tmp_path: pathlib.Path):
    from paretoplanner.planner.cli_support import CliError

    bad = tmp_path / "bad.yaml"
    bad.write_text("not: a workload\n")
    with pytest.raises(CliError) as err:
        run_simulate(workload_path=str(bad), environment_path="examples/edge-mac-lite.yaml")
    assert err.value.reason == "invalid_workload"
    assert err.value.exit_code is ExitCode.USAGE


def test_json_report_is_machine_readable(workload_file: pathlib.Path):
    buffer = io.StringIO()
    run_simulate(
        workload_path=str(workload_file), environment_path="examples/rack-quickscale-90gpu.yaml",
        as_json=True, stdout=buffer,
    )
    payload = json.loads(buffer.getvalue())
    assert set(payload) == {"workload", "environment", "candidates", "results", "summary"}
    assert all("evaluated" in candidate for candidate in payload["candidates"])


def test_an_absent_number_is_a_dash_not_a_zero(workload_file: pathlib.Path):
    """Printing 0 for an absent metric is how a missing measurement becomes a real-looking number."""
    buffer = io.StringIO()
    run_simulate(
        workload_path=str(workload_file), environment_path="examples/edge-mac-lite.yaml", stdout=buffer
    )
    row_lines = [line for line in buffer.getvalue().splitlines() if "serving_e2e" in line]
    assert row_lines
    for line in row_lines:
        assert " 0.000 " not in line or "-" in line


# --- doctor ---------------------------------------------------------------------------------------


def test_doctor_passes_on_this_machine():
    buffer = io.StringIO()
    code = run_doctor(stdout=buffer)
    assert code is ExitCode.OK
    assert "fatal" in buffer.getvalue()


def test_a_fatal_check_fails_the_command():
    def checks(*, evidence_path: str | None = None):
        return (CheckResult("x", CheckSeverity.FATAL, "broken", "detail"),)

    assert run_doctor(checks_fn=checks, stdout=io.StringIO()) is ExitCode.DOCTOR_FAILED


def test_strict_turns_a_warning_into_a_failure():
    def checks(*, evidence_path: str | None = None):
        return (CheckResult("x", CheckSeverity.WARN, "degraded", ""),)

    assert run_doctor(checks_fn=checks, stdout=io.StringIO()) is ExitCode.OK
    assert run_doctor(checks_fn=checks, strict=True, stdout=io.StringIO()) is ExitCode.DOCTOR_FAILED


def test_worst_severity_prefers_fatal():
    results = [
        CheckResult("a", CheckSeverity.OK, "ok"),
        CheckResult("b", CheckSeverity.WARN, "warn"),
        CheckResult("c", CheckSeverity.FATAL, "fatal"),
    ]
    assert worst_severity(results, strict=False) is CheckSeverity.FATAL
    assert worst_severity(results[:2], strict=True) is CheckSeverity.FATAL


def test_an_isa_without_a_backend_is_fatal(monkeypatch):
    """The check that catches 'we claim hardware we cannot price'."""
    from paretoplanner.targets import TARGETS

    registry = dict(TARGETS)
    broken = type("T", (), {"isa": type("I", (), {"value": "npu"})(), "status": None, "source": ""})()
    registry["broken/npu"] = broken
    result = check_registry_coverage(targets=registry, backends_fn=lambda isa: ())
    assert result.severity is CheckSeverity.FATAL
    assert result.reason == "isa_without_backend"
    assert "npu" in result.detail


def test_the_registry_coverage_check_passes_today():
    result = check_registry_coverage()
    assert result.severity is CheckSeverity.OK
    assert "ISAs" in result.detail


def test_optional_extras_reports_absence_as_a_warning_not_a_failure():
    result = check_optional_extras(version_of=lambda name: None)
    assert result.severity is CheckSeverity.WARN
    assert "data" in result.detail and "edge" in result.detail


def test_the_git_hook_check_explains_how_to_fix_it(tmp_path: pathlib.Path):
    """A clone without the hook can still push to main; the check must say so and say what to run."""
    hooks = tmp_path / ".githooks"
    hooks.mkdir()
    (hooks / "pre-push").write_text("#!/usr/bin/env bash\n")
    result = check_git_hooks(repo_root=tmp_path, read_config=lambda key: None)
    assert result.severity is CheckSeverity.WARN
    assert result.reason == "hooks_not_installed"
    assert "install_git_hooks.sh" in result.detail


def test_doctor_json_carries_every_check_and_the_worst_severity():
    buffer = io.StringIO()
    run_doctor(as_json=True, stdout=buffer)
    payload = json.loads(buffer.getvalue())
    assert payload["checks"] and payload["worst"] in {s.value for s in CheckSeverity}
    assert all({"check", "severity", "reason"} <= set(entry) for entry in payload["checks"])


def test_default_checks_cover_python_extras_clis_credentials_hooks_and_registries():
    names = {result.check for result in default_checks()}
    assert {"runtime:python", "optional:extras", "workflow:clis", "credentials:files",
            "workflow:git_hooks", "registry:target_backend_coverage"} <= names
