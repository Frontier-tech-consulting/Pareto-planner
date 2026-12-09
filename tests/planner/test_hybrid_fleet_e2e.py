"""A fleet environment: a phone *population* cascading into a heterogeneous GPU backend.

This is the shape the product runs — not one phone against one GPU. Before this, `simulate()` handled
`RackEnvironment` and `EdgeEnvironment` and **silently returned nothing for a `HybridEnvironment`**, which is
exactly the combination the product is: the command printed an empty table with no candidates and no reason.

The tests assert three things a fleet report has to get right: both halves are priced, every row says which
tier it came from, and a phone is priced with the numerics it declared.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from paretoplanner.environments import load_environment
from paretoplanner.planner.cli_support import ExitCode
from paretoplanner.planner.cmd_simulate import run_simulate
from paretoplanner.simulate.engine import simulate, simulate_with_diagnostics
from paretoplanner.workload import WorkloadSpec
from tests._helpers.paths import EXAMPLES_DIR

pytestmark = pytest.mark.integration

FLEET = "fleet-qualcomm-edge-cloud.yaml"


@pytest.fixture(scope="module")
def fleet_workload() -> WorkloadSpec:
    """A workload whose arrival rate one node can actually absorb, so candidates are evaluated."""
    return WorkloadSpec.from_yaml(EXAMPLES_DIR / "quickscale-rag.yaml")


def test_a_hybrid_environment_produces_records_from_both_tiers(fleet_workload: WorkloadSpec):
    """Regression: a hybrid returned zero records, so the product's own topology was unpriceable."""
    outcome = simulate_with_diagnostics(fleet_workload, load_environment(EXAMPLES_DIR / FLEET))
    tiers = {record.config["cascade_tier"] for record in outcome.records}
    assert tiers == {"edge", "cloud"}


def test_every_candidate_carries_its_tier(fleet_workload: WorkloadSpec):
    outcome = simulate_with_diagnostics(fleet_workload, load_environment(EXAMPLES_DIR / FLEET))
    assert outcome.candidates
    assert {candidate.tier for candidate in outcome.candidates} == {"edge", "cloud"}


def test_the_phone_fleet_is_priced_with_the_numerics_it_declared(fleet_workload: WorkloadSpec):
    """An int8 handset priced at fp16 was skipped for 'lacking an fp16 peak' — the declaration was ignored."""
    outcome = simulate_with_diagnostics(fleet_workload, load_environment(EXAMPLES_DIR / FLEET))
    edge = [record for record in outcome.records if record.config["cascade_tier"] == "edge"]
    assert edge, "the fleet declares 100 devices; at least one must be priceable"
    for record in edge:
        assert record.config["quant"] in {"qnn-w8a8", "qnn-w4a16"}, record.config


def test_both_tiers_carry_a_cost_so_the_comparison_is_possible(fleet_workload: WorkloadSpec):
    """A tier with no USD/1M cannot be compared with another; the fleet declares a cost for each half."""
    outcome = simulate_with_diagnostics(fleet_workload, load_environment(EXAMPLES_DIR / FLEET))
    for record in outcome.records:
        assert record.cost is not None, record.device.name
        block = record.cost.sovereign_capex
        assert block is not None and block.usd_per_1m_tokens > 0, record.device.name


def test_simulate_keeps_its_signature_for_a_hybrid(fleet_workload: WorkloadSpec):
    environment = load_environment(EXAMPLES_DIR / FLEET)
    assert simulate(fleet_workload, environment) == list(
        simulate_with_diagnostics(fleet_workload, environment).records
    )


def test_a_cloud_opex_declaration_without_a_rate_is_unpriced_not_free():
    """0.0 would make every such record free and let it win every frontier it entered."""
    from paretoplanner.environments import EnvironmentCost
    from paretoplanner.simulate.engine import _build_cost

    class _Env:
        cost = EnvironmentCost(model="cloud_opex")

    assert _build_cost(_Env(), decode_tok_s_per_device=10.0, total_devices=1) is None


def test_the_cli_reports_the_fleet_with_tiers(fleet_workload: WorkloadSpec):
    buffer = io.StringIO()
    code = run_simulate(
        workload_path=str(EXAMPLES_DIR / "quickscale-rag.yaml"),
        environment_path=str(EXAMPLES_DIR / FLEET),
        stdout=buffer,
    )
    out = buffer.getvalue()
    assert code is ExitCode.OK
    assert "[edge]" in out and "[cloud]" in out
    assert "tier" in out  # the results table gains the tier column for a cascade


def test_the_fleet_dossier_lists_both_tiers(fleet_workload: WorkloadSpec, tmp_path: Path):
    out = tmp_path / "fleet.json"
    run_simulate(
        workload_path=str(EXAMPLES_DIR / "quickscale-rag.yaml"),
        environment_path=str(EXAMPLES_DIR / FLEET),
        out_path=str(out),
        allow_modelled=True,
        stdout=io.StringIO(),
    )
    payload = json.loads(out.read_text())
    assert payload["records_considered"] >= 2
    assert payload["environment"] == "fleet-qualcomm-edge-cloud"
