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
from paretoplanner.planner.cmd_simulate import SimulatedRow, _summary, run_simulate
from paretoplanner.simulate.engine import (
    CandidateOutcome,
    SimulationOutcome,
    simulate,
    simulate_with_diagnostics,
)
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


def test_each_tier_is_costed_from_its_own_declaration(fleet_workload: WorkloadSpec):
    """A tier with no USD/1M cannot be compared; and a tier must not be billed another tier's capital.

    The fleet declares a phone capex and a datacentre capex separately. Before the fix, the fleet-level figure
    was copied onto the cloud rack, so every cloud row claimed the whole fleet's capital.
    """
    environment = load_environment(EXAMPLES_DIR / FLEET)
    outcome = simulate_with_diagnostics(fleet_workload, environment)
    by_tier: dict[str, list] = {}
    for record in outcome.records:
        by_tier.setdefault(record.config["cascade_tier"], []).append(record)
        assert record.cost is not None, record.device.name
        assert record.cost.sovereign_capex is not None, record.device.name
        assert record.cost.sovereign_capex.usd_per_1m_tokens > 0, record.device.name
    # Each tier has at least one priced row, and the two tiers price from different capital sums.
    edge, cloud = by_tier["edge"], by_tier["cloud"]
    assert edge and cloud
    edge_usd = {round(r.cost.sovereign_capex.usd_per_1m_tokens, 6) for r in edge}
    cloud_usd = {round(r.cost.sovereign_capex.usd_per_1m_tokens, 6) for r in cloud}
    assert edge_usd.isdisjoint(cloud_usd), "a shared figure means one tier inherited the other's capex"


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
    code = run_simulate(
        workload_path=str(EXAMPLES_DIR / "quickscale-rag.yaml"),
        environment_path=str(EXAMPLES_DIR / FLEET),
        out_path=str(out),
        allow_modelled=True,
        stdout=io.StringIO(),
    )
    assert code is ExitCode.OK
    payload = json.loads(out.read_text())
    assert payload["environment"] == "fleet-qualcomm-edge-cloud"
    # "Both tiers" must be checkable. The frontiers hold only non-dominated points — the phones are dominated
    # on cost *and* latency, which is itself the finding — so the check is on what was considered.
    assert payload["records_considered"] == 4, payload["records_considered"]
    assert payload["dominated_count"] >= 1, "the fleet's phones should be dominated by the GPUs"
    assert payload["provenance_counts"]


# --- the review's findings, pinned ---------------------------------------------------------------


def test_a_declaration_we_cannot_price_fails_closed_by_name():
    """w8/int16 (Hexagon A16) has no QuantId whose byte width matches; pricing it as A8 was the bug."""
    from paretoplanner.simulate.engine import _quant_for_edge_device

    device = type("D", (), {"target": "qualcomm/x", "numerics": type("N", (), {
        "weight_dtype": type("W", (), {"value": "w8"})(),
        "activation_dtype": type("A", (), {"value": "int16"})(),
    })()})()
    with pytest.raises(ValueError, match="unmapped_edge_numerics"):
        _quant_for_edge_device(device, "qai-hub")


def test_an_undeclared_device_does_not_silently_default_to_fp16():
    """The old path assumed fp16, which is how the handsets were mispriced in the first place."""
    from paretoplanner.simulate.engine import _quant_for_edge_device

    device = type("D", (), {"target": "qualcomm/x", "numerics": None})()
    with pytest.raises(ValueError, match="undeclared_edge_numerics"):
        _quant_for_edge_device(device, "qai-hub")


def test_mlx_implies_its_format_only_when_nothing_is_declared():
    from paretoplanner.simulate.engine import _quant_for_edge_device
    from paretoplanner.targets import QuantId

    assert _quant_for_edge_device(type("D", (), {"target": "apple/x", "numerics": None})(), "mlx") is QuantId.MLX_4BIT_G64
    declared_fp16 = type("D", (), {"target": "apple/x", "numerics": type("N", (), {
        "weight_dtype": type("W", (), {"value": "fp16"})(),
        "activation_dtype": type("A", (), {"value": "fp16"})(),
    })()})()
    assert _quant_for_edge_device(declared_fp16, "mlx") is QuantId.FP16


def test_an_unpriceable_cost_model_is_absent_not_astronomical():
    """Clamping a zero throughput to 1e-6 produced a finite, enormous USD/1M that looked like a price."""
    from paretoplanner.environments import EnvironmentCost
    from paretoplanner.simulate.engine import _build_cost

    class _Env:
        cost = EnvironmentCost(model="sovereign_capex", capex_usd=1000.0, amortization_months=12, power_kw=1.0)

    assert _build_cost(_Env(), decode_tok_s_per_device=0.0, total_devices=4) is None


def test_an_incomplete_capex_model_raises_a_named_error():
    from paretoplanner.environments import EnvironmentCost
    from paretoplanner.simulate.engine import _build_cost

    class _Env:
        # Model validation already requires capex/amortisation, so the guard is exercised on a constructed
        # instance — that is the only way a partially declared cost can reach the pricer at all.
        cost = EnvironmentCost.model_construct(
            model="sovereign_capex", capex_usd=None, amortization_months=None
        )

    with pytest.raises(ValueError, match="incomplete_sovereign_capex"):
        _build_cost(_Env(), decode_tok_s_per_device=10.0, total_devices=1)


def test_an_edge_capex_model_without_power_is_refused():
    """0.1 kW was invented for edge tiers; a fleet that does not declare its draw cannot be priced."""
    from paretoplanner.environments import EdgeDevice, EdgeEnvironment, EnvironmentCost
    from paretoplanner.simulate.engine import _build_cost

    env = EdgeEnvironment(
        name="e",
        cost=EnvironmentCost(model="sovereign_capex", capex_usd=1000.0, amortization_months=12),
        devices=[EdgeDevice(target="apple/a18-pro", count=1, runtime="litert-lm", backend="gpu")],
    )
    with pytest.raises(ValueError, match="missing_edge_power_kw"):
        _build_cost(env, decode_tok_s_per_device=10.0, total_devices=1)


def test_the_report_says_when_rows_are_unpriced(fleet_workload: WorkloadSpec, tmp_path: Path):
    """A 'cheapest' chosen among priced rows only must say so, or it looks like it beat an unpriced one."""

    rows = [
        SimulatedRow("a", "serving_e2e", "phone", 5.0, 400.0, 200.0, None, "modelled", "", "edge"),
        SimulatedRow("b", "serving_e2e", "gpu", 50.0, 100.0, 20.0, 1.0, "modelled", "", "cloud"),
    ]
    outcome = SimulationOutcome(
        records=(),
        candidates=(
            CandidateOutcome("phone", "qai-hub", "qnn-w8a8", True, "", "edge"),
            CandidateOutcome("gpu", "vllm", "fp8-e4m3", True, "", "cloud"),
        ),
    )
    summary = _summary(rows, outcome)
    assert summary["unpriced"] == 1
    assert summary["cheapest"]["device"] == "gpu"
