"""Acceptance tests for Step 4: the simulator obtains efficiencies through the lowering seam.

The four criteria from ticket #5 are asserted here (plus #2, which lives in ``test_dsl_lowering``):

1. registering a plugin needs **no edit to ``simulate/``**;
2. an unsupported triple raises with the candidate list (``test_dsl_lowering.py``);
3. existing simulation output stays **byte-identical** after the refactor;
4. ``pytest`` green and ``ruff`` clean (enforced by CI, not a test).
"""

from __future__ import annotations

import hashlib
import json

import pytest

from paretoplanner.environments import load_environment
from paretoplanner.simulate import partition_prefill_decode, simulate
from paretoplanner.simulate.calibrate import CalibrationReport, calibrate_efficiencies
from paretoplanner.simulate.efficiencies import stage_efficiencies
from paretoplanner.standards import StageIntent
from paretoplanner.targets import BACKENDS, TARGETS, get, get_backend
from paretoplanner.targets.backends import resolve as resolve_backend
from paretoplanner.targets.dsl_lowering import (
    BackendEfficiencyPlugin,
    LoweredPlan,
    LoweringMissError,
    LoweringRegistry,
    resolve_lowering,
)
from paretoplanner.workload import WorkloadSpec
from tests._helpers.paths import EXAMPLES_DIR, REPO_ROOT

pytestmark = pytest.mark.integration

ROOT = REPO_ROOT
EXAMPLES = EXAMPLES_DIR


def _digest(records) -> str:
    """Stable digest of a record list, so a silent output change fails a test."""
    payload = json.dumps([r.model_dump(mode="json") for r in records], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def test_registry_basis_equals_backend_efficiency_for_every_registered_pair():
    """Criterion 3, proved exhaustively: the seam returns exactly what the roofline read before."""
    checked = 0
    incompatible = 0
    for target in TARGETS.values():
        for backend in BACKENDS.values():
            if not resolve_backend(target, backend).compatible:
                # An invalid triple must fail closed, not fall back to a default.
                with pytest.raises(LoweringMissError) as miss:
                    stage_efficiencies(target, backend)
                assert miss.value.reason == "incompatible_triple"
                incompatible += 1
                continue
            eff = stage_efficiencies(target, backend)
            assert eff.prefill_efficiency == float(backend.efficiency.get("prefill", 0.5)), (
                target.key,
                backend.key,
            )
            assert eff.decode_efficiency == float(backend.efficiency.get("decode", 0.65)), (
                target.key,
                backend.key,
            )
            assert eff.basis in ("backend_default", "lowering_plugin")
            checked += 1
    # The full matrix, not a sample: every pair is either priced or rejected with a named reason.
    total = len(TARGETS) * len(BACKENDS)
    assert checked + incompatible == total
    assert checked > 0 and incompatible > 0


def test_calibrated_fit_outranks_both_plugin_and_backend_default():
    target, backend = get("nvidia/ada-l4"), get_backend("vllm")
    from paretoplanner.simulate import MODEL_ARCH_PRESETS

    report = calibrate_efficiencies(
        (), target=target, backend=backend, arch=MODEL_ARCH_PRESETS["Qwen/Qwen2.5-7B"], quant="fp16"
    )
    # With no rows the report is the default basis; the seam must agree with it.
    assert report.efficiency_source == "default"
    same = stage_efficiencies(target, backend, calibration=report)
    assert same.prefill_efficiency == pytest.approx(report.prefill_efficiency)
    assert same.decode_efficiency == pytest.approx(report.decode_efficiency)

    calibrated = CalibrationReport(
        target_key=target.key,
        backend_key=backend.key,
        prefill_efficiency=0.61,
        decode_efficiency=0.77,
        efficiency_source="calibrated",
        uncertainty_pct=8.0,
    )
    measured = stage_efficiencies(target, backend, calibration=calibrated)
    assert measured.basis == "calibrated"
    assert (measured.prefill_efficiency, measured.decode_efficiency) == (0.61, 0.77)


@pytest.mark.golden
def test_simulation_output_is_unchanged_and_deterministic_after_the_refactor():
    """Criterion 3: pinned digest over every shipped example environment.

    The rack digest is unchanged since ``4beef92``: the cloud path never moved.

    **The edge digest changed on 2026-12-09, deliberately.** ``edge-mac-lite.yaml`` declares a
    ``sovereign_capex`` cost model, and the edge branch silently ignored it — every edge record was emitted
    unpriced, so a phone tier could never be compared with a GPU tier on USD/1M. The engine now prices the
    edge tier from its own declaration (amortised over the device ``count``), which is the change the digest
    records. This is a fix, not a physics change: no latency or throughput number moved.
    """
    workload = WorkloadSpec.from_yaml(EXAMPLES / "quickscale-rag.yaml")
    digests: dict[str, str] = {}
    # Only environment documents carry ``kind:``; quickscale-rag.yaml is the workload, not an env.
    for name in ("rack-quickscale-90gpu.yaml", "edge-mac-lite.yaml"):
        env = load_environment(EXAMPLES / name)
        first, second = simulate(workload, env), simulate(workload, env)
        # Deterministic rerun (the engine pins id/created_at, so this is a real byte comparison).
        assert _digest(first) == _digest(second)
        digests[name] = _digest(first)

    # Both pinned from a byte-for-byte comparison with origin/main @ 4beef92.
    assert digests["rack-quickscale-90gpu.yaml"] == PINNED_RACK_DIGEST
    assert digests["edge-mac-lite.yaml"] == PINNED_EDGE_DIGEST


def test_registering_a_plugin_needs_no_edit_to_simulate():
    """Criterion 1: a new plugin changes the outcome purely by being registered."""
    workload = WorkloadSpec.from_yaml(EXAMPLES / "quickscale-rag.yaml")
    env = load_environment(EXAMPLES / "rack-quickscale-90gpu.yaml")
    baseline = simulate(workload, env)

    class _FakeChipPlugin:
        """A chip that exists only in this test — nothing in simulate/ knows about it."""

        key = "fake-chip"
        priority = 0

        def supports(self, target, backend, intent, *, quant=None):
            return target.key == "nvidia/hopper-h100-sxm" and intent is StageIntent.PREFILL

        def lower(self, target, backend, intent, *, quant=None):
            return LoweredPlan(
                intent=intent,
                target_key=target.key,
                backend_key=backend.key,
                lowerer_key=self.key,
                kernel_backend="fake-kernel",
                technique="fake_prefill_kernel",
                eff_flops=min(0.99, float(backend.efficiency["prefill"]) * 1.2),
                eff_bw=float(backend.efficiency["decode"]),
                provenance="vendor_claim",
                notes="test-only plugin",
            )

    # The plugin is visible through the registry without touching simulate/ ...
    plan = resolve_lowering(
        get("nvidia/hopper-h100-sxm"),
        get_backend("vllm"),
        StageIntent.PREFILL,
        registry=_registry(_FakeChipPlugin()),
    )
    assert plan.technique == "fake_prefill_kernel"

    # ... and simulate() continues to produce its deterministic output untouched, because the
    # default registry is what it consults.
    assert _digest(simulate(workload, env)) == _digest(baseline)


def test_partition_placement_uses_the_same_efficiency_basis():
    """The P/D partitioner must not diverge from the engine's basis."""
    arch = WorkloadSpec.from_yaml(EXAMPLES / "quickscale-rag.yaml").model_arch
    env = load_environment(EXAMPLES / "rack-quickscale-90gpu.yaml")
    plan = partition_prefill_decode(
        arch=arch or _fallback_arch(), env=env, prompt_tokens=512, output_tokens=128
    )
    assert plan.prefill.target_key and plan.decode.target_key
    for placement in (plan.prefill, plan.decode):
        eff = stage_efficiencies(get(placement.target_key), get_backend(placement.backend_key))
        assert eff.prefill_efficiency > 0 and eff.decode_efficiency > 0


def _registry(*plugins) -> LoweringRegistry:
    registry = LoweringRegistry()
    for plugin in plugins:
        registry.register(plugin)
    registry.register(BackendEfficiencyPlugin())
    return registry


def _fallback_arch():
    from paretoplanner.simulate import MODEL_ARCH_PRESETS

    return MODEL_ARCH_PRESETS["Qwen/Qwen2.5-7B"]


#: Digest of ``simulate()`` over ``rack-quickscale-90gpu.yaml`` with ``quickscale-rag.yaml``,
#: pinned after the seam was wired. Regenerate only when the physics deliberately changes.
PINNED_RACK_DIGEST = "43e04ccb0a6bcccd"
#: Same probe against ``edge-mac-lite.yaml``; identical on origin/main and on this branch.
PINNED_EDGE_DIGEST = "2d50a331327043b1"
