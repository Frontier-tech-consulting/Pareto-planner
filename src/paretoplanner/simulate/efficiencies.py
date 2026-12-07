"""Stage-efficiency resolution for the simulator: calibrated > lowering plugin > backend default.

This is the single place the simulation engine and the prefill/decode partitioner obtain the two
efficiency numbers the roofline consumes. It exists so ``simulate/`` never reads a vendor table or
branches on an ISA directly: it asks the lowering registry (Spec 13 §8), whose plugins import the
real kernel package for the target's hardware.

Precedence (each step recorded in :attr:`EfficiencyBasis`):

1. **calibrated** — a fit over at least three real rows (:func:`simulate.calibrate.calibrate_efficiencies`).
2. **lowering plugin** — a plugin that actually bound a kernel package for this target
   (``plugin_imported``), e.g. FlashInfer or torch SDPA.
3. **backend default** — ``RuntimeBackend.efficiency``, which is what the simulator read before the
   registry existed and therefore keeps existing output byte-identical.

Efficiency never *rises* because a plugin exists: a plugin that merely binds a package reports the
backend basis (its plan says so), so wiring the registry cannot silently inflate a frontier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from paretoplanner.simulate.calibrate import CalibrationReport
from paretoplanner.standards import StageIntent
from paretoplanner.targets import ISATarget, RuntimeBackend
from paretoplanner.targets.dsl_lowering import LoweredPlan, resolve_lowering

#: Which source supplied the efficiencies the roofline consumed.
EfficiencyBasis = Literal["calibrated", "lowering_plugin", "backend_default"]


@dataclass(frozen=True)
class StageEfficiencies:
    """The efficiency pair handed to :func:`simulate.roofline.evaluate_roofline`.

    Attributes:
        prefill_efficiency: Fraction of peak FLOP/s usable for prefill, in ``(0, 1]``.
        decode_efficiency: Fraction of peak memory bandwidth usable for decode, in ``(0, 1]``.
        basis: Which source supplied the pair.
        prefill_plan: Lowering plan for prefill, when a plugin produced one.
        decode_plan: Lowering plan for decode, when a plugin produced one.
    """

    prefill_efficiency: float
    decode_efficiency: float
    basis: EfficiencyBasis
    prefill_plan: LoweredPlan | None = None
    decode_plan: LoweredPlan | None = None

    @property
    def technique(self) -> str:
        """The bound prefill technique, or an empty string when nothing was bound."""
        return self.prefill_plan.technique if self.prefill_plan else ""


def _lower(
    target: ISATarget, backend: RuntimeBackend, intent: StageIntent, quant: Any | None
) -> LoweredPlan:
    """Resolve one stage through the registry, letting a miss propagate.

    A miss is never swallowed: ``incompatible_triple`` means the pair is physically invalid, and
    ``no_lowering_plugin`` means the registry is misconfigured (``BackendEfficiencyPlugin`` is always
    registered for prefill/decode). Both must reach the caller with their named reason and candidate
    list, because a silent fallback to ``0.5``/``0.65`` is exactly the "no silent defaults" violation
    the repository forbids.

    Args:
        target: The silicon the stage would run on.
        backend: The runtime backend.
        intent: The stage to price.
        quant: Optional quantisation, forwarded to compatibility checks and the plugins.

    Returns:
        The plugin's :class:`~paretoplanner.targets.dsl_lowering.LoweredPlan`.

    Raises:
        LoweringMissError: When the triple is incompatible or no plugin serves the stage.
    """
    return resolve_lowering(target, backend, intent, quant=quant)


def stage_efficiencies(
    target: ISATarget,
    backend: RuntimeBackend,
    *,
    quant: Any | None = None,
    calibration: CalibrationReport | None = None,
) -> StageEfficiencies:
    """Resolve the efficiency pair for ``(target, backend, quant)`` with documented precedence.

    Args:
        target: The silicon the workload would run on.
        backend: The runtime backend.
        quant: Optional quantisation, forwarded to compatibility checks and the plugins.
        calibration: Result of :func:`simulate.calibrate.calibrate_efficiencies` when real rows
            exist. Calibrated values always win, because a measurement outranks a model.

    Returns:
        A :class:`StageEfficiencies`. ``basis`` states which source won, and the plans (when present)
        name the real kernel technique that was bound.
    """
    prefill_plan = _lower(target, backend, StageIntent.PREFILL, quant)
    decode_plan = _lower(target, backend, StageIntent.DECODE, quant)

    plugin_bound = any(
        plan is not None and plan.kernel_backend for plan in (prefill_plan, decode_plan)
    )

    # A real fit outranks any model, and ``calibrate_efficiencies`` already reports which it is.
    if calibration is not None and calibration.efficiency_source == "calibrated":
        return StageEfficiencies(
            prefill_efficiency=calibration.prefill_efficiency,
            decode_efficiency=calibration.decode_efficiency,
            basis="calibrated",
            prefill_plan=prefill_plan,
            decode_plan=decode_plan,
        )

    # The plugin's plan already carries the backend basis (it never manufactures an uplift), so the
    # values are identical to the pre-registry path whether or not a package was bound. What changes
    # is that ``basis`` and ``technique`` now name what was actually bound.
    prefill_eff = prefill_plan.eff_flops if prefill_plan is not None else None
    decode_eff = decode_plan.eff_bw if decode_plan is not None else None
    if prefill_eff is None or decode_eff is None:
        return StageEfficiencies(
            prefill_efficiency=float(backend.efficiency.get("prefill", 0.5)),
            decode_efficiency=float(backend.efficiency.get("decode", 0.65)),
            basis="backend_default",
            prefill_plan=prefill_plan,
            decode_plan=decode_plan,
        )
    return StageEfficiencies(
        prefill_efficiency=prefill_plan.eff_flops,
        decode_efficiency=decode_plan.eff_bw,
        basis="lowering_plugin" if plugin_bound else "backend_default",
        prefill_plan=prefill_plan,
        decode_plan=decode_plan,
    )


__all__ = [
    "EfficiencyBasis",
    "StageEfficiencies",
    "stage_efficiencies",
]
