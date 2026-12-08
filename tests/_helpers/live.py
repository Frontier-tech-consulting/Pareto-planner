"""The single live-infrastructure gate registry, with cost guards.

Eight modules currently write their own ``skipif`` over scattered environment variables
(``PARETO_GPU_TESTS``, ``PARETO_MODAL_TESTS``, ``PARETO_PROBE_TESTS``, ``PARETO_FIREWORKS_TESTS``,
``PARETO_AMD_SSH``, ``PARETO_MODAL_GPU``). Each gate below states what it touches, what it costs, and
what it needs; a test opts in with ``@live_gate("modal-h100")`` and nothing spends money by default.

Design rules
------------
* **Skip by default.** A gate is open only when its environment variable is set to ``"1"`` *and* its
  prerequisites are satisfied.
* **Fail closed with a reason.** A closed gate produces a readable skip reason naming the variable
  and the missing prerequisite, never a bare ``skip``.
* **Budget first.** :func:`budget_allows` is checked before any spend, against the same
  ``< $2`` ceiling the existing probes use.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import pytest

from tests._helpers.deps import missing_modules

#: Hard ceiling for a single live test run, matching the probe tools' guard (USD).
DEFAULT_BUDGET_USD: float = 2.00


class LiveGateError(RuntimeError):
    """Raised when a live run would exceed its declared budget."""

    def __init__(self, gate: str, requested_usd: float, ceiling_usd: float) -> None:
        self.gate = gate
        self.requested_usd = requested_usd
        self.ceiling_usd = ceiling_usd
        super().__init__(
            f"gate {gate!r} would spend ${requested_usd:.4f}, above the ${ceiling_usd:.2f} ceiling"
        )


@dataclass(frozen=True)
class LiveGate:
    """One live-infrastructure capability a test may opt into.

    Attributes:
        name: Gate identifier used in ``@live_gate(...)``.
        env_var: Environment variable that opens the gate (``"1"``).
        touches: What the gate actually talks to, in plain words.
        requires: Importable modules that must be present (for example ``"modal"``).
        cost_per_run_usd: Upper-bound spend for one run, in USD (``vendor_claim``).
        docs: Where the operator handbook for this gate lives.
    """

    name: str
    env_var: str
    touches: str
    requires: tuple[str, ...] = ()
    cost_per_run_usd: float = 0.0
    docs: str = "docs/ci.md"

    def closed_reason(self) -> str | None:
        """Why the gate is closed, or ``None`` when it is open."""
        if os.environ.get(self.env_var) != "1":
            return f"set {self.env_var}=1 to enable ({self.touches})"
        missing = missing_modules(list(self.requires))
        if missing:
            return f"{self.env_var}=1 but missing packages: {missing}"
        return None

    def is_open(self) -> bool:
        """Whether the gate is open on this host."""
        return self.closed_reason() is None


#: Every live capability the suite knows about. Adding one is a single entry here, not a new skipif.
LIVE_GATES: dict[str, LiveGate] = {
    gate.name: gate
    for gate in (
        LiveGate(
            name="modal-l4",
            env_var="PARETO_MODAL_TESTS",
            touches="Modal NVIDIA L4 (device name, VRAM, D2D bandwidth, host RAM)",
            requires=("modal",),
            cost_per_run_usd=0.013,
        ),
        LiveGate(
            name="modal-a100",
            env_var="PARETO_MODAL_TESTS",
            touches="Modal NVIDIA A100-40GB",
            requires=("modal",),
            cost_per_run_usd=0.053,
        ),
        LiveGate(
            name="modal-h100",
            env_var="PARETO_MODAL_TESTS",
            touches="Modal NVIDIA H100 (Hopper, sm_90) — FlashAttention-3",
            requires=("modal",),
            cost_per_run_usd=0.60,
        ),
        LiveGate(
            name="host-probe",
            env_var="PARETO_PROBE_TESTS",
            touches="This Apple Silicon host (MLX bandwidth, NVMe read, USB iPhone identity)",
            cost_per_run_usd=0.0,
        ),
        LiveGate(
            name="qai-hub",
            env_var="PARETO_PROBE_TESTS",
            touches="Qualcomm AI Hub Workbench (cloud Samsung Galaxy S24 QNN profiling)",
            requires=("qai_hub",),
            cost_per_run_usd=0.0,
        ),
        LiveGate(
            name="gcp-ddp",
            env_var="PARETO_DDP_TESTS",
            touches="Google Cloud Developer Device Platform (rented physical S24, gcloud alpha device-run)",
            requires=("google.cloud",),
            cost_per_run_usd=5.00,
        ),
        LiveGate(
            name="qovery-gke",
            env_var="PARETO_QOVERY_TESTS",
            touches="Qovery BYOK GKE cluster + Envoy Gateway (WAN bytes, vLLM /metrics, streaming)",
            requires=("qovery",),
            cost_per_run_usd=0.0,
        ),
        LiveGate(
            name="gpu-probe",
            env_var="PARETO_GPU_TESTS",
            touches="A locally attached NVIDIA/AMD device",
            cost_per_run_usd=0.0,
        ),
        LiveGate(
            name="fireworks",
            env_var="PARETO_FIREWORKS_TESTS",
            touches="Fireworks serverless inference API",
            requires=("requests",),
            cost_per_run_usd=0.50,
        ),
        LiveGate(
            name="litert-lm-device",
            env_var="PARETO_LITERT_TESTS",
            touches="A local .litertlm bundle through the LiteRT-LM engine (on-device LLM)",
            requires=("litert_lm",),
            cost_per_run_usd=0.0,
        ),
        LiveGate(
            name="vllm-endpoint",
            env_var="PARETO_VLLM_TESTS",
            touches="A deployed vLLM endpoint over HTTPS (/metrics cache_config_info, streaming)",
            cost_per_run_usd=0.0,
        ),
        LiveGate(
            name="bigquery",
            env_var="PARETO_BIGQUERY_TESTS",
            touches="Google BigQuery (one SELECT job against the configured project; bytes scanned)",
            requires=("google.cloud.bigquery",),
            cost_per_run_usd=0.02,
        ),
        LiveGate(
            name="amd-ssh",
            env_var="PARETO_AMD_SSH",
            touches="An AMD ROCm host reached over SSH",
            cost_per_run_usd=0.0,
        ),
    )
}


def live_gate(name: str, *, budget_usd: float = DEFAULT_BUDGET_USD) -> Any:
    """Return a ``skipif`` marker for the named live gate.

    Usage::

        @live_gate("modal-h100")
        def test_flash_attention_3_runs_on_hopper(): ...

    Args:
        name: A key of :data:`LIVE_GATES`.
        budget_usd: Ceiling for this run; a gate costing more is refused at collection time.

    Returns:
        A ``pytest.mark.skipif`` marker carrying a readable reason.

    Raises:
        KeyError: When ``name`` is not a declared gate, listing the declared ones.
        LiveGateError: When the gate's cost exceeds ``budget_usd``.
    """
    try:
        gate = LIVE_GATES[name]
    except KeyError as exc:
        raise KeyError(f"unknown live gate {name!r}; declared: {sorted(LIVE_GATES)}") from exc
    if gate.cost_per_run_usd > budget_usd:
        raise LiveGateError(name, gate.cost_per_run_usd, budget_usd)
    return pytest.mark.skipif(not gate.is_open(), reason=gate.closed_reason() or "")


def require_live_gate(name: str, *, budget_usd: float = DEFAULT_BUDGET_USD) -> LiveGate:
    """Return the gate or skip the calling test with its reason (for imperative use).

    Args:
        name: A key of :data:`LIVE_GATES`.
        budget_usd: Ceiling for this run.

    Returns:
        The opened :class:`LiveGate`.

    Raises:
        KeyError: When ``name`` is not declared.
        LiveGateError: When the gate's cost exceeds ``budget_usd``.
    """
    gate = LIVE_GATES.get(name)
    if gate is None:
        raise KeyError(f"unknown live gate {name!r}; declared: {sorted(LIVE_GATES)}")
    if gate.cost_per_run_usd > budget_usd:
        raise LiveGateError(name, gate.cost_per_run_usd, budget_usd)
    reason = gate.closed_reason()
    if reason is not None:
        pytest.skip(reason)
    return gate


def budget_allows(name: str, *, runs: int = 1, budget_usd: float = DEFAULT_BUDGET_USD) -> bool:
    """Whether ``runs`` executions of ``name`` stay inside ``budget_usd``.

    Args:
        name: A key of :data:`LIVE_GATES`.
        runs: How many executions are planned (``>= 1``).
        budget_usd: Ceiling for the plan.

    Returns:
        ``True`` when the planned spend fits.

    Raises:
        KeyError: When ``name`` is not declared.
        ValueError: When ``runs < 1``.
    """
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")
    gate = LIVE_GATES.get(name)
    if gate is None:
        raise KeyError(f"unknown live gate {name!r}; declared: {sorted(LIVE_GATES)}")
    return gate.cost_per_run_usd * runs <= budget_usd


def open_gates() -> tuple[str, ...]:
    """Names of the gates currently open on this host (for a CI banner or a dry run)."""
    return tuple(name for name, gate in LIVE_GATES.items() if gate.is_open())


__all__ = [
    "DEFAULT_BUDGET_USD",
    "LIVE_GATES",
    "LiveGate",
    "LiveGateError",
    "budget_allows",
    "live_gate",
    "open_gates",
    "require_live_gate",
]
