"""Gates: no timing without correctness and a measured quality signal.

A run is ``valid`` only after its gates pass. Gates are composable: a
``GateChain`` runs every gate and fails on the first failure, recording all
results so a rejected run still produces an auditable trail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    detail: str = ""


@runtime_checkable
class Gate(Protocol):
    """Anything that can judge a candidate against a baseline."""

    name: str

    def verify(self, baseline: Any, candidate: Any) -> GateResult: ...


class NumericParityGate:
    """allclose-style parity with explicit tolerance, fp16/bf16-friendly."""

    def __init__(self, atol: float = 1e-2, rtol: float = 1e-2, name: str = "parity"):
        self.name = name
        self.atol = atol
        self.rtol = rtol

    def verify(self, baseline: Any, candidate: Any) -> GateResult:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - torch optional in CI
            return GateResult(self.name, False, f"torch unavailable: {exc}")

        if not (isinstance(baseline, torch.Tensor) and isinstance(candidate, torch.Tensor)):
            return GateResult(self.name, False, "both sides must be torch tensors")
        if baseline.shape != candidate.shape:
            return GateResult(
                self.name,
                False,
                f"shape mismatch {tuple(baseline.shape)} vs {tuple(candidate.shape)}",
            )

        a = baseline.detach().float()
        b = candidate.detach().float()
        ok = torch.allclose(a, b, atol=self.atol, rtol=self.rtol)
        if ok:
            return GateResult(self.name, True, "allclose within tolerance")

        max_abs = (a - b).abs().max().item()
        scale = a.abs().max().item() or 1.0
        return GateResult(
            self.name,
            False,
            f"max_abs_err={max_abs:.3e} rel={max_abs / scale:.3e} atol={self.atol} rtol={self.rtol}",
        )


class ArgmaxAgreementGate:
    """For generative serving: fraction of argmax-agreeing positions."""

    def __init__(self, min_agreement: float = 0.99):
        self.name = "argmax_agreement"
        self.min_agreement = min_agreement

    def verify(self, baseline: Any, candidate: Any) -> GateResult:
        try:
            import torch  # noqa: F401 - availability probe only
        except ImportError as exc:  # pragma: no cover
            return GateResult(self.name, False, f"torch unavailable: {exc}")

        a = baseline.detach().float().argmax(-1)
        b = candidate.detach().float().argmax(-1)
        agreement = a.eq(b).float().mean().item()
        passed = agreement >= self.min_agreement
        return GateResult(
            self.name,
            passed,
            f"agreement={agreement:.4f} required>={self.min_agreement}",
        )


class GrammarValidityGate:
    """Structured-output rate: fraction of outputs parseable under the contract."""

    def __init__(self, min_valid_rate: float = 1.0, name: str = "grammar_validity"):
        self.name = name
        self.min_valid_rate = min_valid_rate

    def verify(self, baseline: Any, candidate: Any) -> GateResult:
        rate = float(candidate) if isinstance(candidate, (int, float)) else 0.0
        passed = rate >= self.min_valid_rate
        return GateResult(
            self.name,
            passed,
            f"valid_rate={rate:.4f} required>={self.min_valid_rate}",
        )


class QualityScoreGate:
    """Quality axis gate: candidate score must stay within a delta of baseline."""

    def __init__(self, min_score: float = 0.0, max_regression: float | None = None):
        self.name = "quality_score"
        self.min_score = min_score
        self.max_regression = max_regression

    def verify(self, baseline: Any, candidate: Any) -> GateResult:
        base_score = float(baseline) if isinstance(baseline, (int, float)) else None
        cand_score = float(candidate) if isinstance(candidate, (int, float)) else None
        if cand_score is None:
            return GateResult(self.name, False, "candidate quality score missing")
        if cand_score < self.min_score:
            return GateResult(self.name, False, f"score {cand_score:.4f} < floor {self.min_score}")
        if self.max_regression is not None and base_score is not None:
            drop = base_score - cand_score
            if drop > self.max_regression:
                return GateResult(
                    self.name,
                    False,
                    f"regression {drop:.4f} > allowed {self.max_regression}",
                )
        return GateResult(self.name, True, f"score={cand_score:.4f}")


class GateChain:
    """Run gates in order; fail fast, but record every executed result."""

    def __init__(self, gates: list[Any]):
        self.gates = list(gates)
        self.history: list[GateResult] = []

    def verify(self, baseline: Any, candidate: Any) -> GateResult:
        self.history.clear()
        for gate in self.gates:
            result = gate.verify(baseline, candidate)
            self.history.append(result)
            if not result.passed:
                return result
        return GateResult("chain", True, f"{len(self.gates)} gates passed")


class GateRegistry:
    """Open/Closed registry: specs register project-specific gates, core is closed."""

    def __init__(self) -> None:
        self._gates: dict[str, Any] = {}

    def register(self, gate: Any) -> None:
        name = getattr(gate, "name", None)
        if not name:
            raise ValueError("gate must carry a `name` attribute")
        self._gates[name] = gate

    def get(self, name: str) -> Any:
        if name not in self._gates:
            raise KeyError(f"gate {name!r} not registered; have {sorted(self._gates)}")
        return self._gates[name]

    def build_chain(self, names: list[str]) -> GateChain:
        return GateChain([self.get(name) for name in names])


class SpecGatePolicy:
    """Base class for per-spec gate policies (Spec 01 registers its own)."""

    gate_names: list[str] = []

    def chain(self, registry: GateRegistry) -> GateChain:
        return registry.build_chain(self.gate_names)


__all__ = [
    "ArgmaxAgreementGate",
    "Gate",
    "GateChain",
    "GateRegistry",
    "GateResult",
    "GrammarValidityGate",
    "NumericParityGate",
    "QualityScoreGate",
    "SpecGatePolicy",
]
