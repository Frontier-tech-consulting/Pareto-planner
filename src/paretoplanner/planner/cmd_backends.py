"""``paretoplanner backends`` — the backend matrix, and whether a given triple actually resolves.

Two questions live here because they are the same question at different resolutions:

* *what exists* — ``backends_for_isa`` over the declared backends;
* *does this one work* — ``resolve`` (physical compatibility) followed by
  :func:`paretoplanner.targets.dsl_lowering.resolve_lowering` (can anything price it).

A rejected triple is never a bare ``False``: it raises with the verdict's own reason and the candidates, so a
script and a human get the same information.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TextIO

from paretoplanner.planner.cli_support import CliError, ExitCode
from paretoplanner.standards import StageIntent
from paretoplanner.targets import BACKENDS, TARGETS
from paretoplanner.targets.backends import ResolutionVerdict, backends_for_isa, get_backend, resolve
from paretoplanner.targets.dsl_lowering import LoweredPlan, LoweringMissError, resolve_lowering
from paretoplanner.targets.isa import ISA, ISATarget


@dataclass(frozen=True)
class BackendRow:
    """One backend as the matrix reports it.

    Attributes:
        key: Backend key (``vllm``, ``llamacpp-cuda``, ...).
        isa: The instruction set it targets.
        quants: Quantisation formats it declares support for.
        status: Trust tier of the backend's declared numbers.
    """

    key: str
    isa: str
    quants: tuple[str, ...]
    status: str

    def as_dict(self) -> dict[str, Any]:
        """JSON form."""
        return {"key": self.key, "isa": self.isa, "quants": list(self.quants), "status": self.status}


def list_backends(
    *,
    isa: str | None = None,
    backends_fn: Callable[[ISA], tuple[Any, ...]] = backends_for_isa,
) -> tuple[BackendRow, ...]:
    """Project the backend registry, optionally narrowed to one ISA.

    Args:
        isa: Instruction set to filter on (``cuda``, ``rocm``, ``metal``, ``npu``, ...).
        backends_fn: Registry projection (injected for tests).

    Returns:
        Rows ordered by backend key.

    Raises:
        CliError: ``unknown_isa`` when the value is not an :class:`ISA`, ``no_matching_backends`` when the
            filter matches nothing.
    """
    if isa is None:
        selected = [(key, backend) for key, backend in BACKENDS.items()]
    else:
        try:
            wanted = ISA(isa)
        except ValueError as exc:
            raise CliError(
                "unknown_isa", f"{isa!r} is not one of {[member.value for member in ISA]}"
            ) from exc
        selected = [(backend.key, backend) for backend in backends_fn(wanted)]
    if not selected:
        raise CliError(
            "no_matching_backends", f"no backend targets isa={isa!r}", exit_code=ExitCode.INFEASIBLE
        )
    rows = []
    for key, backend in sorted(selected):
        backend_isa = getattr(backend, "isa", None)
        quants = getattr(backend, "quant", None) or getattr(backend, "quants", ())
        rows.append(
            BackendRow(
                key=key,
                isa=str(getattr(backend_isa, "value", backend_isa) or ""),
                quants=tuple(
                    str(getattr(quant, "value", quant)) for quant in (quants if isinstance(quants, (tuple, list, set)) else ())
                ),
                status=str(getattr(getattr(backend, "status", ""), "value", getattr(backend, "status", ""))),
            )
        )
    return tuple(rows)


def verify_triple(
    target_key: str,
    backend_key: str,
    quant_key: str | None = None,
    *,
    intent: StageIntent = StageIntent.DECODE,
    targets_fn: Callable[[], Mapping[str, ISATarget]] = lambda: TARGETS,
    backend_getter: Callable[[str], Any] = get_backend,
    resolver: Callable[..., ResolutionVerdict] = resolve,
    lowering_resolver: Callable[..., LoweredPlan] = resolve_lowering,
) -> tuple[ResolutionVerdict, LoweredPlan]:
    """Resolve ``(target, backend, quant)`` physically, then price it through the lowering seam.

    Args:
        target_key: Registry key for the hardware.
        backend_key: Runtime backend key.
        quant_key: Optional quantisation identifier.
        intent: Stage to price (default ``decode``).
        targets_fn: Target registry (injected).
        backend_getter: Backend lookup (injected).
        resolver: Compatibility resolver (injected).
        lowering_resolver: Lowering entry point (injected).

    Returns:
        The verdict and the plan that prices the stage.

    Raises:
        CliError: ``unknown_target`` / ``unknown_backend`` for an identifier that does not exist
            (``USAGE``); ``incompatible_triple`` when the hardware/backend pair is physically invalid, and
            ``no_lowering_plugin`` when the registry cannot price it (both ``INFEASIBLE``).
    """
    targets = targets_fn()
    if target_key not in targets:
        raise CliError("unknown_target", f"{target_key!r} is not one of {sorted(targets)}")
    try:
        backend = backend_getter(backend_key)
    except (KeyError, ValueError) as exc:
        raise CliError("unknown_backend", f"{backend_key!r}: {exc}") from exc

    target = targets[target_key]
    verdict = resolver(target, backend, quant_key)
    if not verdict.compatible:
        raise CliError(
            "incompatible_triple",
            f"{target_key} + {backend_key}"
            f"{f' @ {quant_key}' if quant_key else ''}: {getattr(verdict, 'reason', 'rejected')}",
            exit_code=ExitCode.INFEASIBLE,
        )
    try:
        plan = lowering_resolver(target, backend, intent, quant=quant_key)
    except LoweringMissError as exc:
        raise CliError(
            "no_lowering_plugin",
            f"{exc}; candidates: {list(exc.candidates)}",
            exit_code=ExitCode.INFEASIBLE,
        ) from exc
    return verdict, plan


def run_backends(
    *,
    isa: str | None = None,
    target_key: str | None = None,
    backend_key: str | None = None,
    quant_key: str | None = None,
    intent: str = "decode",
    as_json: bool = False,
    backends_fn: Callable[[ISA], tuple[Any, ...]] = backends_for_isa,
    triple_verifier: Callable[..., tuple[ResolutionVerdict, LoweredPlan]] = verify_triple,
    stdout: TextIO | None = None,
) -> ExitCode:
    """Print the matrix, or verify one triple, and return the exit code.

    Raises:
        CliError: ``missing_triple`` when only part of a triple is given; otherwise propagated.
    """
    stream = stdout if stdout is not None else sys.stdout
    if target_key is not None or backend_key is not None:
        if target_key is None or backend_key is None:
            raise CliError("missing_triple", "verifying a triple needs --target and --backend")
        try:
            stage = StageIntent(intent)
        except ValueError as exc:
            raise CliError(
                "unknown_intent", f"{intent!r} is not one of {[m.value for m in StageIntent]}"
            ) from exc
        verdict, plan = triple_verifier(
            target_key, backend_key, quant_key, intent=stage
        )
        payload = {"verdict": str(verdict), "plan": json.loads(plan.model_dump_json())}
        if as_json:
            print(json.dumps(payload, indent=2), file=stream)
        else:
            print(plan.describe(), file=stream)
        return ExitCode.OK

    rows = list_backends(isa=isa, backends_fn=backends_fn)
    if as_json:
        print(json.dumps([row.as_dict() for row in rows], indent=2), file=stream)
        return ExitCode.OK
    if not rows:
        return ExitCode.OK  # valid filter, nothing matched: a true answer
    width = max(len(row.key) for row in rows)
    for row in rows:
        quants = ",".join(row.quants) or "-"
        print(f"{row.key:<{width}}  {row.isa:<7}  {row.status:<12}  {quants}", file=stream)
    return ExitCode.OK


def render_backends(argv: Any) -> ExitCode:
    """argparse adapter."""
    return run_backends(
        isa=argv.isa,
        target_key=argv.target,
        backend_key=argv.backend,
        quant_key=argv.quant,
        intent=argv.intent,
        as_json=argv.json,
    )


__all__ = ["BackendRow", "list_backends", "render_backends", "run_backends", "verify_triple"]
