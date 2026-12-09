"""``paretoplanner targets`` — list the hardware the planner believes in, and why it believes it.

The point of this command is auditability: a reviewer must be able to see, for every target, the trust tier of
the numbers behind it. So the status is **derived** from the target's own provenance, never from a list kept
alongside the command — a hardcoded list is a gate that cannot fail.

Dependency inversion: ``run_targets`` takes its target table, its derivation and its streams as keyword-only
arguments defaulted to production values. Tests pass three-line fakes; no monkeypatching of module globals.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TextIO

from paretoplanner.evidence import EvidenceStatus, min_trust
from paretoplanner.planner.cli_support import CliError, ExitCode
from paretoplanner.targets import TARGETS
from paretoplanner.targets.isa import ISATarget


@dataclass(frozen=True)
class TargetRow:
    """One target as the command reports it.

    Attributes:
        key: Registry key (``nvidia/ada-l4``).
        isa: Instruction-set family (``cuda``, ``npu``, ...).
        status: Derived trust tier for the target's numbers.
        source: Where the numbers came from, as declared.
        notes: The target's own one-line note.
    """

    key: str
    isa: str
    status: EvidenceStatus
    source: str
    notes: str

    def as_dict(self) -> dict[str, str]:
        """JSON form."""
        return {
            "key": self.key,
            "isa": self.isa,
            "status": self.status.value,
            "source": self.source,
            "notes": self.notes,
        }


def derive_target_status(
    target: ISATarget,
    *,
    trust_fn: Callable[..., EvidenceStatus] = min_trust,
) -> EvidenceStatus:
    """Derive a target's trust tier from its own provenance.

    A target is only as trustworthy as its weakest substantiated claim: a status of ``measured`` with a
    datasheet source is not a measurement, and folding both through ``min_trust`` is what says so. When a
    target declares no status at all, it is ``unverified`` — never assumed fine.

    Args:
        target: The hardware record.
        trust_fn: Fold function over several ``EvidenceStatus`` values (defaults to :func:`min_trust`).

    Returns:
        The weakest tier among the provenance the target actually carries.
    """
    declared = getattr(target, "status", None)
    statuses: list[EvidenceStatus] = []
    if isinstance(declared, EvidenceStatus):
        statuses.append(declared)
    source = str(getattr(target, "source", "") or "")
    if not source:
        # No source means nothing can be substantiated, whatever the declared tier says.
        statuses.append(EvidenceStatus.UNVERIFIED)
    if not statuses:
        return EvidenceStatus.UNVERIFIED
    return trust_fn(*statuses) if len(statuses) > 1 else statuses[0]


def list_targets(
    *,
    status: str | None = None,
    isa: str | None = None,
    targets_fn: Callable[[], Mapping[str, ISATarget]] = lambda: TARGETS,
    status_deriver: Callable[[ISATarget], EvidenceStatus] = derive_target_status,
) -> tuple[TargetRow, ...]:
    """Project the target registry into rows, optionally filtered.

    Args:
        status: Only targets whose *derived* status equals this value. The accepted values are derived from
            :class:`~paretoplanner.evidence.EvidenceStatus`, so a new tier becomes a valid filter without
            editing this command.
        isa: Only targets on this instruction set.
        targets_fn: Source of the registry (injected for tests).
        status_deriver: Derivation (injected for tests).

    Returns:
        Rows in registry order.

    Raises:
        CliError: ``unknown_status`` or ``unknown_isa`` when the *value* does not exist. An empty result for a
            valid filter is a true answer ("no target is measured yet"), not a failure, so it returns no rows
            and the command exits 0.
    """
    rows = [
        TargetRow(
            key=key,
            isa=str(target.isa.value if hasattr(target.isa, "value") else target.isa),
            status=status_deriver(target),
            source=str(getattr(target, "source", "") or ""),
            notes=str(getattr(target, "notes", "") or ""),
        )
        for key, target in targets_fn().items()
    ]
    if status is not None:
        valid = {member.value for member in EvidenceStatus}
        if status not in valid:
            raise CliError("unknown_status", f"{status!r} is not one of {sorted(valid)}")
        rows = [row for row in rows if row.status.value == status]
    if isa is not None:
        isas = {row.isa for row in rows}
        if isa not in isas:
            raise CliError("unknown_isa", f"{isa!r} matched no target; seen: {sorted(isas)}")
        rows = [row for row in rows if row.isa == isa]
    return tuple(rows)


def run_targets(
    *,
    status: str | None = None,
    isa: str | None = None,
    as_json: bool = False,
    targets_fn: Callable[[], Mapping[str, ISATarget]] = lambda: TARGETS,
    status_deriver: Callable[[ISATarget], EvidenceStatus] = derive_target_status,
    stdout: TextIO | None = None,
) -> ExitCode:
    """Print the target table and return the exit code.

    Raises:
        CliError: Propagated from :func:`list_targets`; ``main`` renders it.
    """
    stream = stdout if stdout is not None else sys.stdout
    rows = list_targets(status=status, isa=isa, targets_fn=targets_fn, status_deriver=status_deriver)
    if as_json:
        print(json.dumps([row.as_dict() for row in rows], indent=2), file=stream)
        return ExitCode.OK
    if not rows:
        return ExitCode.OK  # valid filter, nothing matched: a true answer
    width = max(len(row.key) for row in rows)
    for row in rows:
        print(f"{row.key:<{width}}  {row.isa:<7}  {row.status.value:<12}  {row.source}", file=stream)
    return ExitCode.OK


def render_targets(argv: Any) -> ExitCode:
    """argparse adapter: unpack the namespace into typed arguments (handlers never see a Namespace)."""
    return run_targets(status=argv.status, isa=argv.isa, as_json=argv.json)


__all__ = ["TargetRow", "derive_target_status", "list_targets", "render_targets", "run_targets"]
