"""Shared CLI vocabulary: exit codes and the one exception every subcommand raises.

Why a module of its own: the *taxonomy* of "how this command failed" changes far more rarely than the
commands do. Keeping it here means a new subcommand adds no branch to any existing one, and a caller (a test,
a script, CI) has one stable contract to assert on — an integer exit code and a named reason.

Exit codes are deliberately few. ``2`` is the conventional argparse/usage failure, so a bad flag and a bad
identifier feel the same to a shell; ``4`` means the request was well-formed but the hardware says no, which is
a different thing to script against.
"""

from __future__ import annotations

from enum import IntEnum


class ExitCode(IntEnum):
    """What a subcommand returns to the shell.

    Members:
        OK: The command did what was asked.
        USAGE: Unknown flag, unknown identifier, unreadable file — the caller asked for something that does
            not exist.
        INFEASIBLE: The request was well-formed and the answer is "not on this hardware" (a rejected triple,
            an infeasible partition, or a filter that matches nothing).
        GATE: The answer exists but may not be emitted without an explicit opt-in (a recommendation built on
            modelled points without ``--allow-modelled``).
        DOCTOR_FAILED: A fatal environment or registry check failed.
    """

    OK = 0
    USAGE = 2
    INFEASIBLE = 4
    GATE = 3
    DOCTOR_FAILED = 5


class CliError(Exception):
    """A command failed for a named reason, with the exit code that reason implies.

    Attributes:
        reason: Machine-readable cause, e.g. ``unknown_target`` or ``no_matching_targets``.
        detail: Human-readable specifics, including the candidates when there are any.
        exit_code: What the process should exit with.
    """

    def __init__(self, reason: str, detail: str, *, exit_code: ExitCode = ExitCode.USAGE) -> None:
        self.reason = reason
        self.detail = detail
        self.exit_code = exit_code
        super().__init__(f"{reason}: {detail}")


__all__ = ["CliError", "ExitCode"]
