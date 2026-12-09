"""``paretoplanner doctor`` — is this installation able to do what it claims?

Every check is a callable returning results with a **named** reason and a severity, so the report says
``dlt: not installed — pip install 'paretoplanner[data]'`` rather than a bare false. The checks are also the
only place that decides whether the *registries* are coherent: a target with no compatible backend, or an ISA
with no backend at all, is a defect in the repository, not in the user's machine, and it must surface here
rather than as a confusing empty frontier later.

Exit contract: ``0`` nothing fatal (and no warning under ``--strict``); ``5`` a fatal check failed; ``2`` usage.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, TextIO

from paretoplanner.planner.cli_support import ExitCode
from paretoplanner.targets import BACKENDS, TARGETS
from paretoplanner.targets.backends import backends_for_isa
from paretoplanner.targets.isa import ISA


class CheckSeverity(StrEnum):
    """How much a failed check matters.

    Members:
        OK: The check passed.
        WARN: The installation works without it; a live feature or a workflow guard will be unavailable.
        FATAL: Something the planner depends on is wrong — the repository's own registries or a required file.
    """

    OK = "ok"
    WARN = "warn"
    FATAL = "fatal"


@dataclass(frozen=True)
class CheckResult:
    """One check's verdict.

    Attributes:
        check: Stable identifier, e.g. ``optional:extras`` or ``registry:target_backend_coverage``.
        severity: ``ok`` / ``warn`` / ``fatal``.
        reason: Named cause — never a bare boolean.
        detail: Human-readable specifics, including the fix when there is one.
    """

    check: str
    severity: CheckSeverity
    reason: str
    detail: str = ""

    @property
    def passed(self) -> bool:
        """Whether the check is ``ok``."""
        return self.severity is CheckSeverity.OK

    def as_dict(self) -> dict[str, str]:
        """JSON form."""
        return {
            "check": self.check,
            "severity": self.severity.value,
            "reason": self.reason,
            "detail": self.detail,
        }


#: Optional distributions and the extra that provides each. A missing one is a WARN: the planner falls back.
OPTIONAL_EXTRAS: tuple[tuple[str, str], ...] = (
    ("dlt", "data"),
    ("dagster", "data"),
    ("google-cloud-bigquery", "data"),
    ("duckdb", "data"),
    ("pyarrow", "data"),
    ("qai_hub", "edge"),
    ("litert_lm", "edge"),
    ("onnx", "qnn"),
    ("modal", "modal"),
    ("qovery", "deploy"),
    ("kubernetes", "deploy"),
)

#: Tool CLIs the workflow uses. Absent ones are warnings: CI still runs, the local loop is weaker.
REQUIRED_CLIS: tuple[tuple[str, str], ...] = (
    ("git", "the pre-push guard and every provenance record"),
    ("gh", "ticket checks and the audit trail"),
)

#: Credential files that open otherwise-gated live paths. Presence only — never read, never validated.
CREDENTIAL_PATHS: tuple[tuple[str, str], ...] = (
    ("~/.config/gcloud/application_default_credentials.json", "BigQuery / GCP probes"),
    ("~/.qai_hub/client.ini", "Qualcomm AI Hub jobs"),
    ("~/.modal.toml", "Modal GPU probes"),
)


def check_python() -> CheckResult:
    """The interpreter must be one the package declares support for."""
    version = sys.version_info
    detail = f"{version.major}.{version.minor}.{version.micro}"
    if (version.major, version.minor) < (3, 11):
        return CheckResult("runtime:python", CheckSeverity.FATAL, "python_too_old", detail)
    return CheckResult("runtime:python", CheckSeverity.OK, "ok", detail)


def check_optional_extras(
    version_of: Callable[[str], str | None] | None = None,
) -> CheckResult:
    """Optional distributions: report which are present, and warn (never fail) for the absent ones."""
    lookup = version_of or _distribution_version
    missing = [f"{name} (extra [{extra}])" for name, extra in OPTIONAL_EXTRAS if lookup(name) is None]
    if missing:
        return CheckResult(
            "optional:extras",
            CheckSeverity.WARN,
            "optional_extras_missing",
            f"{len(missing)} of {len(OPTIONAL_EXTRAS)} absent: {', '.join(missing)}",
        )
    return CheckResult("optional:extras", CheckSeverity.OK, "ok", f"{len(OPTIONAL_EXTRAS)} present")


def check_clis(which: Callable[[str], str | None] | None = None) -> CheckResult:
    """The workflow relies on two CLIs; their absence degrades the local loop, not the library."""
    locate = which or shutil.which
    missing = [f"{name} ({why})" for name, why in REQUIRED_CLIS if locate(name) is None]
    if missing:
        return CheckResult(
            "workflow:clis", CheckSeverity.WARN, "cli_missing", f"not on PATH: {', '.join(missing)}"
        )
    return CheckResult("workflow:clis", CheckSeverity.OK, "ok", f"{len(REQUIRED_CLIS)} present")


def check_credentials(exists: Callable[[Path], bool] | None = None) -> CheckResult:
    """Credential *presence* only — a probe that authenticated here would be a network call in disguise."""
    probe = exists or (lambda path: path.is_file())
    absent = [
        f"{path} ({purpose})"
        for path, purpose in CREDENTIAL_PATHS
        if not probe(Path(os.path.expanduser(path)))
    ]
    if absent:
        return CheckResult(
            "credentials:files",
            CheckSeverity.WARN,
            "credentials_missing",
            f"{len(absent)} of {len(CREDENTIAL_PATHS)} absent: {', '.join(absent)}",
        )
    return CheckResult("credentials:files", CheckSeverity.OK, "ok", "all present")


def check_git_hooks(
    *,
    repo_root: Path | None = None,
    read_config: Callable[[str], str | None] | None = None,
) -> CheckResult:
    """The pre-push guard only exists if the clone points at it.

    A clone that never ran ``tools/install_git_hooks.sh`` can still push to ``main``: the repository is private
    on a plan without branch protection, so this check is the difference between the rule existing and not.
    """
    root = repo_root or Path(__file__).resolve().parents[3]
    if not (root / ".githooks" / "pre-push").is_file():
        return CheckResult(
            "workflow:git_hooks", CheckSeverity.WARN, "hook_file_absent", f"no .githooks/pre-push under {root}"
        )
    if read_config is not None:
        configured = read_config("core.hooksPath")
    else:
        configured = _git_config(root, "core.hooksPath")
    if configured != ".githooks":
        return CheckResult(
            "workflow:git_hooks",
            CheckSeverity.WARN,
            "hooks_not_installed",
            f"core.hooksPath={configured!r}; run ./tools/install_git_hooks.sh",
        )
    return CheckResult("workflow:git_hooks", CheckSeverity.OK, "ok", "core.hooksPath=.githooks")


def check_registry_coverage(
    *,
    targets: dict[str, Any] | None = None,
    backends_fn: Callable[[ISA], Sequence[Any]] | None = None,
) -> CheckResult:
    """Every ISA the registry uses must have a backend, and every target must resolve against one.

    This is the "we claim X and do not have it" check: an ISA with no backend means a target that can never
    be priced, which shows up later as an empty frontier with no explanation.
    """
    registry = targets if targets is not None else TARGETS
    lookup = backends_fn or backends_for_isa
    isas = sorted({str(getattr(target.isa, "value", target.isa)) for target in registry.values()})
    uncovered = [isa for isa in isas if not lookup(ISA(isa))]
    if uncovered:
        return CheckResult(
            "registry:target_backend_coverage",
            CheckSeverity.FATAL,
            "isa_without_backend",
            f"no backend for {uncovered}; every target on those ISAs is unpriceable",
        )
    return CheckResult(
        "registry:target_backend_coverage",
        CheckSeverity.OK,
        "ok",
        f"{len(registry)} targets across {len(isas)} ISAs, each with at least one backend "
        f"(of {len(BACKENDS)} declared)",
    )


def check_evidence(path: str | Path) -> CheckResult:
    """An evidence store must load. A corrupt store is fatal: every frontier built on it is silent nonsense."""
    from paretoplanner.evidence import EvidenceStore

    try:
        store = EvidenceStore(Path(path))
        records = store.load_all()
    except Exception as exc:  # noqa: BLE001 - reported as a named failure
        return CheckResult(
            "evidence:store", CheckSeverity.FATAL, "evidence_store_unreadable", f"{path}: {exc}"
        )
    if not records:
        return CheckResult(
            "evidence:store", CheckSeverity.WARN, "evidence_store_empty", f"{path} holds no records"
        )
    return CheckResult("evidence:store", CheckSeverity.OK, "ok", f"{len(records)} record(s) in {path}")


def default_checks(*, evidence_path: str | None = None) -> tuple[CheckResult, ...]:
    """Every check this command runs, in report order."""
    results = [
        check_python(),
        check_optional_extras(),
        check_clis(),
        check_credentials(),
        check_git_hooks(),
        check_registry_coverage(),
    ]
    if evidence_path:
        results.append(check_evidence(evidence_path))
    return tuple(results)


def worst_severity(results: Sequence[CheckResult], *, strict: bool) -> CheckSeverity:
    """Fatal if any check is fatal; with ``--strict``, a warning counts as fatal too."""
    if any(result.severity is CheckSeverity.FATAL for result in results):
        return CheckSeverity.FATAL
    if strict and any(result.severity is CheckSeverity.WARN for result in results):
        return CheckSeverity.FATAL
    return CheckSeverity.OK


def run_doctor(
    *,
    evidence_path: str | None = None,
    strict: bool = False,
    as_json: bool = False,
    checks_fn: Callable[..., Sequence[CheckResult]] = default_checks,
    stdout: TextIO | None = None,
) -> ExitCode:
    """Run every check, print the report, and return the exit code.

    Args:
        evidence_path: Optional evidence store to validate.
        strict: Treat warnings as failures.
        as_json: Emit JSON instead of a table.
        checks_fn: Check suite (injected for tests).
        stdout: Report stream (resolved at call time).

    Returns:
        ``OK`` when nothing fatal happened, ``DOCTOR_FAILED`` otherwise.
    """
    stream = stdout if stdout is not None else sys.stdout
    results = tuple(checks_fn(evidence_path=evidence_path))
    if as_json:
        print(
            json.dumps(
                {
                    "checks": [result.as_dict() for result in results],
                    "strict": strict,
                    "worst": worst_severity(results, strict=strict).value,
                },
                indent=2,
            ),
            file=stream,
        )
    else:
        width = max(len(result.check) for result in results)
        for result in results:
            line = f"{result.severity.value:<5}  {result.check:<{width}}  {result.reason}"
            if result.detail:
                line += f" — {result.detail}"
            print(line, file=stream)
        counts = {severity: sum(1 for r in results if r.severity is severity) for severity in CheckSeverity}
        print(
            f"\n{counts[CheckSeverity.OK]} ok, {counts[CheckSeverity.WARN]} warn, "
            f"{counts[CheckSeverity.FATAL]} fatal"
            + (" (strict: warnings fail)" if strict else ""),
            file=stream,
        )
    return ExitCode.OK if worst_severity(results, strict=strict) is CheckSeverity.OK else ExitCode.DOCTOR_FAILED


def render_doctor(argv: Any) -> ExitCode:
    """argparse adapter."""
    return run_doctor(evidence_path=argv.evidence, strict=argv.strict, as_json=argv.json)


def _distribution_version(distribution: str) -> str | None:
    """Installed version of ``distribution``, or ``None``."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_config(root: Path, key: str) -> str | None:
    """Read a git config value without shelling out to a ``git`` that may be absent."""
    import subprocess

    try:
        result = subprocess.run(
            ["git", "config", "--get", key], cwd=root, capture_output=True, text=True, check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


__all__ = [
    "CREDENTIAL_PATHS",
    "OPTIONAL_EXTRAS",
    "REQUIRED_CLIS",
    "CheckResult",
    "CheckSeverity",
    "check_clis",
    "check_credentials",
    "check_evidence",
    "check_git_hooks",
    "check_optional_extras",
    "check_python",
    "check_registry_coverage",
    "default_checks",
    "render_doctor",
    "run_doctor",
    "worst_severity",
]
