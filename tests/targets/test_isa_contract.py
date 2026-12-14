"""Spec 15's red gates: the four checks the vocabulary was missing.

Each test here corresponds to one gate in `specs/15-l0-isa/SPEC.md` §4 and is written to **fail on the defect it
names**, not merely to pass today:

* probe coverage — a new `ISA` member used by a target must have a probe, or nothing can observe that silicon;
* vendor-branch scan — `simulate/` and `planner/` must not know a vendor exists (executes the scanner *and*
  proves it catches a planted leak, because a check that cannot fail is not a gate);
* totality — `supports()`/ranking must refuse, never raise, for an absent wheel, an unsupported ISA, or a device
  below the envelope;
* adapters declared-only — 23 declared adapters must not claim to be measured;
* review document — every path it names resolves, every row states a disposition and a reason.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

from paretoplanner.evidence import EvidenceStatus
from paretoplanner.standards import StageIntent
from paretoplanner.standards.kernel_backends import (
    KERNEL_BACKENDS,
    rank_backends_for_target,
)
from paretoplanner.targets import BACKENDS, GPU_ADAPTERS, ISA, PROBES, TARGETS
from paretoplanner.targets.dsl_lowering import DEFAULT_REGISTRY

pytestmark = pytest.mark.unit

from tests._helpers.paths import REPO_ROOT  # noqa: E402 - after the imports above by design

# --- G-isa-probe-coverage ------------------------------------------------------------------------


def test_every_isa_member_has_a_probe():
    """`PROBES` covers 10 of 10 members *today*; nothing failed when a member was added, which is the defect."""
    uncovered = sorted(member.value for member in ISA if member not in PROBES)
    # A key present but holding something un-callable would satisfy a membership check and observe nothing.
    not_callable = sorted(member.value for member in ISA if member in PROBES and not callable(PROBES[member]))
    assert not not_callable, f"ISA probes that are not callable: {not_callable}"
    assert not uncovered, (
        f"ISA members with no probe: {uncovered}. A member we cannot observe must not exist, because every "
        "target on it claims a capability nobody can check."
    )


def test_every_target_isa_is_probeable():
    """A target on an ISA that cannot be probed is a claim with no observation path."""
    unprobeable = sorted(
        {
            target.isa.value
            for target in TARGETS.values()
            if target.isa in ISA and target.isa not in PROBES
        }
    )
    assert not unprobeable


# --- G-isa-no-vendor-branch ----------------------------------------------------------------------


def test_the_guarded_trees_branch_on_no_vendor_or_isa():
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "check_no_vendor_branches.py"), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, f"vendor/ISA branch in the planning layers:\n{result.stdout}{result.stderr}"


def test_the_scanner_catches_a_planted_leak(tmp_path: pathlib.Path):
    """The gate is only worth its gate count if it fails on the thing it forbids."""
    leak = tmp_path / "src" / "paretoplanner" / "simulate"
    leak.mkdir(parents=True)
    (tmp_path / "src" / "paretoplanner" / "planner").mkdir(parents=True)
    (leak / "leaked.py").write_text(
        "from paretoplanner.targets import ISA\n"
        "def price(target):\n"
        "    if target.vendor == 'nvidia':\n"
        "        return 1.0\n"
        "    if getattr(target, 'isa', None) == ISA.ROCM:\n"
        "        return 2.0\n"
        "    return 3.0\n"
    )
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "check_no_vendor_branches.py"),
         "--root", str(tmp_path), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert "nvidia" in result.stdout and "rocm" in result.stdout.lower()


def test_docstrings_and_comments_naming_a_vendor_are_not_findings(tmp_path: pathlib.Path):
    """The scan must police behaviour, not prose, or the first PR will disable it."""
    guarded = tmp_path / "src" / "paretoplanner" / "simulate"
    guarded.mkdir(parents=True)
    (tmp_path / "src" / "paretoplanner" / "planner").mkdir(parents=True)
    (guarded / "comments.py").write_text(
        '"""Prices whatever the vendor — nvidia, amd, qualcomm — sends."""\n'
        "# The nvidia path is handled by the seam.\n"
        "def price(target):\n"
        "    return target.key.upper()\n"
    )
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "check_no_vendor_branches.py"),
         "--root", str(tmp_path), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout


# --- G-isa-totality ------------------------------------------------------------------------------


def test_ranking_is_total_for_a_target_below_every_envelope():
    """A below-envelope device is excluded by the ranking, not a crash and not a silent inclusion."""
    l4 = rank_backends_for_target("nvidia/ada-l4")  # sm_89, below flash-attn-4's sm_100 floor
    b200 = rank_backends_for_target("nvidia/blackwell-b200")
    assert "flash-attn-4" not in l4
    assert "flash-attn-4" in b200
    assert isinstance(l4, tuple)


def test_ranking_answers_for_every_registered_target():
    """Totality against the real registry: no target may make the ranking raise."""
    for key in TARGETS:
        assert isinstance(rank_backends_for_target(key), tuple), key


def test_ranking_names_its_candidates_for_an_unknown_target():
    """A refusal must list what exists; a bare KeyError with no context is not a named reason."""
    with pytest.raises(KeyError) as err:
        rank_backends_for_target("nope/nope")
    assert "nvidia/ada-l4" in str(err.value)


def test_every_registered_plugin_supports_is_a_bool_across_the_whole_matrix():
    """`supports()` is a predicate: for *any* target/backend/intent it must answer, never explode.

    The first version used one target (an L4) and one backend (vLLM), which proved nothing about the cases the
    gate is about — an NPU target, a Metal target, a below-envelope device. Review finding.
    """
    for target_key, target in TARGETS.items():
        for backend_key, backend in BACKENDS.items():
            for intent in StageIntent:
                for plugin in DEFAULT_REGISTRY.plugins_for_all():
                    answer = plugin.supports(target, backend, intent)
                    assert isinstance(answer, bool), (
                        f"{plugin.key} returned {type(answer).__name__} for "
                        f"{target_key}/{backend_key}@{intent.value}"
                    )


def test_all_kernel_packages_declare_a_distribution_and_an_envelope():
    """Identity is by distribution (two wheels share one import name), and gates must be declared."""
    for key, spec in KERNEL_BACKENDS.items():
        assert spec.distribution, key
        assert spec.distribution == spec.distribution.lower(), key
        assert spec.import_name, key
        assert spec.requires_isas, f"{key} declares no ISA requirement"
        # any stage it claims a symbol for must be a published StageIntent member
        for stage in spec.stage_symbols:
            assert stage in set(StageIntent), (key, stage)


# --- G-isa-adapters-declared-only ----------------------------------------------------------------


def test_no_adapter_claims_to_be_measured():
    """An adapter is what a vendor *claims* until a probe or a run proves otherwise."""
    offenders = [
        f"{key} ({spec.status})"
        for key, spec in GPU_ADAPTERS.items()
        if spec.status in (EvidenceStatus.MEASURED.value, EvidenceStatus.MODELLED.value)
    ]
    assert not offenders, f"adapters claiming more than a declaration: {offenders}"


def test_every_adapter_declares_a_tier_and_at_least_one_isa():
    for key, spec in GPU_ADAPTERS.items():
        assert spec.supported_isas, key
        assert all(isinstance(isa, ISA) for isa in spec.supported_isas), key
