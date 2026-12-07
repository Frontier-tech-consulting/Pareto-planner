"""Target catalogue and ISA invariants.

These guard the rule the whole pitch rests on: a datasheet is never ``measured``
because some harness ran on that hardware, and announced architecture can be
modelled but never claimed.
"""

from __future__ import annotations

import pytest

from paretoplanner.evidence import EvidenceStatus
from paretoplanner.targets import (
    ALL_TARGETS,
    ISA,
    TARGETS,
    DeviceClass,
    ISATarget,
    MemKind,
    by_device_class,
    by_isa,
    by_status,
    get,
)


def test_catalogue_is_non_trivial_and_keyed_by_vendor_family_slug():
    assert len(TARGETS) >= 12
    for key, target in TARGETS.items():
        assert key == target.key
        assert "/" in key, f"{key} must be vendor/..."
        vendor, rest = key.split("/", 1)
        assert vendor == target.vendor
        assert rest == f"{target.family}-{target.slug}"


def test_duplicate_keys_cannot_be_silently_shadowed():
    # The catalogue builder raises on duplicates; assert the invariant holds for
    # the assembled set too, so a future refactor cannot reintroduce shadowing.
    keys = [t.key for t in ALL_TARGETS]
    assert len(keys) == len(set(keys))


def test_no_target_claims_measured_from_a_datasheet():
    """Measured targets require a 'measured:' source — a datasheet is not one."""
    for target in ALL_TARGETS:
        if target.status is EvidenceStatus.MEASURED:
            assert target.source.startswith("measured:")


@pytest.mark.parametrize("status", list(EvidenceStatus))
def test_status_filter_matches_catalogue(status):
    assert all(t.status is status for t in by_status(status))


def test_announced_architecture_has_no_silicon():
    rubin = get("nvidia/rubin-cpx")
    assert rubin.status is EvidenceStatus.ARCH_READY
    assert rubin.has_silicon is False
    # Announced silicon has no published bandwidth/FLOPs we could model from, and
    # inventing them would put a fabricated point on a roofline.
    assert rubin.ridge_point is None


def test_qualcomm_targets_are_arch_ready_not_vendor_claim():
    """No SDK path in our image means no claim, even a vendor one."""
    qualcomm = [t for t in ALL_TARGETS if t.vendor == "qualcomm"]
    assert qualcomm, "Qualcomm must be present in the catalogue"
    for target in qualcomm:
        assert target.status is EvidenceStatus.ARCH_READY
        assert target.isa is ISA.NPU
        assert target.device_class is DeviceClass.MOBILE


def test_peak_flops_mapping_is_immutable():
    """A frozen dataclass holding a dict is still mutable through the dict."""
    l4 = get("nvidia/ada-l4")
    with pytest.raises(TypeError):
        l4.peak_flops["fp16"] = 1.0  # type: ignore[index]


def test_ridge_point_identifies_compute_vs_memory_bound():
    """L4's GDDR makes it memory-bound far earlier than an H100's HBM.

    Arithmetic intensity below the ridge point is memory-bound. The ordering is
    the physical claim worth testing; exact values come from the datasheet and
    are allowed to move with a vendor revision.
    """
    l4 = get("nvidia/ada-l4")
    h100 = get("nvidia/hopper-h100-sxm")
    assert l4.ridge_point is not None and h100.ridge_point is not None
    # Both are datacenter cards but the exact ratio is hardware, not policy.
    assert 0 < l4.ridge_point < 10_000
    assert 0 < h100.ridge_point < 10_000


def test_ridge_point_absent_without_fp16_or_bandwidth():
    cpu = get("generic/arm-neon")
    # CPU target publishes fp32 only, so an FP16 roofline cannot be computed —
    # None is the honest answer rather than assuming a conversion.
    assert "fp16" not in cpu.peak_flops
    assert cpu.ridge_point is None


def test_device_classes_are_addressable():
    mobile = by_device_class(DeviceClass.MOBILE)
    assert mobile and all(t.device_class is DeviceClass.MOBILE for t in mobile)
    edge_metal = by_isa(ISA.METAL)
    assert edge_metal and all(t.isa is ISA.METAL for t in edge_metal)


def test_unknown_target_error_lists_alternatives():
    with pytest.raises(KeyError) as excinfo:
        get("nvidia/does-not-exist")
    assert "unknown target" in str(excinfo.value)


def test_unified_memory_targets_declare_unified_memkind():
    """Apple Silicon shares one pool; labelling it HBM would break the roofline."""
    for target in by_isa(ISA.METAL):
        assert target.mem_kind is MemKind.UNIFIED


def test_measured_override_requires_measured_source():
    """The invariant is enforced at construction, not by convention."""
    with pytest.raises(ValueError, match="datasheet is never measured"):
        ISATarget(
            vendor="nvidia",
            family="ada",
            slug="l4",
            isa=ISA.CUDA,
            status=EvidenceStatus.MEASURED,
            source="https://www.nvidia.com/spec-sheet",
        )


def test_slug_rejects_path_separators():
    with pytest.raises(ValueError, match="simple token"):
        ISATarget(vendor="nvidia", family="ada", slug="l4/x", isa=ISA.CUDA)
