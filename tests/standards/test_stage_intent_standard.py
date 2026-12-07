"""Conformance tests for the published ``paretoplanner.stage-intent`` v1 standard.

These tests are the stability guarantee: they fail if a member is renamed, removed, reordered, or
silently given new semantics, and they pin the machine-readable artifact that external integrators
conform to.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from paretoplanner.standards import (
    STAGE_INTENT_SPEC,
    STAGE_INTENT_STABILITY_POLICY,
    STAGE_INTENT_STANDARD_ID,
    STAGE_INTENT_STANDARD_VERSION,
    StageBound,
    StageIntent,
    StageIntentSpec,
    VendorStageMapping,
    assert_vendor_coverage,
    missing_intents,
    register_vendor_mapping,
    stage_intent_schema,
    stage_intent_spec,
    vendor_mapping,
)
from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.contract

ROOT = REPO_ROOT
GOLDEN_ARTIFACT = ROOT / "specs" / "13-runtime-middle-layer" / "stage-intent.v1.json"

#: Pinned v1 membership, in pipeline order. Changing this tuple is a deliberate standards version
#: bump, not an incidental refactor — appending is allowed, renaming/reordering is not.
PINNED_V1_MEMBERS: tuple[str, ...] = ("prefill", "decode", "preprocess", "postprocess", "etl")


class _FakeVendor:
    """Minimal structural conformance used to prove the Protocol is satisfiable externally."""

    def __init__(
        self,
        mapping: dict[str, StageIntent],
        covered: set[StageIntent],
        *,
        vendor: str = "fake-vendor",
    ) -> None:
        self.vendor = vendor
        self._mapping = mapping
        self._covered = frozenset(covered)

    def to_stage_intent(self, vendor_symbol: str) -> StageIntent:
        return self._mapping[vendor_symbol]

    def covered_intents(self) -> frozenset[StageIntent]:
        return self._covered


def test_member_set_and_order_are_pinned_for_v1():
    assert tuple(m.value for m in StageIntent) == PINNED_V1_MEMBERS
    assert STAGE_INTENT_STANDARD_ID == "paretoplanner.stage-intent"
    assert STAGE_INTENT_STANDARD_VERSION == "1.0.0"
    assert STAGE_INTENT_STABILITY_POLICY == "additive-only"
    # Members are lowercase tokens: they are serialised keys, not display labels.
    assert all(m.value == m.value.lower() and " " not in m.value for m in StageIntent)


def test_every_member_publishes_semantics_with_the_correct_roofline_dial():
    assert set(STAGE_INTENT_SPEC) == set(StageIntent)

    # Prefill is arithmetic-bound; decode is bandwidth-bound. Swapping these silently misprices
    # every configuration, so it is asserted rather than assumed.
    assert stage_intent_spec(StageIntent.PREFILL).bound is StageBound.COMPUTE
    assert stage_intent_spec(StageIntent.PREFILL).primary_efficiency == "eff_flops"
    assert stage_intent_spec(StageIntent.DECODE).bound is StageBound.MEMORY_BANDWIDTH
    assert stage_intent_spec(StageIntent.DECODE).primary_efficiency == "eff_bw"

    for host_stage in (StageIntent.PREPROCESS, StageIntent.POSTPROCESS, StageIntent.ETL):
        spec = stage_intent_spec(host_stage)
        assert spec.bound is StageBound.HOST_THROUGHPUT
        assert spec.primary_efficiency == "eff_bw"

    # Specs are frozen: a published contract cannot be mutated at runtime.
    spec = stage_intent_spec(StageIntent.PREFILL)
    assert isinstance(spec, StageIntentSpec)
    with pytest.raises(ValidationError):
        spec.bound = StageBound.MEMORY_BANDWIDTH  # type: ignore[misc]

    # No member is deprecated inside the v1 line.
    assert not any(s.deprecated for s in STAGE_INTENT_SPEC.values())


def test_machine_readable_artifact_matches_the_checked_in_published_file():
    generated = stage_intent_schema()
    assert GOLDEN_ARTIFACT.is_file(), (
        f"published artifact missing: {GOLDEN_ARTIFACT}; regenerate it from stage_intent_schema()"
    )
    assert generated == json.loads(GOLDEN_ARTIFACT.read_text(encoding="utf-8")), (
        "specs/13-runtime-middle-layer/stage-intent.v1.json is out of date with the code; "
        "regenerate it (and bump STAGE_INTENT_STANDARD_VERSION for additive changes)"
    )


def test_schema_is_json_serialisable_and_ordered_by_pipeline_stage():
    payload = stage_intent_schema()
    assert json.loads(json.dumps(payload)) == payload
    assert [m["intent"] for m in payload["members"]] == list(PINNED_V1_MEMBERS)
    assert payload["id"] == STAGE_INTENT_STANDARD_ID
    assert payload["stability"] == "additive-only"


def test_vendor_mapping_protocol_is_structurally_satisfiable():
    mapping = _FakeVendor(
        mapping={"context": StageIntent.PREFILL, "generation": StageIntent.DECODE},
        covered=set(StageIntent),
    )
    # Structural typing: no import of a base class required.
    assert isinstance(mapping, VendorStageMapping)
    assert mapping.to_stage_intent("context") is StageIntent.PREFILL


def test_vendor_registration_rejects_duplicates_and_uncovered_stages():
    full = _FakeVendor(mapping={}, covered=set(StageIntent), vendor="full-vendor")
    register_vendor_mapping(full, replace=True)

    with pytest.raises(ValueError, match="already registered"):
        register_vendor_mapping(full)

    partial = _FakeVendor(
        mapping={"context": StageIntent.PREFILL},
        covered={StageIntent.PREFILL, StageIntent.DECODE},
        vendor="partial-vendor",
    )
    register_vendor_mapping(partial, replace=True)
    assert missing_intents(partial) == frozenset(
        {StageIntent.PREPROCESS, StageIntent.POSTPROCESS, StageIntent.ETL}
    )
    with pytest.raises(ValueError, match="does not cover stage intents"):
        assert_vendor_coverage("partial-vendor")

    assert_vendor_coverage("full-vendor")  # full coverage passes silently

    with pytest.raises(ValueError, match="unknown stage intents"):
        missing_intents(
            _FakeVendor(mapping={}, covered={"not-a-stage"}, vendor="bogus")  # type: ignore[arg-type]
        )

    with pytest.raises(KeyError, match="no stage-intent conformance registered"):
        vendor_mapping("never-registered-vendor")

    with pytest.raises(ValueError, match="non-empty string"):
        register_vendor_mapping(_FakeVendor(mapping={}, covered=set(StageIntent), vendor=""))


def test_unpublished_intent_lookup_fails_closed():
    class _Stray:
        value = "stray"

        def __hash__(self) -> int:
            return hash(self.value)

    with pytest.raises(KeyError, match="has no published specification"):
        stage_intent_spec(_Stray())  # type: ignore[arg-type]
