"""G-ir-vendor-errors: the registry imports real classes and the base tuple stays C3-consistent.

These tests must pass on a laptop (torch only, or nothing) *and* on a Linux host (torch + vLLM +
triton), so they never assert which vendors are present — they assert against
``vendor_errors.imported()``, which is the environment's own answer.
"""

from __future__ import annotations

import pytest

from paretoplanner.pipeline import vendor_errors
from paretoplanner.pipeline.errors import (
    FederationError,
    PipelineIRError,
    PortContractError,
    ProvenanceError,
    TopologyError,
    reason_of,
    vendor_bases,
)


def test_available_bases_are_c3_consistent():
    """The base tuple must be usable, not merely computed.

    Regression: ``class PipelineIRError(ValueError, *bases)`` raised *Cannot create a consistent
    method resolution order* on Linux, because vLLM's ``VLLMValidationError`` is itself a
    ``ValueError`` and ``ValueError`` was listed first.
    """
    bases = vendor_errors.available_bases()
    assert ValueError in bases
    probe = type("_Probe", bases, {})
    assert issubclass(probe, ValueError)


def test_the_base_and_every_family_are_value_errors():
    for cls in (
        PipelineIRError,
        TopologyError,
        PortContractError,
        ProvenanceError,
        FederationError,
    ):
        assert issubclass(cls, ValueError), cls
        assert issubclass(cls, PipelineIRError), cls


def test_vendor_bases_excludes_value_error():
    assert ValueError not in vendor_bases()
    for base in vendor_bases():
        assert base is not ValueError


def test_every_loaded_vendor_class_is_a_base_exception_and_a_superclass():
    """Each dotted path that loads must be a real exception, and the base must inherit it."""
    for vendor in vendor_errors.imported():
        cls = vendor_errors.load(vendor.dotted)
        assert cls is not None, vendor.dotted
        assert issubclass(cls, BaseException), vendor.dotted
        assert issubclass(PipelineIRError, cls), vendor.dotted


def test_unavailable_vendor_classes_are_reported_not_hidden():
    """Absence is a reported state: imported() and unavailable() partition the registry exactly."""
    assert set(vendor_errors.imported()) | set(vendor_errors.unavailable()) == set(
        vendor_errors.VENDOR_EXCEPTIONS
    )
    assert set(vendor_errors.imported()) & set(vendor_errors.unavailable()) == set()


def test_an_unknown_reason_is_refused():
    with pytest.raises(ValueError):
        PipelineIRError("not_a_reason")


def test_reason_of_reads_both_channels():
    assert reason_of(TopologyError("cycle_detected", "a -> b -> a")) == "cycle_detected"
    assert reason_of(ValueError("not a pipeline error")) is None


def test_owner_of_names_the_responsible_spec():
    assert vendor_errors.owner_of("out_of_memory") == "capacity"
    assert vendor_errors.owner_of("port_shape_constraint") == "topology"
    assert vendor_errors.owner_of("no_such_reason") is None


def test_classify_maps_a_real_vendor_error_and_nothing_else():
    """The direction that works: a real vendor failure in, a pipeline reason out."""
    pytest.importorskip("torch")
    import torch._dynamo.exc as dynamo

    assert vendor_errors.classify(dynamo.UserError(dynamo.UserErrorType.INVALID_INPUT, "x")) == (
        "invalid_stage_contract"
    )
    assert vendor_errors.classify(ValueError("not a vendor error")) is None
