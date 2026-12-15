"""Pipeline topology: the typed DAG an end-to-end inference workload forms.

Implements Spec 16 (ticket #7).

* :mod:`paretoplanner.pipeline.ir` — the vocabulary: :class:`~paretoplanner.pipeline.ir.PipelineStageIR`,
  :class:`~paretoplanner.pipeline.ir.PortKind`,
  :class:`~paretoplanner.pipeline.ir.FederationSpec` and
  :func:`~paretoplanner.pipeline.ir.topological_order`.
* :mod:`paretoplanner.pipeline.errors` — the exception hierarchy, one base and a family per failure
  kind, each carrying a named ``reason``.
* :mod:`paretoplanner.pipeline.vendor_errors` — the real exception classes imported from torch, vLLM
  and Triton, and :func:`~paretoplanner.pipeline.vendor_errors.classify`, which maps a real vendor
  failure to the pipeline reason it corresponds to.

The package deliberately holds **no placement and no costing**: which device runs a node is Spec 13's
partitioner, what it costs is Spec 13's roofline, and what it measures is Spec 14's. What lives here is
the topology those three act on.
"""

from paretoplanner.pipeline.errors import (
    DialectError,
    ExportAlignmentError,
    FederationError,
    LoweringError,
    PipelineIRError,
    PortContractError,
    ProvenanceError,
    TopologyError,
    imported_vendors,
    reason_of,
    vendor_bases,
)
from paretoplanner.pipeline.ir import (
    Arbitration,
    ConversionTarget,
    FederationMember,
    FederationSpec,
    PipelineNodeMeta,
    PipelineOperand,
    PipelineStageIR,
    PipelineValueMeta,
    PortKind,
    RangeConstraint,
    topological_order,
)
from paretoplanner.pipeline.vendor_errors import (
    VENDOR_EXCEPTIONS,
    VendorException,
    classify,
    imported,
    load,
    owner_of,
    unavailable,
)

__all__ = [
    "VENDOR_EXCEPTIONS",
    "Arbitration",
    "FederationError",
    "FederationMember",
    "ConversionTarget",
    "DialectError",
    "ExportAlignmentError",
    "FederationSpec",
    "LoweringError",
    "PipelineIRError",
    "PipelineNodeMeta",
    "PipelineOperand",
    "PipelineStageIR",
    "PipelineValueMeta",
    "PortContractError",
    "PortKind",
    "ProvenanceError",
    "RangeConstraint",
    "TopologyError",
    "VendorException",
    "classify",
    "imported",
    "imported_vendors",
    "load",
    "owner_of",
    "reason_of",
    "topological_order",
    "unavailable",
    "vendor_bases",
]
