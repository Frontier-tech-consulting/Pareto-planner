"""Pipeline topology: the typed DAG an end-to-end inference workload forms.

Implements Spec 16 (ticket #7).

* :mod:`paretoplanner.pipeline.ir` — the vocabulary: :class:`~paretoplanner.pipeline.ir.PipelineStageIR`,
  :class:`~paretoplanner.pipeline.ir.PortKind`,
  :class:`~paretoplanner.pipeline.ir.FederationSpec` and
  :func:`~paretoplanner.pipeline.ir.topological_order`.
* :mod:`paretoplanner.pipeline.dialect` — the ``pipeline`` MLIR dialect registry
  (:data:`~paretoplanner.pipeline.dialect.PIPELINE_DIALECT`, ops, ``!pipeline.*`` types, attributes).
* :mod:`paretoplanner.pipeline.errors` — the exception hierarchy, one base and a family per failure
  kind, each carrying a named ``reason``.
* :mod:`paretoplanner.pipeline.vendor_errors` — the real exception classes imported from torch, vLLM
  and Triton, and :func:`~paretoplanner.pipeline.vendor_errors.classify`, which maps a real vendor
  failure to the pipeline reason it corresponds to.

The package deliberately holds **no placement and no costing**: which device runs a node is Spec 13's
partitioner, what it costs is Spec 13's roofline, and what it measures is Spec 14's. What lives here is
the topology those three act on.
"""

import importlib
from typing import Any

from paretoplanner.pipeline.builder import (
    MAX_GRAPH_AVAILABLE,
    TORCH_FX_AVAILABLE,
    PipelineBuilder,
    PipelineFxGraph,
)
from paretoplanner.pipeline.compile import compile_workload
from paretoplanner.pipeline.data_adapters import (
    DLT_AVAILABLE,
    DataPipelineContext,
    DataPipelineExtraError,
    DataPipelineNotEngagedError,
    DataPipelinePort,
    DataPipelineRunResult,
    DataStageTimings,
    DltPipelineAdapter,
    ExtractedBatch,
    LoadedDataset,
    MockDataAdapter,
    NormalizedPackage,
    data_result_to_evidence_record,
    run_data_pipeline,
)
from paretoplanner.pipeline.dialect import (
    DIALECT_NAMESPACE,
    MLIR_SDK_AVAILABLE,
    PIPELINE_DIALECT,
    AttrSpec,
    OpSpec,
    PipelineDialect,
    TypeSpec,
    format_mlir_op,
    mlir_type,
    port_kind_for,
    print_mlir_module,
    to_mlir_module,
    verify_operation,
)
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
    PYTREE_PORT_TABLE,
    Arbitration,
    ConversionTarget,
    FederationMember,
    FederationSpec,
    PipelineNodeMeta,
    PipelineOperand,
    PipelineStageIR,
    PipelineValueMeta,
    PortArity,
    PortConstraint,
    PortKind,
    PytreeCategory,
    PytreePortRule,
    RangeConstraint,
    port_kind_for_pytree,
    topological_order,
)
from paretoplanner.pipeline.lowering import (
    ConversionRegistry,
    DefaultConversionLegalizer,
    LoweredPipeline,
    LoweredStage,
    PipelineLoweringPass,
    StageLegalizer,
    legalize_stage,
    lower_pipeline,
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
    "DIALECT_NAMESPACE",
    "MAX_GRAPH_AVAILABLE",
    "MLIR_SDK_AVAILABLE",
    "PIPELINE_DIALECT",
    "PYTREE_PORT_TABLE",
    "TORCH_FX_AVAILABLE",
    "VENDOR_EXCEPTIONS",
    "Arbitration",
    "AttrSpec",
    "ConversionRegistry",
    "ConversionTarget",
    "DLT_AVAILABLE",
    "DataPipelineContext",
    "DataPipelineExtraError",
    "DataPipelineNotEngagedError",
    "DataPipelinePort",
    "DataPipelineRunResult",
    "DataStageTimings",
    "DefaultConversionLegalizer",
    "DialectError",
    "DltPipelineAdapter",
    "ExportAlignmentError",
    "ExtractedBatch",
    "FederationError",
    "FederationMember",
    "FederationSpec",
    "FrontierPointSummary",
    "LoadedDataset",
    "LoweredPipeline",
    "LoweredStage",
    "LoweringError",
    "MockDataAdapter",
    "NormalizedPackage",
    "OpSpec",
    "PipelineBuilder",
    "PipelineDialect",
    "PipelineFxGraph",
    "PipelineIRError",
    "PipelineLoweringPass",
    "PipelineNodeMeta",
    "PipelineOperand",
    "PipelineRequest",
    "PipelineResult",
    "PipelineStageIR",
    "PipelineValueMeta",
    "PortArity",
    "PortConstraint",
    "PortContractError",
    "PortKind",
    "ProvenanceError",
    "PytreeCategory",
    "PytreePortRule",
    "RangeConstraint",
    "StageLegalizer",
    "TopologyError",
    "TypeSpec",
    "VendorException",
    "classify",
    "compile_workload",
    "data_result_to_evidence_record",
    "evaluate_pipeline",
    "format_mlir_op",
    "imported",
    "imported_vendors",
    "legalize_stage",
    "load",
    "lower_pipeline",
    "mlir_type",
    "owner_of",
    "port_kind_for",
    "port_kind_for_pytree",
    "print_mlir_module",
    "reason_of",
    "run_data_pipeline",
    "to_mlir_module",
    "topological_order",
    "unavailable",
    "vendor_bases",
    "verify_operation",
]

_FACADE_EXPORTS = frozenset(
    {"FrontierPointSummary", "PipelineRequest", "PipelineResult", "evaluate_pipeline"}
)


def __getattr__(name: str) -> Any:
    """Lazily expose L2 facade symbols without coupling pipeline IR to planner/simulate."""
    if name in _FACADE_EXPORTS:
        mod = importlib.import_module("paretoplanner.planner.facade")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
