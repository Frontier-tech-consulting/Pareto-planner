"""Data-plane (``StageIntent.ETL``) seam: declared pipeline specs, real framework adapters, lowering.

The ``DataNode`` in :mod:`paretoplanner.environments.hybrid` declares the *capacity* of the ETL tier
(vCPUs, RAM, NVMe, sustained rows/s and MB/s). This package answers the two questions that capacity
cannot answer on its own:

1. **How is the corpus actually moved?** A :class:`~paretoplanner.dataplane.spec.PipelineSpec`
   declares source, sink, format and transform once, and an adapter from
   :mod:`paretoplanner.dataplane.adapters` executes it with a real, installed framework — ``dlt``
   (extract/load), Dagster (the DAG/asset graph), ``google-cloud-bigquery`` (warehouse) or ``duckdb``
   (the no-framework baseline). No adapter is a stub: each one imports its distribution, or it reports
   ``available() == False`` and a named reason.
2. **Does the pipeline keep the accelerator fed?** A measured
   :class:`~paretoplanner.dataplane.run.EtlRun` carries rows, bytes, wall time and CPU time, which
   :func:`paretoplanner.dataplane.lowering.etl_feeds_the_accelerator` compares against the model's
   token consumption rate.

Everything is optional and import-time cheap: the package imports with no framework installed, and
accessors report absence instead of raising at import.
"""

from __future__ import annotations

from paretoplanner.dataplane.adapters import (
    ADAPTERS,
    AdapterOutcome,
    AdapterProbe,
    BigQueryAdapter,
    DagsterAdapter,
    DataPlaneAdapter,
    DataPlaneAdapterUnavailable,
    DltAdapter,
    DuckDbAdapter,
    adapter_availability,
    available_adapters,
    describe_adapters,
    resolve_adapter,
)
from paretoplanner.dataplane.lowering import (
    DATA_PLANE_REGISTRY,
    EtlLoweringPlugin,
    FeedingVerdict,
    etl_feeds_the_accelerator,
    etl_lowered_plan,
)
from paretoplanner.dataplane.run import EtlNotEngaged, EtlRun, run_etl
from paretoplanner.dataplane.spec import CorpusSpec, FileFormat, PipelineSpec, SinkKind, SourceKind

__all__ = [
    "ADAPTERS",
    "DATA_PLANE_REGISTRY",
    "AdapterOutcome",
    "AdapterProbe",
    "BigQueryAdapter",
    "CorpusSpec",
    "DagsterAdapter",
    "DataPlaneAdapter",
    "DataPlaneAdapterUnavailable",
    "DltAdapter",
    "DuckDbAdapter",
    "EtlLoweringPlugin",
    "EtlNotEngaged",
    "EtlRun",
    "FeedingVerdict",
    "FileFormat",
    "PipelineSpec",
    "SinkKind",
    "SourceKind",
    "adapter_availability",
    "available_adapters",
    "describe_adapters",
    "etl_feeds_the_accelerator",
    "etl_lowered_plan",
    "resolve_adapter",
    "run_etl",
]
