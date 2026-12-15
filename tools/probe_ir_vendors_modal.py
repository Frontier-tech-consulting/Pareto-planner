"""Probe the pipeline IR's vendor exception library on a Linux host (Modal).

Spec 16 / ticket #7. The local machine is macOS/arm64, where `triton` has no wheels and `vllm` does
not run, so the vendor-exception registry can only ever be *partially* exercised there. This app runs
the same import path on Linux, where all three packages install, and reports what the registry found:

* which packages imported, and their versions;
* which of :data:`paretoplanner.pipeline.vendor_errors.VENDOR_EXCEPTIONS` loaded, and which did not;
* the classes :class:`~paretoplanner.pipeline.errors.PipelineIRError` actually inherited;
* whether `classify()` maps a real vendor failure to the right pipeline reason.

Usage::

    modal run tools/probe_ir_vendors_modal.py
    PARETO_MODAL_GPU=  modal run tools/probe_ir_vendors_modal.py   # CPU-only, to see vllm's behaviour
"""

from __future__ import annotations

import json
import os

import modal

GPU_SPEC = os.environ.get("PARETO_MODAL_GPU", "L4")

app = modal.App("paretoplanner-ir-vendors")

# The three packages whose exception classes the pipeline IR imports. Pinned to a floor, not a
# ceiling: the registry records dotted paths, and a version bump that moves a class should show up
# as `unavailable` rather than as a silent pass.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "pydantic>=2.9,<3",
        "pyyaml>=6,<7",
        "torch>=2.6",
        "vllm>=0.6",
        "triton>=3.0",
    )
    .add_local_python_source("paretoplanner")
)


def _instance(cls: type[BaseException]) -> BaseException:
    """Best-effort instance of a vendor exception, for `classify()`.

    Vendor constructors differ (some take a message, some take required structured arguments), so
    this tries the cheap path and falls back to ``__new__`` — the point is to exercise
    ``isinstance``, not the vendor's constructor.
    """
    try:
        return cls("probe")
    except Exception:
        return cls.__new__(cls)


@app.function(image=image, gpu=GPU_SPEC or None, timeout=1800)
def probe() -> dict:
    """Import the IR on Linux and report what the vendor registry resolved to."""
    import importlib

    from paretoplanner.pipeline import vendor_errors as ve
    from paretoplanner.pipeline.errors import (
        PipelineIRError,
        imported_vendors,
        vendor_bases,
    )

    packages: dict[str, str] = {}
    for pkg in ("torch", "vllm", "triton"):
        try:
            module = importlib.import_module(pkg)
            packages[pkg] = getattr(module, "__version__", "?")
        except Exception as exc:  # noqa: BLE001 - a failed import is the result we want to report
            packages[pkg] = f"IMPORT FAILED: {type(exc).__name__}: {exc}"

    def exception_names(module_path: str) -> list[str]:
        """Every BaseException subclass the module actually exposes — the ground truth."""
        try:
            module = importlib.import_module(module_path)
        except Exception as exc:  # noqa: BLE001
            return [f"IMPORT FAILED: {type(exc).__name__}: {exc}"]
        return sorted(
            name
            for name in dir(module)
            if isinstance(getattr(module, name), type)
            and issubclass(getattr(module, name), BaseException)
        )

    module_exceptions = {
        path: exception_names(path)
        for path in (
            "vllm.exceptions",
            "triton.compiler.errors",
            "triton.runtime.errors",
            "torch._dynamo.exc",
            "torch._inductor.exc",
        )
    }

    loaded = [
        {"package": v.package, "dotted": v.dotted, "reason": v.reason, "owner": v.owner}
        for v in ve.imported()
    ]
    missing = [v.dotted for v in ve.unavailable()]

    bases = [f"{b.__module__}.{b.__name__}" for b in vendor_bases()]

    # Is PipelineIRError genuinely a subclass of each real vendor class it claims?
    subclass: dict[str, bool | None] = {}
    for vendor in ve.VENDOR_EXCEPTIONS:
        cls = ve.load(vendor.dotted)
        subclass[vendor.dotted] = None if cls is None else issubclass(PipelineIRError, cls)

    # Does classify() map a real vendor failure to the pipeline's own reason?
    classified: dict[str, str | None] = {}
    for vendor in ve.VENDOR_EXCEPTIONS:
        cls = ve.load(vendor.dotted)
        classified[vendor.dotted] = None if cls is None else ve.classify(_instance(cls))

    # And does the IR itself import and order a chain on Linux?
    chain_ids: list[str] | str
    try:
        from paretoplanner.evidence import EvidenceStatus
        from paretoplanner.pipeline import PipelineStageIR, PortKind, topological_order
        from paretoplanner.standards import StageBound, StageIntent

        def stage(sid, ik, ok, ups=()):
            return PipelineStageIR(
                id=sid,
                intent=StageIntent.PREFILL,
                bound=StageBound.COMPUTE,
                input_kind=ik,
                output_kind=ok,
                provenance=EvidenceStatus.MODELLED,
                upstream_ids=ups,
            )

        chain = [
            stage("etl", PortKind.BYTES, PortKind.TENSOR),
            stage("preprocess", PortKind.TENSOR, PortKind.TOKEN_IDS, ("etl",)),
            stage("prefill", PortKind.TOKEN_IDS, PortKind.KV_CACHE, ("preprocess",)),
            stage("decode", PortKind.KV_CACHE, PortKind.TOKEN_IDS, ("prefill",)),
            stage("postprocess", PortKind.TOKEN_IDS, PortKind.STRUCTURED, ("decode",)),
        ]
        chain_ids = [s.id for s in topological_order(chain)]
    except Exception as exc:  # noqa: BLE001
        chain_ids = f"FAILED: {type(exc).__name__}: {exc}"

    return {
        "packages": packages,
        "module_exceptions": module_exceptions,
        "imported_vendors": list(imported_vendors()),
        "loaded": loaded,
        "unavailable": missing,
        "pipeline_ir_error_bases": bases,
        "subclass_of_real_vendor_class": subclass,
        "classify": classified,
        "chain_order": chain_ids,
    }


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(probe.remote(), indent=2))
