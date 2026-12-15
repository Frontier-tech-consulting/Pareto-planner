"""Real vendor exception classes, imported from the packages that define them.

Spec 16 / ticket #7. The pipeline IR needs to *name* the failures that the tools around it can
produce — a graph the lowering backend cannot compile, a payload type the serving engine rejects, a
kernel the compiler cannot fit. Those failures already have classes, defined by the packages that
raise them, and this module **imports those classes** rather than re-declaring their names. A
re-declared name is a stub: it drifts from the package the moment the package changes, and nothing
detects the drift.

Two rules make this honest
--------------------------
**Import, never invent.** Every entry in :data:`VENDOR_EXCEPTIONS` is a dotted path to a class that
really exists in the named package. :func:`imported` reports the ones that loaded and
:func:`unavailable` the ones that did not, so a caller can always tell "the vendor does not raise
this" from "we could not look".

**Degrade, never fail.** Importing a package that is not installed must not break the import of
this one. Every load is guarded, and a missing package simply contributes no classes — the repo's
"optional extras degrade cleanly" rule (Spec 02 §6). This is what lets the same source run on a
Linux GPU host (torch + vllm + triton) and on a laptop (torch only, or nothing).

Where the classes come from
---------------------------
* **torch** — ``torch.fx`` / ``torch.export`` are the reference graph IR, and the exception
  taxonomy around them is the most complete in the ecosystem: ``torch._dynamo.exc`` (graph breaks,
  backend failures), ``torch._inductor.exc`` (lowering, codegen), and
  ``torch.fx.experimental.symbolic_shapes`` (constraint violations).
* **vllm** — ``vllm.exceptions``: the serving layer's failure taxonomy. Small in the pinned
  release (three classes), which is itself a finding the probe reports rather than papers over.
* **triton** — ``triton.compiler.errors`` and ``triton.runtime.errors``: the kernel layer's
  compile and resource failures.

The ``owner`` of each failure is the *spec* that handles it, not this module. The pipeline IR owns
topology only; capacity, placement, lowering and runtime failures are named here so they can be
recognised and handed to their owner rather than silently absorbed.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

__all__ = [
    "VENDOR_EXCEPTIONS",
    "VendorException",
    "available_bases",
    "classify",
    "imported",
    "load",
    "unavailable",
]


@dataclass(frozen=True)
class VendorException:
    """One real exception class, its package, and the pipeline reason it maps to.

    Attributes:
        package: The distribution it comes from (``torch``, ``vllm``, ``triton``).
        dotted: Fully-qualified path of the class *as the package defines it*. This is the import
            target, and it is the string a reader can paste into a REPL to verify the class exists.
        reason: The pipeline vocabulary name for this failure. Not a vendor name — the pipeline's.
        owner: Which spec is responsible: ``topology`` (Spec 16), ``lowering``/``capacity``/
            ``placement``/``serving`` (Spec 13), or ``runtime`` (Spec 14).
        note: Why the mapping is what it is, in one line.
    """

    package: str
    dotted: str
    reason: str
    owner: str
    note: str = ""

    @property
    def short(self) -> str:
        """The class name alone, for messages and tables."""
        return self.dotted.rpartition(".")[2]


#: Every vendor failure class the pipeline knows how to name. The dotted paths are real; a test
#: asserts each one loads in an environment where its package is installed (tools/probe_ir_vendors).
VENDOR_EXCEPTIONS: tuple[VendorException, ...] = (
    # -- torch: graph IR, lowering and codegen ------------------------------------------------
    VendorException(
        "torch",
        "torch._dynamo.exc.Unsupported",
        "unsupported_construct",
        "lowering",
        "A construct the tracer cannot capture; the stage exists but is not lowerable.",
    ),
    VendorException(
        "torch",
        "torch._dynamo.exc.UserError",
        "invalid_stage_contract",
        "topology",
        "Bad input/output at a stage boundary — the nearest vendor analogue of a port mismatch.",
    ),
    VendorException(
        "torch",
        "torch._dynamo.exc.BackendCompilerFailed",
        "backend_compile_failed",
        "lowering",
        "The backend raised; carries the inner exception as `inner_exception`.",
    ),
    VendorException(
        "torch",
        "torch._inductor.exc.LoweringException",
        "lowering_failed",
        "lowering",
        "Inductor could not lower an operation for the target.",
    ),
    VendorException(
        "torch",
        "torch._inductor.exc.CppCompileError",
        "codegen_failed",
        "lowering",
        "Generated C++ failed to compile — toolchain, not topology.",
    ),
    VendorException(
        "torch",
        "torch.fx.experimental.symbolic_shapes.ConstraintViolationError",
        "port_shape_constraint",
        "topology",
        "A declared shape/dim contract was violated — the pipeline IR's port contract analogue.",
    ),
    VendorException(
        "torch",
        "torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode",
        "port_shape_constraint",
        "topology",
        "A shape depended on data, so no static contract can hold.",
    ),
    VendorException(
        "torch",
        "torch.cuda.OutOfMemoryError",
        "out_of_memory",
        "capacity",
        "Accelerator memory exhausted — Spec 13's partitioner, not the IR.",
    ),
    VendorException(
        "torch",
        "torch.distributed.DistBackendError",
        "distributed_unavailable",
        "placement",
        "Collective backend unavailable — placement, not topology.",
    ),
    # -- vllm: the serving layer --------------------------------------------------------------
    # NOTE: vLLM 0.19.1's ``vllm.exceptions`` exposes only the three classes below. The wider
    # hierarchy (``VLLMError``, ``QueueOverflowError``, ``MaxQueuedTokensError``, ``EngineDeadError``,
    # ``RetryableRequestError``) that vLLM's error-handling RFC describes is not present in that
    # release, so those paths are deliberately absent rather than listed-and-never-loaded. The probe
    # (tools/probe_ir_vendors_modal.py) is what reported the difference.
    VendorException(
        "vllm",
        "vllm.exceptions.VLLMValidationError",
        "invalid_request",
        "serving",
        "The request did not satisfy the engine's input contract.",
    ),
    VendorException(
        "vllm",
        "vllm.exceptions.VLLMNotFoundError",
        "not_found",
        "serving",
        "A referenced model or adapter does not exist.",
    ),
    VendorException(
        "vllm",
        "vllm.exceptions.LoRAAdapterNotFoundError",
        "not_found",
        "serving",
        "A referenced LoRA adapter does not exist.",
    ),
    # -- triton: the kernel layer -------------------------------------------------------------
    VendorException(
        "triton",
        "triton.compiler.errors.CompilationError",
        "kernel_compile_failed",
        "lowering",
        "A Triton kernel failed to compile for the target ISA.",
    ),
    VendorException(
        "triton",
        "triton.compiler.errors.UnsupportedLanguageConstruct",
        "unsupported_construct",
        "lowering",
        "The kernel used a language construct the compiler does not accept.",
    ),
    VendorException(
        "triton",
        "triton.runtime.errors.PTXASError",
        "kernel_compile_failed",
        "lowering",
        "ptxas rejected the generated PTX for the target.",
    ),
    VendorException(
        "triton",
        "triton.runtime.errors.OutOfResources",
        "out_of_resources",
        "capacity",
        "The kernel's resource request exceeds what the device offers.",
    ),
)


def load(dotted: str) -> type[BaseException] | None:
    """Import one class by dotted path, or return ``None`` if it is not importable.

    A missing parent package, a missing attribute, or a module that raises on import all yield
    ``None`` rather than propagating: the point is to *report* absence, not to fail because of it.

    Args:
        dotted: A fully-qualified class path, e.g. ``"triton.compiler.errors.CompilationError"``.

    Returns:
        The class if it could be imported and is a ``BaseException`` subclass, else ``None``.
    """
    module_path, _, name = dotted.rpartition(".")
    try:
        module = importlib.import_module(module_path)
    except Exception:
        return None
    candidate = getattr(module, name, None)
    if isinstance(candidate, type) and issubclass(candidate, BaseException):
        return candidate
    return None


#: Cached dotted path -> loaded class (``None`` when the package is absent).
_CACHE: dict[str, type[BaseException] | None] = {}


def _loaded_class(vendor: VendorException) -> type[BaseException] | None:
    """Load and cache one vendor class."""
    if vendor.dotted not in _CACHE:
        _CACHE[vendor.dotted] = load(vendor.dotted)
    return _CACHE[vendor.dotted]


def imported() -> tuple[VendorException, ...]:
    """The vendor exceptions whose packages are installed in this environment."""
    return tuple(v for v in VENDOR_EXCEPTIONS if _loaded_class(v) is not None)


def unavailable() -> tuple[VendorException, ...]:
    """The vendor exceptions whose packages are *not* installed here.

    Reported separately so "the vendor never raises this" is never confused with "we could not
    look" — the distinction the honesty rule turns on.
    """
    return tuple(v for v in VENDOR_EXCEPTIONS if _loaded_class(v) is None)


def _candidates() -> list[type[BaseException]]:
    """``ValueError`` plus every vendor class that loaded, deduplicated.

    ``ValueError`` is always a candidate: the pipeline IR's base has always been one, and existing
    ``except ValueError`` handlers must keep working. It is ordered rather than assumed-first
    because some vendor classes inherit it (vLLM's ``VLLMValidationError`` does), and a subclass
    must precede its superclass.
    """
    ordered: list[type[BaseException]] = [ValueError]
    for vendor in VENDOR_EXCEPTIONS:
        cls = _loaded_class(vendor)
        if cls is not None and cls not in ordered:
            ordered.append(cls)
    return ordered


def _linearize(classes: list[type[BaseException]]) -> list[type[BaseException]]:
    """Order classes so a subclass always precedes its superclass.

    This is the ordering Python's C3 linearization requires. Getting it wrong is not hypothetical:
    the first run of this code raised ``Cannot create a consistent method resolution order (MRO)
    for bases ValueError, …, VLLMValidationError`` on Linux, because ``VLLMValidationError`` is a
    ``ValueError`` and ``ValueError`` was listed first.

    Among unrelated classes the order is arbitrary; the only invariant is subclass-before-superclass.
    """
    remaining = list(classes)
    ordered: list[type[BaseException]] = []
    while remaining:
        leaf = next(
            (c for c in remaining if not any(o is not c and issubclass(o, c) for o in remaining)),
            None,
        )
        if leaf is None:  # a cycle in the subclass relation; drop the broadest to make progress
            leaf = min(remaining, key=lambda c: len(c.__mro__))
        ordered.append(leaf)
        remaining.remove(leaf)
    return ordered


def available_bases() -> tuple[type[BaseException], ...]:
    """The classes safe to splat into a class statement: ``ValueError`` plus the loaded vendors.

    The tuple is **verified**, not merely computed. Ordering is necessary but not sufficient — two
    unrelated vendor hierarchies can still have C3-incompatible linearizations — so this builds a
    throwaway class to prove the tuple works, and on failure drops vendor classes (never
    ``ValueError``) until it does.

    Returns:
        A tuple that ``class X(*available_bases())`` will accept, most-derived first. On a bare
        install this is exactly ``(ValueError,)``.
    """
    ordered = _linearize(_candidates())
    while len(ordered) > 1:
        try:
            type("_VendorBaseProbe", tuple(ordered), {})
            return tuple(ordered)
        except TypeError:
            for index in range(len(ordered) - 1, -1, -1):
                if ordered[index] is not ValueError:
                    ordered.pop(index)
                    break
            else:  # only ValueError left and still failing: nothing more to try
                break
    return (ValueError,)


def classify(exc: BaseException) -> str | None:
    """Map a real vendor exception to the pipeline reason it corresponds to.

    This is the direction that works: a real failure arrives from a real package, and the pipeline
    says which of its own reasons it is — or ``None`` when the failure is not one this pipeline
    names. It never claims the vendor error *is* a pipeline error.

    Args:
        exc: An exception raised by a vendor package.

    Returns:
        The pipeline reason string, or ``None`` if the exception is not a known vendor failure.
    """
    loaded = [(v, _loaded_class(v)) for v in VENDOR_EXCEPTIONS]
    # Most-derived first, so a specific class wins over its own base.
    loaded.sort(key=lambda pair: len(pair[1].__mro__) if pair[1] is not None else 0, reverse=True)
    for vendor, cls in loaded:
        if cls is not None and isinstance(exc, cls):
            return vendor.reason
    return None


def owner_of(reason: str) -> str | None:
    """Which spec owns a reason, so a caller can route rather than swallow it."""
    for vendor in VENDOR_EXCEPTIONS:
        if vendor.reason == reason:
            return vendor.owner
    return None
