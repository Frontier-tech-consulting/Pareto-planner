"""The pipeline IR exception hierarchy — one base, a family per failure kind.

Spec 16 / ticket #7. Every failure the pipeline IR can raise has two things: a **named reason**
(a stable string a caller branches on without matching prose) and a **family** that says which
layer of the contract was broken. This mirrors the convention already used by ``EtlNotEngaged``,
``QnnAssetError`` and ``LoweringMissError`` — one vocabulary, no substring matching.

The base also inherits the real vendor exception classes
--------------------------------------------------------
:class:`PipelineIRError` inherits ``ValueError`` **and** the vendor exception classes that this
environment actually has installed, imported from the packages themselves by
:mod:`paretoplanner.pipeline.vendor_errors`. The consequence is deliberate and worth stating
plainly, because it is a trade-off rather than a free win:

* ``isinstance(pipeline_error, VLLMError)`` is ``True`` where vLLM is installed. A topology error
  therefore reads as a *vendor* error to any ``except VLLMError`` upstream. That is the cost.
* The **bases depend on the environment**: with all of torch/vllm/triton present the class has more
  bases than on a laptop with none. Tests that assert on the MRO must therefore assert against
  :func:`paretoplanner.pipeline.vendor_errors.imported`, not a hard-coded list.
* It buys a single ``except`` that spans the stack — which is what the ticket asked for.

:func:`paretoplanner.pipeline.vendor_errors.classify` is the *other* direction and is the one to
reach for when the goal is "recognise a real vendor failure and route it to its owner". Use that
when you want a vendor failure, not when you want a pipeline failure.

Import cost
-----------
Building the base imports whichever vendor packages are installed, so ``import
paretoplanner.pipeline`` loads torch/vllm/triton **when they are present**. On a bare install
(pydantic + pyyaml only) nothing extra is imported. This is the price of real imports over stubs.
"""

from __future__ import annotations

from paretoplanner.pipeline.vendor_errors import available_bases, imported

__all__ = [
    "DialectError",
    "ExportAlignmentError",
    "FederationError",
    "LoweringError",
    "PipelineIRError",
    "PortContractError",
    "ProvenanceError",
    "TopologyError",
    "reason_of",
]

#: Every reason the pipeline IR raises. Kept in one place so a gate can assert the vocabulary has
#: not silently grown, and so a caller can validate a reason before building a message.
REASONS: frozenset[str] = frozenset(
    {
        # graph shape (Spec 16)
        "duplicate_stage_id",
        "dangling_edge",
        "cycle_detected",
        "port_kind_mismatch",
        "operand_mismatch",
        # provenance (Spec 16, over the Spec 15 vocabulary)
        "unlabelled_latency",
        "unlabelled_number",
        "missing_provenance",
        "unverified_range_constraint",
        "invalid_range_constraint",
        # torch.export alignment (Spec 16)
        "missing_meta_field",
        "meta_attribute_mismatch",
        "unknown_symint",
        # federation (Spec 16)
        "federation_needs_members",
        "federation_share_total",
        "unknown_federation_target",
        "federation_aggregation_mismatch",
        "federation_derived_mismatch",
        "federation_provenance_mismatch",
        "federation_intent_not_infer",
        "illegal_federation_region",
        "duplicate_domain_id",
        # dialect + lowering (Spec 16)
        "unlabelled_target",
        "illegal_operation",
        "operation_has_regions",
        "unlegalizable_operation",
        "illegal_stage_for_target",
        "unsupported_port_kind",
        "missing_source_graph",
    }
)


class PipelineIRError(*available_bases()):
    """Base class for every pipeline IR failure, carrying a named ``reason``.

    The bases are ``ValueError`` plus the vendor exception classes this environment actually has
    installed, imported from their own packages and ordered most-derived first (see the module
    docstring). ``PipelineIRError.__mro__`` therefore reflects what is installed here — use
    :meth:`vendor_bases` to see the vendor contribution rather than reading the MRO by eye.

    Args:
        reason: One of :data:`REASONS`. A stable string, not a sentence.
        detail: Human-readable specifics — the colliding id, both ends of a dangling edge, the
            cycle path. Kept separate from ``reason`` so the reason stays machine-readable.

    Attributes:
        reason: The named reason.
        detail: The specifics.
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        """Initialize a pipeline IR error with a validated reason code.

        Args:
            reason (str): Named failure code; must belong to :data:`REASONS`.
            detail (str): Human-readable context (stage IDs, edge endpoints, or cycle path).

        Raises:
            ValueError: If ``reason`` is not in :data:`REASONS`.
        """
        if reason not in REASONS:
            raise ValueError(
                f"unknown pipeline reason {reason!r}; add it to REASONS deliberately "
                f"(known: {', '.join(sorted(REASONS))})"
            )
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else reason)

    @staticmethod
    def vendor_bases() -> tuple[type[BaseException], ...]:
        """Return the installed vendor exception classes inherited by :class:`PipelineIRError`.

        Returns:
            tuple[type[BaseException], ...]: Imported classes from ``torch``, ``vllm``, or
            ``triton`` in MRO order (excluding ``ValueError``). Empty on a bare install.
        """
        return tuple(base for base in available_bases() if base is not ValueError)


class TopologyError(PipelineIRError):
    """The graph's shape is wrong: a duplicate id, a dangling edge, or a cycle.

    Raised by :func:`paretoplanner.pipeline.ir.topological_order`. The graph cannot be ordered, so
    no downstream stage can be trusted to be looking at the pipeline the file describes.
    """


class PortContractError(PipelineIRError):
    """Two adjacent stages disagree about the payload crossing the edge between them.
    TODO: can you implement this with the interfaces of each GPU configuration that might not be connected
    with the hosting of the given error.
    Raised when a stage's ``output_kind`` is not accepted by the downstream stage's ``input_kind``
    — the pipeline-IR analogue of the ``InvalidArgument`` that vLLM and ONNX Runtime raise when a
    tensor's type does not match what the consumer expects.
    """


class ProvenanceError(PipelineIRError):
    """A declared number is not labelled strongly enough to be believed.

    Raised when ``expected_ms`` carries ``provenance='unverified'``: a guess travelling with a
    number is exactly the failure the honesty rule exists to stop.
    """


class FederationError(PipelineIRError):
    """A federated stage is malformed: too few members, shares that do not total 100, an unknown
    target, or an aggregation that does not follow from the arbitration policy."""


class DialectError(PipelineIRError):
    """The ``pipeline`` dialect contract was broken: an operation outside the namespace, an
    operation carrying regions where the dialect allows none, or a type/attribute mismatch."""


class ExportAlignmentError(PipelineIRError):
    """The torch.export alignment was broken: a guaranteed ``meta`` field is missing, ``meta``
    diverges from the operation's attributes, or a symbolic dimension has no range constraint."""


class LoweringError(PipelineIRError):
    """Progressive lowering failed: an operation cannot be legalized for the declared conversion
    target and was refused rather than silently dropped."""


def reason_of(exc: BaseException) -> str | None:
    """Extract the named failure reason from a :class:`PipelineIRError` or ``ValidationError``.

    Args:
        exc (BaseException): Exception raised by :func:`paretoplanner.pipeline.ir.topological_order`
            or a :class:`pydantic.BaseModel` validator (:class:`pydantic.ValidationError`).

    Returns:
        str | None: The named reason string, or ``None`` if ``exc`` is not a pipeline failure.
    """
    if isinstance(exc, PipelineIRError):
        return exc.reason
    errors = getattr(exc, "errors", None)  # pydantic ValidationError exposes .errors()
    if callable(errors):
        located = errors()
        if located and isinstance(located, list):
            return str(located[0].get("type"))
    return None


def vendor_bases() -> tuple[type[BaseException], ...]:
    """Return the vendor exception classes attached to :class:`PipelineIRError`.

    Returns:
        tuple[type[BaseException], ...]: Imported vendor exception classes in MRO order,
        excluding ``ValueError``. Empty when no vendor packages are installed.
    """
    return tuple(base for base in available_bases() if base is not ValueError)


def imported_vendors() -> tuple[str, ...]:
    """Return the sorted names of vendor packages contributing base classes.

    Returns:
        tuple[str, ...]: Package names (e.g., ``"torch"``, ``"vllm"``, ``"triton"``) loaded in
        this environment.
    """
    return tuple(sorted({v.package for v in imported()}))
