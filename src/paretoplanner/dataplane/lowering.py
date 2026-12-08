"""``StageIntent.ETL`` lowering: price the data plane, and answer whether it feeds the accelerator.

Why ETL is not lowered through the ISA registry
-----------------------------------------------
`targets/dsl_lowering.LoweringRegistry` keys plugins by ``(ISATarget, RuntimeBackend)`` and validates the
pair with ``targets/backends.resolve``. That is the right question for a *kernel* ("can this stage run on
this silicon?"), and the wrong question for ETL: no GPU ISA answers "how fast can this host ingest a
corpus". The capacity lives on the :class:`~paretoplanner.environments.hybrid.DataNode` (vCPUs, RAM,
NVMe, sustained rows/s and MB/s), so the ETL plugin is registered in its own
:data:`DATA_PLANE_REGISTRY` and produces the same :class:`~paretoplanner.targets.dsl_lowering.LoweredPlan`
type. Downstream code therefore consumes one plan type, and ``simulate/`` still contains no vendor branch.

Which dial an ETL plan fills
----------------------------
The published standard
(:data:`paretoplanner.standards.stage_intent.STAGE_INTENT_SPEC`) says ETL is ``HOST_THROUGHPUT``-bound
with ``eff_bw`` primary and ``eff_flops`` secondary. This module fills them with quantities it can
actually observe:

* ``eff_bw`` — achieved **row rate** divided by the node's declared ``throughput_rows_s``, clamped to
  ``1.0``. Rows are compared against rows deliberately: the framework's ``file_size`` is a compressed
  loader artefact, so comparing it against a declared raw MB/s would understate every run. ``1.0`` means
  the declaration was met or beaten, and the note carries the unclamped ratio so a surplus stays visible.
* ``eff_flops`` — the measured host CPU busy fraction of the run (``cpu_s / (wall_s * vcpus)``). For a
  host-throughput stage this is the honest analogue of "fraction of peak compute used": it separates an
  ETL step that is CPU-bound from one idling on network or disk.

With no measured run the plan is ``modelled`` and reports ``1.0``/``1.0`` — the declaration assumed
achieved — with ``technique_verified=False`` and a note saying exactly that. It never invents a number in
between, because a fabricated 0.8 would be indistinguishable from a measurement afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from paretoplanner.dataplane.run import EtlRun
from paretoplanner.dataplane.spec import CorpusSpec
from paretoplanner.runtime.kv_cache import Provenance
from paretoplanner.standards import StageIntent
from paretoplanner.targets.dsl_lowering import LoweredPlan, LoweringMissError, LoweringRegistry

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps environments <-> dataplane acyclic
    from paretoplanner.environments.hybrid import DataNode

#: Plugin key recorded on every ETL plan.
ETL_PLUGIN_KEY = "dataplane-etl"

#: Stage this plugin serves. Declared as a tuple so ``LoweringRegistry.candidates_for`` sees it.
ETL_SUPPORTED_INTENTS: tuple[StageIntent, ...] = (StageIntent.ETL,)


@dataclass(frozen=True)
class FeedingVerdict:
    """Whether the data plane can keep the accelerator busy.

    Attributes:
        verdict: ``etl_bound`` when the pipeline cannot supply tokens fast enough, ``accelerator_bound``
            when it comfortably can, ``balanced`` within a 10 % margin.
        rows_per_s_required: Rows/s the accelerator's token rate demands.
        rows_per_s_available: Rows/s the data plane delivers (measured when a run is supplied,
            declared otherwise).
        tokens_per_s_available: Rows/s converted into model tokens/s.
        headroom_fraction: ``available / required - 1``; negative means starvation.
        provenance: Trust tier of the throughput used (``measured`` or the node's own tier).
        notes: One-line rationale for the dossier.
    """

    verdict: Literal["etl_bound", "balanced", "accelerator_bound"]
    rows_per_s_required: float
    rows_per_s_available: float
    tokens_per_s_available: float
    headroom_fraction: float
    provenance: Provenance
    notes: str = ""


class EtlLoweringPlugin:
    """Prices ``StageIntent.ETL`` on a :class:`DataNode` — the data-plane counterpart of a kernel plugin.

    Registers into :data:`DATA_PLANE_REGISTRY`, not the ISA registry (see the module docstring). It never
    claims a stage it cannot price: ``supports()`` is ``True`` only for ``StageIntent.ETL`` and only when
    the node declares both throughputs.
    """

    key = ETL_PLUGIN_KEY
    priority = 10
    supported_intents: tuple[StageIntent, ...] = ETL_SUPPORTED_INTENTS

    def supports(
        self,
        target: Any,
        backend: Any,
        intent: StageIntent,
        *,
        quant: Any | None = None,
    ) -> bool:
        """ETL only, and only for a node-shaped ``target`` that declares sustained throughput."""
        if getattr(intent, "value", intent) != "etl":
            return False
        if quant is not None and not isinstance(quant, EtlRun):
            # A mis-typed payload must not reach ``lower`` and be silently dropped there.
            return False
        if quant is not None and not (quant.cpu_busy_fraction and quant.cpu_busy_fraction > 0.0):
            return False
        # ``supports`` is a predicate, so it must be total: a non-numeric or missing attribute is a
        # refusal, not a TypeError halfway through resolution.
        try:
            rows = float(getattr(target, "throughput_rows_s", 0.0) or 0.0)
            mb = float(getattr(target, "throughput_mb_s", 0.0) or 0.0)
            vcpus = float(getattr(target, "vcpu_count", 0) or 0)
        except (TypeError, ValueError):
            return False
        return rows > 0.0 and mb > 0.0 and vcpus > 0.0

    def lower(
        self,
        target: Any,
        backend: Any,
        intent: StageIntent,
        *,
        quant: Any | None = None,
    ) -> LoweredPlan:
        """Price the ETL stage for ``target`` (a ``DataNode``).

        Args:
            target: The :class:`~paretoplanner.environments.hybrid.DataNode` whose throughput is priced.
            backend: Ignored — ETL has no runtime backend; kept for protocol compatibility.
            intent: Must be ``StageIntent.ETL``.
            quant: Optionally an :class:`EtlRun` to price from instead of the declaration.

        Returns:
            A :class:`LoweredPlan` for the ETL stage.

        Raises:
            ValueError: When ``intent`` is not ETL or the node declares no throughput.
        """
        if intent is not StageIntent.ETL:
            raise ValueError(f"unsupported_intent: {self.key!r} only prices StageIntent.ETL")
        if not self.supports(target, backend, intent):
            raise ValueError(
                "incomplete_data_node: throughput_rows_s and throughput_mb_s must both be > 0"
            )
        if quant is not None and not isinstance(quant, EtlRun):
            raise ValueError(
                "invalid_run: quant must be an EtlRun or None, got "
                f"{type(quant).__name__} (a dropped argument would be priced as unmeasured)"
            )
        run: EtlRun | None = quant
        return build_plan(target, run=run)


def build_plan(node: DataNode, *, run: EtlRun | None = None) -> LoweredPlan:
    """Build the ETL :class:`LoweredPlan` from a node declaration and an optional measured run.

    Args:
        node: The data-plane node.
        run: A measured run to price from. When ``None`` the declaration is assumed achieved and the
            plan is labelled ``modelled``.

    Returns:
        A frozen plan with ``intent=StageIntent.ETL``.
    """
    engine = run.engine if run is not None else getattr(node, "engine", "declared")
    if run is None:
        return LoweredPlan(
            intent=StageIntent.ETL,
            target_key=f"cpu:{node.vcpu_count}vcpu",
            backend_key=f"dataplane:{engine}",
            lowerer_key=ETL_PLUGIN_KEY,
            technique=f"dataplane:{engine}",
            eff_flops=1.0,
            eff_bw=1.0,
            technique_verified=False,
            provenance=getattr(node, "provenance", "modelled"),
            notes=(
                "declared throughput assumed achieved (no measured run supplied); "
                f"{node.throughput_rows_s:.1f} rows/s, {node.throughput_mb_s:.3f} MB/s declared"
            ),
        )

    if run.rows_loaded <= 0 or run.bytes_loaded <= 0:
        # ``build_plan`` is public; a caller can hand it an empty EtlRun that never went through ``run_etl``.
        raise ValueError(
            "unmeasured_run: EtlRun reports no rows or no bytes; an empty run prices nothing"
        )
    if node.throughput_rows_s <= 0:
        raise ValueError("incomplete_data_node: throughput_rows_s must be > 0")
    row_ratio = run.rows_per_s / node.throughput_rows_s
    bw_fraction = min(max(row_ratio, 1e-9), 1.0)
    cpu_fraction = run.cpu_busy_fraction
    if cpu_fraction is None or cpu_fraction <= 0.0:
        # A measured plan may not carry a fabricated 100 % CPU figure: the whole point of
        # ``eff_flops`` here is that it was observed. Fail closed and let the caller price from the
        # declaration (labelled ``modelled``) instead.
        raise ValueError(
            "unmeasurable_cpu_time: a measured ETL plan needs a CPU clock "
            "(resource.getrusage); price from the DataNode declaration instead"
        )
    flops_fraction = min(cpu_fraction, 1.0)
    cpu_note = f"cpu_busy={cpu_fraction:.3f}"
    return LoweredPlan(
        intent=StageIntent.ETL,
        target_key=f"cpu:{node.vcpu_count}vcpu",
        backend_key=f"dataplane:{engine}",
        lowerer_key=ETL_PLUGIN_KEY,
        technique=f"dataplane:{engine}",
        eff_flops=flops_fraction,
        eff_bw=bw_fraction,
        technique_verified=True,  # guarded above: rows and bytes were both observed
        provenance=run.provenance,  # never upgraded: a ``modelled`` run stays modelled
        notes=(
            f"measured {run.describe()}; declared {node.throughput_rows_s:.1f} rows/s / "
            f"{node.throughput_mb_s:.3f} MB/s; achieved/declared={row_ratio:.3f}x; {cpu_note}"
        ),
    )


#: Data-plane registry: ETL plans only, kept separate from the ISA-keyed lowering registry.
DATA_PLANE_REGISTRY = LoweringRegistry()
DATA_PLANE_REGISTRY.register(EtlLoweringPlugin())


def etl_lowered_plan(
    node: DataNode,
    *,
    run: EtlRun | None = None,
    registry: LoweringRegistry | None = None,
) -> LoweredPlan:
    """Resolve the ETL plan for ``node`` through the data-plane registry.

    Args:
        node: The data-plane node to price.
        run: Optional measured run; supplying one switches the plan to ``measured``.
        registry: Registry to resolve through (injectable for tests and preview builds).

    Returns:
        The :class:`LoweredPlan` for ``StageIntent.ETL``.

    Raises:
        LoweringMissError: When no registered data-plane plugin can price the node (a node that declares
            no sustained throughput).
    """
    active = registry or DATA_PLANE_REGISTRY
    for plugin in active.plugins_for(StageIntent.ETL):
        if plugin.supports(node, None, StageIntent.ETL, quant=run):  # type: ignore[arg-type]
            return plugin.lower(node, None, StageIntent.ETL, quant=run)  # type: ignore[arg-type]
    raise LoweringMissError(
        "no_lowering_plugin",
        target_key=f"cpu:{getattr(node, 'vcpu_count', 0)}vcpu",
        backend_key=f"dataplane:{getattr(node, 'engine', 'unknown')}",
        intent=StageIntent.ETL,
        candidates=active.candidates_for(StageIntent.ETL),
    )


def etl_feeds_the_accelerator(
    node: DataNode,
    corpus: CorpusSpec,
    accelerator_tok_s: float,
    *,
    run: EtlRun | None = None,
    margin_fraction: float = 0.10,
) -> FeedingVerdict:
    """Decide whether the data plane can keep the accelerator supplied.

    The accelerator consumes ``accelerator_tok_s``; every corpus row carries ``tokens_per_row``. The data
    plane's row rate therefore has to reach ``accelerator_tok_s / tokens_per_row``. This is the Amdahl
    term the ETL stage exists to expose: a 10 000 tok/s GPU on 512-token rows needs ~19.5 rows/s, which a
    2 vCPU node will miss and a 32 vCPU node will not.

    Args:
        node: The data-plane node.
        corpus: Corpus shape (tokens per row) the model consumes.
        accelerator_tok_s: Token consumption rate of the accelerator tier (``> 0``).
        run: Measured run to prefer over the declaration.
        margin_fraction: Half-width of the ``balanced`` band (default 0.10 = ±10 %).

    Returns:
        A :class:`FeedingVerdict`. A negative ``headroom_fraction`` means starvation.

    Raises:
        ValueError: When ``accelerator_tok_s`` or ``corpus.tokens_per_row`` is not positive.
    """
    if accelerator_tok_s <= 0:
        raise ValueError("invalid_accelerator_rate: accelerator_tok_s must be > 0")
    if corpus.tokens_per_row <= 0:
        raise ValueError("invalid_corpus: tokens_per_row must be > 0")
    if float(getattr(node, "throughput_rows_s", 0.0) or 0.0) <= 0.0:
        raise ValueError("incomplete_data_node: throughput_rows_s must be > 0")
    required = accelerator_tok_s / corpus.tokens_per_row
    if run is not None:
        available = run.rows_per_s
        provenance: Provenance = "measured"
        source = f"measured ({run.engine})"
    else:
        available = float(node.throughput_rows_s)
        provenance = getattr(node, "provenance", "modelled")
        source = f"declared ({node.engine})"
    headroom = (available / required) - 1.0
    if headroom < -margin_fraction:
        verdict: Literal["etl_bound", "balanced", "accelerator_bound"] = "etl_bound"
    elif headroom > margin_fraction:
        verdict = "accelerator_bound"
    else:
        verdict = "balanced"
    return FeedingVerdict(
        verdict=verdict,
        rows_per_s_required=required,
        rows_per_s_available=available,
        tokens_per_s_available=available * corpus.tokens_per_row,
        headroom_fraction=headroom,
        provenance=provenance,
        notes=(
            f"{verdict}: {available:.1f} rows/s {source} vs {required:.2f} rows/s needed by "
            f"{accelerator_tok_s:.0f} tok/s on {corpus.tokens_per_row}-token rows "
            f"(corpus {corpus.name!r})"
        ),
    )


__all__ = [
    "DATA_PLANE_REGISTRY",
    "ETL_PLUGIN_KEY",
    "ETL_SUPPORTED_INTENTS",
    "EtlLoweringPlugin",
    "FeedingVerdict",
    "build_plan",
    "etl_feeds_the_accelerator",
    "etl_lowered_plan",
]
