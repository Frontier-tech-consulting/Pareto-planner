"""Deterministic roofline simulation engine: (WorkloadSpec, Environment) -> EvidenceRecords.

Guarantees:
  * **Byte-identical reruns:** ``id = deterministic_id(...)`` and ``created_at = 0.0``
    so two runs over identical inputs produce identical JSON (Review Finding #15).
  * **Strict provenance:** every emitted record carries ``provenance=EvidenceStatus.MODELLED``
    and ``source="simulate/roofline:v1"``, plus explicit ``uncertainty_pct`` and
    ``bound`` (``"compute"`` | ``"memory"``) in ``config``.
  * **Honest quality:** formats without a cited retention figure emit
    ``quality=None`` so they land in the dossier's ``unscored`` bucket.
  * **Cost apportionment (Review Finding #8):** environment records price from
    the environment cost block (with derived IT power + electricity); unpriced
    environments emit ``cost=None``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, get_args

from paretoplanner.environments import (
    EdgeEnvironment,
    Environment,
    HybridEnvironment,
    RackEnvironment,
)
from paretoplanner.evidence import (
    Cost,
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    EvidenceStore,
    Metrics,
    Quality,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
    deterministic_id,
    estimate_capex_cost,
)
from paretoplanner.simulate.calibrate import calibrate_efficiencies
from paretoplanner.simulate.efficiencies import stage_efficiencies
from paretoplanner.simulate.partition import InfeasiblePartitionError, partition_prefill_decode
from paretoplanner.simulate.quant import get_quant_format
from paretoplanner.simulate.roofline import evaluate_roofline
from paretoplanner.targets import QuantId, get, get_backend, resolve
from paretoplanner.workload import ModelArchSpec, WorkloadSpec

#: Fallback architecture specs for common open models when WorkloadSpec.model_arch is omitted.
MODEL_ARCH_PRESETS: dict[str, ModelArchSpec] = {
    "Qwen/Qwen2.5-7B": ModelArchSpec(
        params_b=7.6, num_layers=28, num_heads=28, num_kv_heads=4, head_dim=128
    ),
    "meta-llama/Llama-3.1-8B-Instruct": ModelArchSpec(
        params_b=8.0, num_layers=32, num_heads=32, num_kv_heads=8, head_dim=128
    ),
    "meta-llama/Llama-3.1-70B-Instruct": ModelArchSpec(
        params_b=70.6, num_layers=80, num_heads=64, num_kv_heads=8, head_dim=128
    ),
}


def resolve_model_arch(workload: WorkloadSpec) -> ModelArchSpec:
    if workload.model_arch is not None:
        return workload.model_arch
    for stage in workload.stages:
        if stage.model and stage.model in MODEL_ARCH_PRESETS:
            return MODEL_ARCH_PRESETS[stage.model]
    # Conservative 7B-class fallback, explicitly recorded in config.
    return MODEL_ARCH_PRESETS["Qwen/Qwen2.5-7B"]


#: What an edge device's declared numerics mean for the roofline. Keyed by
#: ``(weight_dtype, activation_dtype)``; a pair with no entry is refused rather than guessed.
_EDGE_QUANT_BY_NUMERICS: dict[tuple[str, str], QuantId] = {
    # Only pairs whose activation dtype the roofline can price with the *same* byte width are mapped.
    # `w8/int16` (Hexagon A16) and `w4/fp16` have no QuantId here: pricing them as A8 or as int16 would
    # silently price a different model than the one that runs, which is the bug this table exists to stop.
    ("w8", "int8"): QuantId.QNN_W8A8,
    ("w4", "int16"): QuantId.QNN_W4A16,
    ("fp16", "fp16"): QuantId.FP16,
    ("bf16", "bf16"): QuantId.BF16,
}


def _quant_for_edge_device(device: Any, backend_key: str) -> QuantId:
    """Resolve the quantisation an edge device declared, falling back only where the runtime implies one.

    Args:
        device: The :class:`~paretoplanner.environments.EdgeDevice`.
        backend_key: Runtime key on the device.

    Returns:
        The :class:`QuantId` the roofline should price.

    Raises:
        ValueError: ``unmapped_edge_numerics`` when the declaration has no roofline mapping — guessing one
            would silently price a different model than the one that runs.
    """
    numerics = getattr(device, "numerics", None)
    if numerics is None:
        # Nothing declared. A runtime that implies a format supplies it; anything else refuses, because a
        # default here is exactly what silently mispriced the handsets before.
        if backend_key == "mlx":
            return QuantId.MLX_4BIT_G64
        raise ValueError(
            f"undeclared_edge_numerics: {device.target} declares no numerics and runtime "
            f"{backend_key!r} implies none"
        )
    if numerics is not None:
        key = (
            str(getattr(numerics.weight_dtype, "value", numerics.weight_dtype)),
            str(getattr(numerics.activation_dtype, "value", numerics.activation_dtype)),
        )
        if key in _EDGE_QUANT_BY_NUMERICS:
            return _EDGE_QUANT_BY_NUMERICS[key]
        raise ValueError(
            f"unmapped_edge_numerics: {device.target} declares {key[0]} weights / {key[1]} activations; "
            f"known pairs: {sorted(_EDGE_QUANT_BY_NUMERICS)}"
        )


#: The DeviceInfo vendor vocabulary, derived from the schema so the two cannot
#: drift. A preset vendor not listed there must be added to ``DeviceInfo.vendor``
#: before it can be emitted — never silently relabelled. The old fallback mapped
#: intel/generic to "cpu", which corrupted the device identity of every Intel
#: record it touched.
_DEVICE_VENDORS = frozenset(get_args(DeviceInfo.model_fields["vendor"].annotation))


def _vendor_literal(vendor: str) -> str:
    if vendor not in _DEVICE_VENDORS:
        raise ValueError(
            f"unknown device vendor {vendor!r}; add it to DeviceInfo.vendor before emitting"
        )
    return vendor


def _build_cost(
    env: Environment,
    *,
    decode_tok_s_per_device: float,
    total_devices: int,
) -> Cost | None:
    if env.cost is None:
        return None
    total_tok_s = decode_tok_s_per_device * total_devices
    if total_tok_s <= 0.0:
        # Clamping a zero throughput to 1e-6 produced a finite, enormous USD/1M that looked like a price.
        return None
    if env.cost.model == "sovereign_capex":
        if env.cost.capex_usd is None or env.cost.amortization_months is None:
            raise ValueError(
                "incomplete_sovereign_capex: capex_usd and amortization_months are both required"
            )
        if isinstance(env, RackEnvironment):
            power_kw = env.effective_power_kw
        elif env.cost.power_kw is None:
            # No invented charging power: a fleet that does not declare its draw cannot be priced.
            raise ValueError(
                f"missing_edge_power_kw: {getattr(env, 'name', 'edge tier')} declares a capex model "
                "without power_kw"
            )
        else:
            power_kw = env.cost.power_kw
        capex_block = estimate_capex_cost(
            capex_usd=env.cost.capex_usd,
            amortization_months=env.cost.amortization_months,
            power_kw=round(power_kw, 3),
            electricity_usd_per_kwh=(
                0.12 if env.cost.electricity_usd_per_kwh is None else env.cost.electricity_usd_per_kwh
            ),
            pue=env.cost.pue,
            utilization_pct=env.cost.utilization_pct,
            tokens_per_second=total_tok_s,
        )
        return Cost(model="sovereign_capex", sovereign_capex=capex_block)
    # ``EnvironmentCost`` carries no hourly rate, so a ``cloud_opex`` environment cannot be priced from the
    # declaration alone. Emitting 0.0 here would make every such record free and dominate every frontier it
    # entered, so the honest answer is "no cost" — the record is still emitted, and a dossier shows it unpriced.
    if env.cost.model == "cloud_opex":
        return None
    return None


@dataclass(frozen=True)
class CandidateOutcome:
    """What happened to one candidate node in the environment.

    A frontier with gaps and no explanation is unusable: an operator cannot tell "this GPU is too slow" from
    "the arrival rate is above what the queue can take". Every candidate therefore reports whether it produced
    a record and, when it did not, the reason the engine already computed.

    Attributes:
        target_key: Preset key of the hardware.
        backend_key: Runtime backend on that node.
        quant: Quantisation identifier, as declared (``fp16`` when none was).
        evaluated: Whether a record was emitted.
        reason: Why it was skipped — ``incompatible_triple``, the roofline's own ``infeasible_reason``, or an
            empty string when evaluated.
        tier: ``edge`` or ``cloud`` for a hybrid environment, empty otherwise. Without it a combined fleet
            report cannot say which half of the cascade a row belongs to.
    """

    target_key: str
    backend_key: str
    quant: str
    evaluated: bool
    reason: str = ""
    tier: str = ""

    def describe(self) -> str:
        """One-line audit string."""
        state = "evaluated" if self.evaluated else f"skipped: {self.reason}"
        return f"{self.target_key} + {self.backend_key} @ {self.quant}: {state}"


@dataclass(frozen=True)
class SimulationOutcome:
    """Records plus the per-candidate verdicts that produced them.

    Attributes:
        records: The evidence records the frontier is built from.
        candidates: One outcome per node considered, in environment order.
    """

    records: tuple[EvidenceRecord, ...]
    candidates: tuple[CandidateOutcome, ...]

    @property
    def skipped(self) -> tuple[CandidateOutcome, ...]:
        """Candidates that produced no record."""
        return tuple(candidate for candidate in self.candidates if not candidate.evaluated)


def simulate(
    workload: WorkloadSpec,
    environment: Environment,
    *,
    store: EvidenceStore | None = None,
    calibration_records: Sequence[EvidenceRecord] = (),
) -> list[EvidenceRecord]:
    """Project ``workload`` onto every feasible entry of ``environment``.

    For ``RackEnvironment`` with >1 distinct node class, also emits one
    stage-level disaggregated Prefill/Decode partition record.
    """
    return list(
        simulate_with_diagnostics(
            workload, environment, store=store, calibration_records=calibration_records
        ).records
    )


def simulate_with_diagnostics(
    workload: WorkloadSpec,
    environment: Environment,
    *,
    store: EvidenceStore | None = None,
    calibration_records: Sequence[EvidenceRecord] = (),
) -> SimulationOutcome:
    """Project ``workload`` onto ``environment``, reporting why each candidate was dropped.

    Same computation as :func:`simulate`; the only difference is that a skipped node is recorded instead of
    disappearing. Callers that want just the records use :func:`simulate`.

    Args:
        workload: The traffic to price.
        environment: The hardware to price it on.
        store: Optional evidence store to consult.
        calibration_records: Records used to calibrate efficiencies.

    Returns:
        A :class:`SimulationOutcome` with the records and one outcome per candidate node.
    """
    candidates: list[CandidateOutcome] = []

    if isinstance(environment, HybridEnvironment):
        # A hybrid is two environments and a link. Price each half through this same function rather than
        # duplicating the roofline path, and tag what came from where — an operator reading a combined fleet
        # report has to be able to tell a phone row from a datacentre row.
        records: list[EvidenceRecord] = []
        for tier, tier_env in (("edge", environment.edge_tier), ("cloud", environment.cloud_tier)):
            # The cost model is declared on the fleet, so the tiers inherit it — otherwise a hybrid report
            # shows every row as priceless and no tier comparison is possible.
            # Each tier prices from its **own** declaration. A fleet-level capex copied onto the cloud rack
            # would be billed once per node class (every row claiming the whole fleet's capital), which
            # inflates USD/1M by the number of node classes. Unpriced is honest; double-counted is not.
            tier_outcome = simulate_with_diagnostics(
                workload, tier_env, store=store, calibration_records=calibration_records
            )
            records.extend(
                record.model_copy(
                    update={"config": {**(record.config or {}), "cascade_tier": tier}}
                )
                for record in tier_outcome.records
            )
            candidates.extend(
                CandidateOutcome(
                    target_key=candidate.target_key,
                    backend_key=candidate.backend_key,
                    quant=candidate.quant,
                    evaluated=candidate.evaluated,
                    reason=candidate.reason,
                    tier=tier,
                )
                for candidate in tier_outcome.candidates
            )
        return SimulationOutcome(records=tuple(records), candidates=tuple(candidates))

    arch = resolve_model_arch(workload)
    prompt_tokens = int(
        (workload.traffic.input_tokens_min + workload.traffic.input_tokens_max) // 2
    )
    output_tokens = workload.traffic.output_tokens
    batch = workload.traffic.concurrency
    model_name = workload.stages[0].model or workload.name
    records: list[EvidenceRecord] = []

    if isinstance(environment, RackEnvironment):
        for node in environment.nodes:
            target = get(node.target)
            backend = get_backend(node.engine)
            quant = node.quant or QuantId.FP16
            verdict = resolve(target, backend, quant)
            if not verdict.compatible:
                candidates.append(
                    CandidateOutcome(
                        target_key=target.key,
                        backend_key=backend.key,
                        quant=quant.value,
                        evaluated=False,
                        reason=f"incompatible_triple: {getattr(verdict, 'reason', 'rejected')}",
                    )
                )
                continue

            cal = calibrate_efficiencies(
                calibration_records,
                target=target,
                backend=backend,
                arch=arch,
                quant=quant,
            )
            # Efficiencies come from the lowering seam (calibrated > plugin > backend basis), so the
            # simulator never reads a vendor table or branches on an ISA itself.
            eff = stage_efficiencies(target, backend, quant=quant, calibration=cal)
            res = evaluate_roofline(
                target=target,
                backend=backend,
                arch=arch,
                quant=quant,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                batch=batch,
                tp_degree=node.tp_degree,
                arrival_rate_rps=workload.traffic.arrival_rate_rps,
                prefill_efficiency=eff.prefill_efficiency,
                decode_efficiency=eff.decode_efficiency,
            )
            if not res.feasible or res.decode_tok_s_per_device is None:
                candidates.append(
                    CandidateOutcome(
                        target_key=target.key,
                        backend_key=backend.key,
                        quant=quant.value,
                        evaluated=False,
                        reason=str(getattr(res, "infeasible_reason", "") or "infeasible"),
                    )
                )
                continue

            qf = get_quant_format(quant)
            quality = (
                Quality(eval_suite=qf.eval_suite or "cited-quant", score=qf.quality_retention)
                if qf.quality_retention is not None
                else None
            )
            cost = _build_cost(
                environment,
                decode_tok_s_per_device=res.decode_tok_s_per_device,
                total_devices=environment.total_gpus,
            )
            rec_id = deterministic_id(
                workload.name,
                environment.name,
                target.key,
                backend.key,
                quant.value,
                node.tp_degree,
                prompt_tokens,
                output_tokens,
                batch,
            )
            rec = EvidenceRecord(
                id=rec_id,
                created_at=0.0,
                spec_ref="00-core-simulate",
                layer="L2",
                scope="serving_e2e",
                provenance=EvidenceStatus.MODELLED,
                source="simulate/roofline:v1",
                device=DeviceInfo(
                    vendor=_vendor_literal(target.vendor),  # type: ignore[arg-type]
                    name=target.key,
                    vram_gb=target.mem_capacity_gb,
                    interconnect=target.interconnect,
                    status=target.status,
                ),
                software=SoftwareInfo(versions={"simulator": "roofline-v1", "engine": backend.key}),
                workload=WorkloadFingerprint(
                    profile="dag" if workload.is_dag else "single",
                    model=model_name,
                    seq_lens=[prompt_tokens, output_tokens],
                    batch=batch,
                    unique_prefix_ratio=workload.traffic.unique_prefix_ratio,
                ),
                config={
                    "target": target.key,
                    "backend": backend.key,
                    "quant": quant.value,
                    "tp_degree": node.tp_degree,
                    "bound": res.bound,
                    "arithmetic_intensity": res.arithmetic_intensity,
                    "vram_required_gb": res.vram_required_gb,
                    "uncertainty_pct": cal.uncertainty_pct,
                    "efficiency_source": cal.efficiency_source,
                    "assumptions": res.assumptions,
                },
                metrics=Metrics(
                    ttft_p50_ms=res.ttft_p50_ms,
                    ttft_p95_ms=res.ttft_p95_ms,
                    itl_p50_ms=res.itl_p50_ms,
                    itl_p95_ms=res.itl_p95_ms,
                    tok_s_per_gpu=res.decode_tok_s_per_device,
                    prefill_tok_s_per_gpu=res.prefill_tok_s_per_device,
                    queue_wait_ms=res.queue_wait_ms if res.queue_wait_ms > 0 else None,
                    peak_ram_mb=round(res.vram_required_gb * 1024.0, 2),
                ),
                quality=quality,
                cost=cost,
                controls=[
                    f"roofline:{res.bound}",
                    f"efficiency:{cal.efficiency_source}",
                    f"uncertainty:+/-{cal.uncertainty_pct}%",
                ],
                verdict=Verdict(
                    gate="pass",
                    notes=f"modelled {target.key}/{backend.key}/{quant.value} ({res.bound}-bound)",
                ),
            )
            records.append(rec)
            candidates.append(
                CandidateOutcome(
                    target_key=target.key,
                    backend_key=backend.key,
                    quant=quant.value,
                    evaluated=True,
                )
            )

        # Emit one disaggregated P/D partition record when multiple node classes exist.
        if len(environment.nodes) > 1:
            try:
                plan = partition_prefill_decode(
                    arch=arch,
                    env=environment,
                    prompt_tokens=prompt_tokens,
                    output_tokens=output_tokens,
                    batch=batch,
                )
            except InfeasiblePartitionError:
                plan = None
            if plan is not None and plan.is_disaggregated:
                d_target = get(plan.decode.target_key)
                qf = get_quant_format(plan.decode.quant_id)
                quality = (
                    Quality(eval_suite=qf.eval_suite or "cited-quant", score=qf.quality_retention)
                    if qf.quality_retention is not None
                    else None
                )
                assert plan.decode_roofline.decode_tok_s_per_device is not None
                cost = _build_cost(
                    environment,
                    decode_tok_s_per_device=plan.decode_roofline.decode_tok_s_per_device,
                    total_devices=environment.total_gpus,
                )
                rec_id = deterministic_id(
                    "partition",
                    workload.name,
                    environment.name,
                    plan.prefill.target_key,
                    plan.decode.target_key,
                    prompt_tokens,
                    output_tokens,
                    batch,
                )
                records.append(
                    EvidenceRecord(
                        id=rec_id,
                        created_at=0.0,
                        spec_ref="00-core-simulate",
                        layer="L2",
                        scope="serving_e2e",
                        provenance=EvidenceStatus.MODELLED,
                        source="simulate/partition:v1",
                        device=DeviceInfo(
                            vendor=_vendor_literal(d_target.vendor),  # type: ignore[arg-type]
                            name=f"{plan.prefill.target_key}+{plan.decode.target_key}",
                            vram_gb=d_target.mem_capacity_gb,
                            status=d_target.status,
                        ),
                        software=SoftwareInfo(versions={"simulator": "partition-v1"}),
                        workload=WorkloadFingerprint(
                            profile="dag",
                            model=model_name,
                            seq_lens=[prompt_tokens, output_tokens],
                            batch=batch,
                            stages=["prefill", "decode"],
                        ),
                        config={
                            "partition": "disaggregated_pd",
                            "prefill_target": plan.prefill.target_key,
                            "decode_target": plan.decode.target_key,
                            "bound": plan.decode_roofline.bound,
                            "uncertainty_pct": 35.0,
                            "note": plan.note,
                        },
                        metrics=Metrics(
                            ttft_p50_ms=plan.prefill_roofline.ttft_p50_ms,
                            ttft_p95_ms=plan.prefill_roofline.ttft_p95_ms,
                            itl_p50_ms=plan.decode_roofline.itl_p50_ms,
                            itl_p95_ms=plan.decode_roofline.itl_p95_ms,
                            tok_s_per_gpu=plan.decode_roofline.decode_tok_s_per_device,
                            prefill_tok_s_per_gpu=plan.prefill_roofline.prefill_tok_s_per_device,
                        ),
                        quality=quality,
                        cost=cost,
                        controls=["partition:greedy-pd", "inter_stage_transfer:v0.2-omitted"],
                        verdict=Verdict(
                            gate="pass",
                            notes=f"disaggregated P({plan.prefill.target_key})->D({plan.decode.target_key})",
                        ),
                    )
                )

    elif isinstance(environment, EdgeEnvironment):
        for dev in environment.devices:
            target = get(dev.target)
            backend_key = dev.runtime.value
            try:
                backend = get_backend(backend_key)
            except KeyError:
                candidates.append(
                    CandidateOutcome(
                        target_key=target.key,
                        backend_key=backend_key,
                        quant="-",
                        evaluated=False,
                        reason=f"unknown_backend: {backend_key!r}",
                        tier="edge",
                    )
                )
                continue
            # The environment declares its numerics; the engine must price *those*. Hardcoding fp16 priced
            # an int8 phone as fp16, and the phone was then skipped for lacking an fp16 ceiling — the plan
            # said "infeasible" when the real fault was that we ignored the declaration.
            try:
                quant = _quant_for_edge_device(dev, backend_key)
            except ValueError as exc:
                candidates.append(
                    CandidateOutcome(
                        target_key=target.key,
                        backend_key=backend_key,
                        quant="-",
                        evaluated=False,
                        reason=str(exc),
                        tier="edge",
                    )
                )
                continue
            res = evaluate_roofline(
                target=target,
                backend=backend,
                arch=arch,
                quant=quant,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                batch=1,
            )
            if not res.feasible or res.decode_tok_s_per_device is None:
                candidates.append(
                    CandidateOutcome(
                        target_key=target.key,
                        backend_key=backend.key,
                        quant=quant.value,
                        evaluated=False,
                        reason=str(getattr(res, "infeasible_reason", "") or "infeasible"),
                    )
                )
                continue
            rec_id = deterministic_id(
                workload.name, environment.name, target.key, backend_key, quant.value
            )
            candidates.append(
                CandidateOutcome(
                    target_key=target.key,
                    backend_key=backend_key,
                    quant=quant.value,
                    evaluated=True,
                )
            )
            records.append(
                EvidenceRecord(
                    id=rec_id,
                    created_at=0.0,
                    spec_ref="00-core-simulate",
                    layer="L4",
                    scope="serving_e2e",
                    provenance=EvidenceStatus.MODELLED,
                    source="simulate/roofline:v1",
                    device=DeviceInfo(
                        vendor=_vendor_literal(target.vendor),  # type: ignore[arg-type]
                        name=target.key,
                        vram_gb=target.mem_capacity_gb,
                        status=target.status,
                    ),
                    # A modelled record may never claim an exact-SKU identity: the
                    # environment can declare one, but the number was projected, not
                    # measured on that silicon. G-honesty enforces this.
                    runtime_stack=dev.runtime_stack().model_copy(update={"is_exact_target": False}),
                    software=SoftwareInfo(
                        versions={"simulator": "roofline-v1", "engine": backend_key}
                    ),
                    workload=WorkloadFingerprint(
                        profile="single",
                        model=model_name,
                        seq_lens=[prompt_tokens, output_tokens],
                        batch=1,
                    ),
                    config={
                        "target": target.key,
                        "backend": backend_key,
                        "quant": quant.value,
                        "bound": res.bound,
                        "uncertainty_pct": 35.0,
                    },
                    metrics=Metrics(
                        ttft_p50_ms=res.ttft_p50_ms,
                        ttft_p95_ms=res.ttft_p95_ms,
                        itl_p50_ms=res.itl_p50_ms,
                        itl_p95_ms=res.itl_p95_ms,
                        tok_s_per_gpu=res.decode_tok_s_per_device,
                        prefill_tok_s_per_gpu=res.prefill_tok_s_per_device,
                    ),
                    # Priced from the device population's own declaration, amortised over `count` handsets.
                    # An unpriced record is a dash in the report; a fabricated zero would win every frontier.
                    cost=_build_cost(
                        environment,
                        decode_tok_s_per_device=res.decode_tok_s_per_device,
                        total_devices=max(int(getattr(dev, "count", 1) or 1), 1),
                    ),
                    verdict=Verdict(gate="pass", notes=f"modelled edge {target.key}/{backend_key}"),
                )
            )

    if store is not None:
        for rec in records:
            store.append(rec)

    return SimulationOutcome(records=tuple(records), candidates=tuple(candidates))


__all__ = [
    "MODEL_ARCH_PRESETS",
    "resolve_model_arch",
    "simulate",
]
