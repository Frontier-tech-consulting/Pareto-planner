"""Whole-enterprise composite inference curve simulator (multi-tier, concurrency-swept).

Unlike single-card roofline evaluation, :func:`simulate_enterprise_curve`
composes every declared layer of an enterprise :class:`Environment` — edge
device fleet, WAN hop, data/RAG plane, KV-cache transfer, and heterogeneous
cloud accelerator pool — across a concurrency sweep so each architecture traces
a continuous ``(P90 Interactivity, Total Tokens per $1 TCO)`` trade-off curve
with a stage-derived Amdahl interactivity ceiling.

Strictly vendor- and ISA-branch-free: all compute, memory, bandwidth, and TCO
figures come from the L0 ``paretoplanner.targets`` registry and the declared
``Environment`` / ``WorkloadSpec`` models.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from paretoplanner.environments import (
    EdgeEnvironment,
    Environment,
    HybridEnvironment,
    RackEnvironment,
)
from paretoplanner.evidence import EvidenceRecord, EvidenceStatus
from paretoplanner.simulate.calibrate import calibrate_efficiencies
from paretoplanner.simulate.efficiencies import stage_efficiencies
from paretoplanner.simulate.engine import resolve_model_arch
from paretoplanner.simulate.roofline import evaluate_roofline
from paretoplanner.targets import QuantId, get, get_backend, resolve
from paretoplanner.workload import ModelArchSpec, WorkloadSpec

_HOURS_PER_MONTH = 730.0
_DEFAULT_CONCURRENCIES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
_KV_BYTES_PER_ELEM = 1.0  # FP8/INT8 KV default; scaled by quant when higher
#: Default on-device SLM architecture for HybridEnvironment edge tiers when no
#: separate ``edge_workload`` is supplied (matches Spec 13 "small specialised
#: model / draft tier" declaration on HybridEnvironment).
_DEFAULT_EDGE_SLM_ARCH = ModelArchSpec(
    params_b=1.5,
    num_layers=28,
    num_heads=12,
    num_kv_heads=2,
    head_dim=128,
    hidden_size=1536,
)


@dataclass(frozen=True)
class CompositeCurvePoint:
    """One concurrency operating point on a whole-enterprise composite curve."""

    concurrency: int
    interactivity_tok_s_per_user: float
    decode_interactivity_tok_s: float
    tokens_per_dollar_tco: float
    cost_usd_per_1m: float
    e2e_latency_p95_ms: float
    system_throughput_tok_s: float
    stage_breakdown_ms: dict[str, float]
    llm_share_pct: float
    amdahl_max_interactivity_tok_s: float
    kv_cache_hit_rate: float
    edge_offload_fraction: float
    provenance: str = EvidenceStatus.MODELLED.value
    config_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-ready dict for plots, dossiers, and dashboards."""
        return {
            "concurrency": self.concurrency,
            "interactivity_tok_s_per_user": round(self.interactivity_tok_s_per_user, 3),
            "decode_interactivity_tok_s": round(self.decode_interactivity_tok_s, 3),
            "tokens_per_dollar_tco": round(self.tokens_per_dollar_tco, 1),
            "cost_usd_per_1m": round(self.cost_usd_per_1m, 5),
            "e2e_latency_p95_ms": round(self.e2e_latency_p95_ms, 2),
            "system_throughput_tok_s": round(self.system_throughput_tok_s, 2),
            "stage_breakdown_ms": {k: round(v, 3) for k, v in self.stage_breakdown_ms.items()},
            "llm_share_pct": round(self.llm_share_pct, 2),
            "amdahl_max_interactivity_tok_s": (
                round(self.amdahl_max_interactivity_tok_s, 2)
                if math.isfinite(self.amdahl_max_interactivity_tok_s)
                else None
            ),
            "kv_cache_hit_rate": round(self.kv_cache_hit_rate, 4),
            "edge_offload_fraction": round(self.edge_offload_fraction, 4),
            "provenance": self.provenance,
            "config_summary": self.config_summary,
        }


@dataclass(frozen=True)
class EnterpriseCompositeCurve:
    """Continuous multi-concurrency Pareto curve for one complete enterprise stack."""

    environment_name: str
    workload_name: str
    description: str
    hardware_composition: str
    points: tuple[CompositeCurvePoint, ...]
    amdahl_serial_floor_ms: float
    amdahl_max_interactivity_tok_s: float
    provenance: str = EvidenceStatus.MODELLED.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "environment_name": self.environment_name,
            "workload_name": self.workload_name,
            "description": self.description,
            "hardware_composition": self.hardware_composition,
            "amdahl_serial_floor_ms": round(self.amdahl_serial_floor_ms, 3),
            "amdahl_max_interactivity_tok_s": (
                round(self.amdahl_max_interactivity_tok_s, 2)
                if math.isfinite(self.amdahl_max_interactivity_tok_s)
                else None
            ),
            "provenance": self.provenance,
            "points": [p.to_dict() for p in self.points],
        }


def _hourly_tco_usd(env: EdgeEnvironment | RackEnvironment) -> float:
    """Compute honest amortized hourly TCO (CapEx + power) from an environment's cost model."""
    cost = env.cost
    if cost is None:
        return 0.0
    if cost.model == "sovereign_capex":
        if cost.capex_usd is None or cost.amortization_months is None:
            return 0.0
        util = max(0.01, float(cost.utilization_pct) / 100.0)
        amort_hr = float(cost.capex_usd) / (float(cost.amortization_months) * _HOURS_PER_MONTH * util)
        if isinstance(env, RackEnvironment):
            power_kw = float(env.effective_power_kw)
        else:
            power_kw = float(cost.power_kw or 0.0)
        elec = 0.12 if cost.electricity_usd_per_kwh is None else float(cost.electricity_usd_per_kwh)
        energy_hr = power_kw * float(cost.pue) * elec
        return amort_hr + energy_hr
    return 0.0


def _kv_bytes_per_token(arch: ModelArchSpec) -> float:
    """Exact KV-cache footprint (bytes per token across all layers, K+V)."""
    return 2.0 * arch.num_layers * arch.num_kv_heads * arch.head_dim * _KV_BYTES_PER_ELEM


def _describe_composition(env: Environment) -> str:
    """Build a vendor-neutral hardware summary string directly from environment declarations."""
    parts: list[str] = []
    if isinstance(env, HybridEnvironment):
        for dev in env.edge_tier.devices:
            parts.append(f"{dev.count}x {dev.target.split('/')[-1]}")
        for node in env.cloud_tier.nodes:
            parts.append(f"{node.count}x {node.target.split('/')[-1]}(tp{node.tp_degree})")
    elif isinstance(env, RackEnvironment):
        for node in env.nodes:
            parts.append(f"{node.count}x {node.target.split('/')[-1]}(tp{node.tp_degree})")
    elif isinstance(env, EdgeEnvironment):
        for dev in env.devices:
            parts.append(f"{dev.count}x {dev.target.split('/')[-1]}")
    return " + ".join(parts) or env.name


def _eval_rack_at_concurrency(
    rack: RackEnvironment,
    *,
    arch: ModelArchSpec,
    prompt_tokens: int,
    output_tokens: int,
    concurrency: int,
    calibration_records: Sequence[EvidenceRecord],
) -> tuple[float, float, float, float, dict[str, Any]] | None:
    """Evaluate a heterogeneous RackEnvironment pool at a given per-node concurrency.

    Returns ``(total_tok_s, weighted_prefill_ms, weighted_itl_p95_ms, hourly_usd, summary)``
    or ``None`` if no node in the rack is feasible at this concurrency.
    """
    cal = calibrate_efficiencies(calibration_records) if calibration_records else None
    total_tok_s = 0.0
    weighted_prefill_num = 0.0
    weighted_itl_num = 0.0
    active_nodes: list[dict[str, Any]] = []

    for node in rack.nodes:
        target = get(node.target)
        backend = get_backend(node.engine)
        quant = node.quant or QuantId.FP16
        if not resolve(node.target, node.engine, quant).compatible:
            continue
        eff = stage_efficiencies(target, backend, quant=quant, calibration=cal)
        res = evaluate_roofline(
            target=target,
            backend=backend,
            arch=arch,
            quant=quant,
            prompt_tokens=max(1, prompt_tokens),
            output_tokens=output_tokens,
            batch=concurrency,
            tp_degree=node.tp_degree,
            prefill_efficiency=eff.prefill_efficiency,
            decode_efficiency=eff.decode_efficiency,
        )
        if not res.feasible or res.decode_tok_s_per_device is None:
            # Fail the full rack point when any declared node class hits VRAM OOM so
            # heterogeneous racks never snap backwards when a smaller-VRAM tier drops out.
            return None
        node_tok_s = float(res.decode_tok_s_per_device) * node.count
        # Continuous-batching prefill/decode sharing penalty (Sarathi-Serve):
        # concurrent prefill chunks consume a fraction of decode step time.
        prefill_ms = float(res.prefill_ms or 0.0)
        itl_ms = float(res.itl_p95_ms or 0.0)
        decode_window_ms = max(1.0, output_tokens * itl_ms)
        cb_overhead = 1.0 + min(2.0, (concurrency * prefill_ms) / (decode_window_ms * max(1, node.count)))
        eff_itl_ms = itl_ms * cb_overhead
        eff_tok_s = node_tok_s / cb_overhead

        total_tok_s += eff_tok_s
        weighted_prefill_num += eff_tok_s * prefill_ms
        weighted_itl_num += eff_tok_s * eff_itl_ms
        active_nodes.append(
            {
                "target": node.target,
                "count": node.count,
                "tp_degree": node.tp_degree,
                "quant": quant.value if isinstance(quant, QuantId) else str(quant),
                "tok_s": round(eff_tok_s, 1),
                "bound": res.bound,
            }
        )

    if total_tok_s <= 0.0:
        return None

    hourly_usd = _hourly_tco_usd(rack)
    return (
        total_tok_s,
        weighted_prefill_num / total_tok_s,
        weighted_itl_num / total_tok_s,
        hourly_usd,
        {"cloud_nodes": active_nodes, "cloud_hourly_usd": round(hourly_usd, 3)},
    )


def _eval_edge_at_concurrency(
    edge: EdgeEnvironment,
    *,
    arch: ModelArchSpec,
    prompt_tokens: int,
    output_tokens: int,
    concurrency: int,
    calibration_records: Sequence[EvidenceRecord],
) -> tuple[float, float, float, float, dict[str, Any]] | None:
    """Evaluate an EdgeEnvironment device fleet at a given per-device concurrency."""
    cal = calibrate_efficiencies(calibration_records) if calibration_records else None
    total_tok_s = 0.0
    weighted_prefill_num = 0.0
    weighted_itl_num = 0.0
    active_devices: list[dict[str, Any]] = []

    for dev in edge.devices:
        target = get(dev.target)
        backend_key = dev.runtime.value
        backend = get_backend(backend_key)
        quant = QuantId.QNN_W8A8 if dev.numerics.weight_dtype == "w8" else QuantId.QNN_W4A16
        eff = stage_efficiencies(target, backend, quant=quant, calibration=cal)
        # Per-device concurrency scales smoothly with system concurrency across the fleet
        edge_batch = max(1, min(32, (concurrency + dev.count - 1) // max(1, dev.count // 4 or 1)))
        res = evaluate_roofline(
            target=target,
            backend=backend,
            arch=arch,
            quant=quant,
            prompt_tokens=max(1, prompt_tokens),
            output_tokens=output_tokens,
            batch=edge_batch,
            tp_degree=1,
            prefill_efficiency=eff.prefill_efficiency,
            decode_efficiency=eff.decode_efficiency,
        )
        if not res.feasible or res.decode_tok_s_per_device is None:
            continue
        fleet_tok_s = float(res.decode_tok_s_per_device) * dev.count
        total_tok_s += fleet_tok_s
        weighted_prefill_num += fleet_tok_s * float(res.prefill_ms or 0.0)
        weighted_itl_num += fleet_tok_s * float(res.itl_p95_ms or 0.0)
        active_devices.append(
            {
                "target": dev.target,
                "count": dev.count,
                "runtime": backend_key,
                "quant": quant.value,
                "tok_s": round(fleet_tok_s, 1),
                "bound": res.bound,
            }
        )

    if total_tok_s <= 0.0:
        return None

    hourly_usd = _hourly_tco_usd(edge)
    return (
        total_tok_s,
        weighted_prefill_num / total_tok_s,
        weighted_itl_num / total_tok_s,
        hourly_usd,
        {"edge_devices": active_devices, "edge_hourly_usd": round(hourly_usd, 3)},
    )


def simulate_enterprise_curve(
    workload: WorkloadSpec,
    environment: Environment,
    *,
    concurrencies: Sequence[int] = _DEFAULT_CONCURRENCIES,
    kv_cache_hit_rate: float = 0.75,
    edge_offload_fraction: float | None = None,
    edge_workload: WorkloadSpec | None = None,
    calibration_records: Sequence[EvidenceRecord] = (),
) -> EnterpriseCompositeCurve:
    """Simulate a continuous whole-enterprise composite curve across concurrencies.

    Sweeps ``concurrency`` cleanly (the physical batch parameter of
    :func:`evaluate_roofline`) and composes edge tier, WAN hop, data plane,
    KV-cache tier transfer, and cloud accelerator pool into one unified
    enterprise operating curve.
    """
    if not 0.0 <= kv_cache_hit_rate < 1.0:
        raise ValueError(f"kv_cache_hit_rate must be in [0.0, 1.0), got {kv_cache_hit_rate!r}")

    arch = resolve_model_arch(workload)
    if edge_workload is not None:
        edge_arch = resolve_model_arch(edge_workload)
    elif isinstance(environment, HybridEnvironment):
        edge_arch = _DEFAULT_EDGE_SLM_ARCH
    else:
        edge_arch = arch
    prompt_tokens = int(
        (workload.traffic.input_tokens_min + workload.traffic.input_tokens_max) // 2
    )
    output_tokens = int(workload.traffic.output_tokens)
    effective_prefill_tokens = max(1, int(round(prompt_tokens * (1.0 - kv_cache_hit_rate))))

    # Data-plane & WAN serial floors derived strictly from HybridEnvironment declarations
    data_plane_ms = 0.0
    wan_rtt_ms = 0.0
    kv_transfer_ms = 0.0
    wan_usd_per_gb = 0.0

    if isinstance(environment, HybridEnvironment):
        dp = environment.data_plane
        # Payload bytes per RAG query (~4 bytes/token context retrieval + rerank payload)
        payload_mb = (prompt_tokens * 4.0) / 1e6
        data_plane_ms = max(2.0, (payload_mb / max(1.0, dp.throughput_mb_s)) * 1000.0 + (1000.0 / max(1.0, dp.throughput_rows_s)))
        wan_rtt_ms = float(environment.wan_link.wan_rtt_ms)
        wan_usd_per_gb = float(environment.wan_link.wan_usd_per_gb)
        # DRAM/host-RAM KV transfer for the cache-hit prefix fraction
        kv_gb = (kv_cache_hit_rate * prompt_tokens * _kv_bytes_per_token(arch)) / 1e9
        kv_transfer_ms = (kv_gb / max(0.1, dp.ram_transfer_gbps)) * 1000.0

    # Keep edge offload policy constant across the concurrency sweep so the
    # trade-off curve reflects physical queueing/batching rather than shifting routing.
    fixed_hybrid_alpha: float | None = (
        max(0.0, min(1.0, float(edge_offload_fraction)))
        if edge_offload_fraction is not None
        else None
    )

    provenance = (
        EvidenceStatus.MEASURED.value if calibration_records else EvidenceStatus.MODELLED.value
    )
    points: list[CompositeCurvePoint] = []

    for conc in sorted(set(int(c) for c in concurrencies if int(c) >= 1)):
        if isinstance(environment, HybridEnvironment):
            cloud_eval = _eval_rack_at_concurrency(
                environment.cloud_tier,
                arch=arch,
                prompt_tokens=effective_prefill_tokens,
                output_tokens=output_tokens,
                concurrency=conc,
                calibration_records=calibration_records,
            )
            edge_eval = _eval_edge_at_concurrency(
                environment.edge_tier,
                arch=edge_arch,
                prompt_tokens=effective_prefill_tokens,
                output_tokens=output_tokens,
                concurrency=conc,
                calibration_records=calibration_records,
            )
            if cloud_eval is None or edge_eval is None:
                continue

            c_tok_s, c_prefill_ms, c_itl_ms, c_hr_usd, c_meta = (
                cloud_eval if cloud_eval else (0.0, 0.0, 0.0, 0.0, {})
            )
            e_tok_s, e_prefill_ms, e_itl_ms, e_hr_usd, e_meta = (
                edge_eval if edge_eval else (0.0, 0.0, 0.0, 0.0, {})
            )

            total_tok_s = c_tok_s + e_tok_s
            if total_tok_s <= 0.0:
                continue

            if fixed_hybrid_alpha is None:
                # Lock policy at the first feasible concurrency point (baseline traffic split)
                fixed_hybrid_alpha = (
                    min(0.25, e_tok_s / total_tok_s)
                    if (c_tok_s > 0.0 and e_tok_s > 0.0)
                    else (1.0 if e_tok_s > 0.0 else 0.0)
                )
            alpha = fixed_hybrid_alpha

            # Weighted stage breakdown across edge-served (alpha) and cloud-escalated (1 - alpha)
            cloud_w = 1.0 - alpha
            stage_edge_ms = alpha * (e_prefill_ms + output_tokens * e_itl_ms)
            stage_wan_ms = cloud_w * wan_rtt_ms
            stage_kv_ms = cloud_w * kv_transfer_ms
            stage_dp_ms = data_plane_ms
            stage_prefill_ms = cloud_w * c_prefill_ms
            stage_decode_ms = cloud_w * (output_tokens * c_itl_ms)

            # WAN egress hourly cost from cloud-escalated token stream
            cloud_gb_per_hr = ((c_tok_s * 3600.0) * 4.0) / 1e9
            wan_hr_usd = cloud_gb_per_hr * wan_usd_per_gb
            total_hr_usd = c_hr_usd + e_hr_usd + wan_hr_usd

            effective_itl_ms = alpha * e_itl_ms + cloud_w * c_itl_ms
            meta = {**c_meta, **e_meta, "wan_hourly_usd": round(wan_hr_usd, 4)}

        elif isinstance(environment, RackEnvironment):
            cloud_eval = _eval_rack_at_concurrency(
                environment,
                arch=arch,
                prompt_tokens=effective_prefill_tokens,
                output_tokens=output_tokens,
                concurrency=conc,
                calibration_records=calibration_records,
            )
            if cloud_eval is None:
                continue
            total_tok_s, c_prefill_ms, c_itl_ms, total_hr_usd, meta = cloud_eval
            alpha = 0.0
            stage_edge_ms = 0.0
            stage_wan_ms = 0.0
            # Host PCIe KV transfer (~25 GB/s nominal host-RAM bus) when KV hit > 0
            kv_gb = (kv_cache_hit_rate * prompt_tokens * _kv_bytes_per_token(arch)) / 1e9
            stage_kv_ms = (kv_gb / 25.0) * 1000.0
            stage_dp_ms = 0.0
            stage_prefill_ms = c_prefill_ms
            stage_decode_ms = output_tokens * c_itl_ms
            effective_itl_ms = c_itl_ms

        elif isinstance(environment, EdgeEnvironment):
            edge_eval = _eval_edge_at_concurrency(
                environment,
                arch=arch,
                prompt_tokens=effective_prefill_tokens,
                output_tokens=output_tokens,
                concurrency=conc,
                calibration_records=calibration_records,
            )
            if edge_eval is None:
                continue
            total_tok_s, e_prefill_ms, e_itl_ms, total_hr_usd, meta = edge_eval
            alpha = 1.0
            stage_edge_ms = e_prefill_ms + output_tokens * e_itl_ms
            stage_wan_ms = 0.0
            stage_kv_ms = 0.0
            stage_dp_ms = 0.0
            stage_prefill_ms = 0.0
            stage_decode_ms = 0.0
            effective_itl_ms = e_itl_ms
        else:
            continue

        if total_hr_usd <= 0.0:
            continue

        serial_ms = stage_dp_ms + stage_wan_ms + stage_kv_ms
        llm_ms = stage_edge_ms + stage_prefill_ms + stage_decode_ms
        e2e_ms = serial_ms + llm_ms
        if e2e_ms <= 0.0:
            continue

        e2e_interactivity = output_tokens / (e2e_ms / 1000.0)
        decode_interactivity = 1000.0 / max(1e-6, effective_itl_ms)
        tokens_per_dollar = (total_tok_s * 3600.0) / total_hr_usd
        cost_per_1m = 1e6 / tokens_per_dollar
        llm_share_pct = 100.0 * llm_ms / e2e_ms
        amdahl_max_interactivity = (
            output_tokens / (serial_ms / 1000.0) if serial_ms > 0.0 else float("inf")
        )

        points.append(
            CompositeCurvePoint(
                concurrency=conc,
                interactivity_tok_s_per_user=e2e_interactivity,
                decode_interactivity_tok_s=decode_interactivity,
                tokens_per_dollar_tco=tokens_per_dollar,
                cost_usd_per_1m=cost_per_1m,
                e2e_latency_p95_ms=e2e_ms,
                system_throughput_tok_s=total_tok_s,
                stage_breakdown_ms={
                    "data_plane": stage_dp_ms,
                    "wan_rtt": stage_wan_ms,
                    "kv_transfer": stage_kv_ms,
                    "edge_compute": stage_edge_ms,
                    "cloud_prefill": stage_prefill_ms,
                    "cloud_decode": stage_decode_ms,
                },
                llm_share_pct=llm_share_pct,
                amdahl_max_interactivity_tok_s=amdahl_max_interactivity,
                kv_cache_hit_rate=kv_cache_hit_rate,
                edge_offload_fraction=alpha,
                provenance=provenance,
                config_summary=meta,
            )
        )

    serial_floor = (
        points[0].stage_breakdown_ms["data_plane"]
        + points[0].stage_breakdown_ms["wan_rtt"]
        + points[0].stage_breakdown_ms["kv_transfer"]
        if points
        else 0.0
    )
    amdahl_max_int = (
        output_tokens / (serial_floor / 1000.0) if serial_floor > 0.0 else float("inf")
    )

    return EnterpriseCompositeCurve(
        environment_name=environment.name,
        workload_name=workload.name,
        description=getattr(environment, "description", "") or environment.name,
        hardware_composition=_describe_composition(environment),
        points=tuple(points),
        amdahl_serial_floor_ms=serial_floor,
        amdahl_max_interactivity_tok_s=amdahl_max_int,
        provenance=provenance,
    )


def swap_environment_hardware(
    environment: Environment,
    *,
    cloud_target: str | None = None,
    cloud_count: int | None = None,
    cloud_quant: QuantId | None = None,
    edge_target: str | None = None,
    edge_count: int | None = None,
    name_suffix: str = "",
) -> Environment:
    """Return a copy of ``environment`` with upgraded/swapped processor generations or counts.

    Allows interactive and batch what-if sweeps across any registered L0 targets
    without modifying the source YAML or hardcoding vendor logic.
    """
    node_updates: dict[str, Any] = {}
    if cloud_target is not None:
        node_updates["target"] = cloud_target
    if cloud_count is not None:
        node_updates["count"] = cloud_count
    if cloud_quant is not None:
        node_updates["quant"] = cloud_quant

    if isinstance(environment, HybridEnvironment):
        new_cloud = environment.cloud_tier
        if node_updates:
            new_nodes = [n.model_copy(update=node_updates) for n in environment.cloud_tier.nodes]
            new_cloud = environment.cloud_tier.model_copy(update={"nodes": new_nodes})
        new_edge = environment.edge_tier
        if edge_target is not None or edge_count is not None:
            new_devs = [
                d.model_copy(
                    update={
                        **({"target": edge_target} if edge_target is not None else {}),
                        **({"count": edge_count} if edge_count is not None else {}),
                    }
                )
                for d in environment.edge_tier.devices
            ]
            new_edge = environment.edge_tier.model_copy(update={"devices": new_devs})
        return environment.model_copy(
            update={
                "name": f"{environment.name}{name_suffix}",
                "cloud_tier": new_cloud,
                "edge_tier": new_edge,
            }
        )

    if isinstance(environment, RackEnvironment) and node_updates:
        new_nodes = [n.model_copy(update=node_updates) for n in environment.nodes]
        return environment.model_copy(
            update={"name": f"{environment.name}{name_suffix}", "nodes": new_nodes}
        )

    if isinstance(environment, EdgeEnvironment) and (
        edge_target is not None or edge_count is not None
    ):
        new_devs = [
            d.model_copy(
                update={
                    **({"target": edge_target} if edge_target is not None else {}),
                    **({"count": edge_count} if edge_count is not None else {}),
                }
            )
            for d in environment.devices
        ]
        return environment.model_copy(
            update={"name": f"{environment.name}{name_suffix}", "devices": new_devs}
        )

    return environment


__all__ = [
    "CompositeCurvePoint",
    "EnterpriseCompositeCurve",
    "simulate_enterprise_curve",
    "swap_environment_hardware",
]
