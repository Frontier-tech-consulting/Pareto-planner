"""Stage-level greedy Prefill/Decode partitioner (Review Finding #14).

Explicitly scoped to **stage-level prefill/decode placement** (compute-bound
Prefill pool vs memory-bound Decode pool) across heterogeneous nodes in a
``RackEnvironment``. Explicitly documented as **greedy, not globally optimal**
(a convex multi-stage solver is v0.2 roadmap).

Unpriced targets (``street_usd is None``) are ranked by raw bandwidth instead of
crashing on bandwidth-per-dollar division.
"""

from __future__ import annotations

from dataclasses import dataclass

from paretoplanner.environments import RackEnvironment
from paretoplanner.simulate.efficiencies import stage_efficiencies
from paretoplanner.simulate.roofline import RooflineResult, evaluate_roofline
from paretoplanner.targets import QuantId, get, get_backend, resolve
from paretoplanner.workload import ModelArchSpec


class InfeasiblePartitionError(ValueError):
    """Raised when no node in the environment can satisfy prefill or decode."""


@dataclass(frozen=True)
class StagePlacement:
    stage: str
    target_key: str
    backend_key: str
    quant_id: QuantId
    tp_degree: int
    rationale: str


@dataclass(frozen=True)
class PartitionPlan:
    prefill: StagePlacement
    decode: StagePlacement
    prefill_roofline: RooflineResult
    decode_roofline: RooflineResult
    is_disaggregated: bool
    note: str = "greedy stage-level P/D placement (v0.1); inter-stage KV transfer cost is v0.2"


def partition_prefill_decode(
    *,
    arch: ModelArchSpec,
    env: RackEnvironment,
    prompt_tokens: int,
    output_tokens: int,
    batch: int = 1,
) -> PartitionPlan:
    """Greedily place Prefill (fastest TTFT) and Decode (best tok/s or BW/$) on rack nodes."""
    candidates: list[tuple[StagePlacement, RooflineResult, float, float]] = []

    for node in env.nodes:
        target = get(node.target)
        backend = get_backend(node.engine)
        quant = node.quant or QuantId.FP16
        verdict = resolve(target, backend, quant)
        if not verdict.compatible:
            continue
        # Same seam as the engine: the registry prices prefill and decode, and its backend basis
        # reproduces the pre-registry defaults exactly.
        eff = stage_efficiencies(target, backend, quant=quant)
        res = evaluate_roofline(
            target=target,
            backend=backend,
            arch=arch,
            quant=quant,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            batch=batch,
            tp_degree=node.tp_degree,
            prefill_efficiency=eff.prefill_efficiency,
            decode_efficiency=eff.decode_efficiency,
        )
        if not res.feasible or res.prefill_ms is None or res.decode_tok_s_per_device is None:
            continue
        # Score decode by bandwidth-per-dollar when priced, else raw decode tok/s.
        bw_score = (
            target.mem_bandwidth_gbs / target.street_usd
            if (target.street_usd is not None and target.street_usd > 0)
            else target.mem_bandwidth_gbs / 10000.0
        )
        placement = StagePlacement(
            stage="candidate",
            target_key=target.key,
            backend_key=backend.key,
            quant_id=quant,
            tp_degree=node.tp_degree,
            rationale="",
        )
        candidates.append((placement, res, res.prefill_ms, bw_score))

    if not candidates:
        raise InfeasiblePartitionError(
            f"no feasible node in rack {env.name!r} can fit this workload"
        )

    # Prefill -> lowest prefill_ms (compute-bound winner).
    best_p_place, best_p_res, _, _ = min(candidates, key=lambda c: c[2])
    # Decode -> highest bandwidth-per-dollar (memory-bound winner).
    best_d_place, best_d_res, _, _ = max(candidates, key=lambda c: c[3])

    prefill_placement = StagePlacement(
        stage="prefill",
        target_key=best_p_place.target_key,
        backend_key=best_p_place.backend_key,
        quant_id=best_p_place.quant_id,
        tp_degree=best_p_place.tp_degree,
        rationale=f"fastest prefill ({best_p_res.prefill_ms:.2f} ms)",
    )
    decode_placement = StagePlacement(
        stage="decode",
        target_key=best_d_place.target_key,
        backend_key=best_d_place.backend_key,
        quant_id=best_d_place.quant_id,
        tp_degree=best_d_place.tp_degree,
        rationale=(
            f"highest bandwidth efficiency ({best_d_res.decode_tok_s_per_device:.1f} tok/s/dev)"
        ),
    )

    return PartitionPlan(
        prefill=prefill_placement,
        decode=decode_placement,
        prefill_roofline=best_p_res,
        decode_roofline=best_d_res,
        is_disaggregated=prefill_placement.target_key != decode_placement.target_key,
    )


__all__ = [
    "InfeasiblePartitionError",
    "PartitionPlan",
    "StagePlacement",
    "partition_prefill_decode",
]
