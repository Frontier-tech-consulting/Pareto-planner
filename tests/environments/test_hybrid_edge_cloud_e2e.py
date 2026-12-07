"""Integrative end-to-end simulation of an edge → cloud → Modal system (Spec 13, ticket #3).

System under test (the owner's configuration):

  * **Phone**  — Apple A18 Pro, 8 GB unified, MLX/Metal — the on-device small model (SLM).
  * **Laptop** — Apple M4 Pro, 24 GB unified, MLX/Metal — the hosted local draft model.
  * **Cloud**  — Modal, across GPU generations: L4 (Ada), A100-40GB (Ampere), H100 (Hopper),
    B200 (Blackwell) — the server reasoning model.

The test prices the *whole* configuration offline and deterministically with the KV oracle
(``KVBlockSpec`` → blocks → concurrency → tier break-even → cross-tier handoff) and the roofline.
It generates the ``KVBlockSpec`` values and the ``TierBreakEven`` test-cases for each tier and GPU
generation, and asserts the delegation cascade is coherent.

**Modal budget.** The offline simulation spends nothing. A single opt-in live probe is gated behind
``PARETO_MODAL_TESTS=1`` and guarded by :func:`estimated_cost_usd`, which refuses to run if the
planned spend would exceed ``MODAL_BUDGET_USD`` ($2.00). Run the generated table with::

    python tests/test_hybrid_edge_cloud_e2e.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import pytest

from paretoplanner.edge import edge_to_cloud_strategy
from paretoplanner.runtime import (
    USABLE_VRAM_FRACTION,
    KVBlockSpec,
    blocks_per_gpu,
    handoff_break_even,
    kv_footprint_gb,
    max_concurrent_sequences,
    plan_kv,
    tier_break_even,
)
from paretoplanner.simulate import MODEL_ARCH_PRESETS, evaluate_roofline, get_quant_format
from paretoplanner.targets import QuantId, get, get_backend
from paretoplanner.workload import ModelArchSpec

PROMPT_TOKENS = 512
OUTPUT_TOKENS = 128
SEQ_TOKENS = PROMPT_TOKENS + OUTPUT_TOKENS

#: Modal budget for the whole test suite. The live probe must stay under this (owner constraint).
MODAL_BUDGET_USD = 2.00
#: Approximate Modal on-demand rates, USD/hour (vendor_claim, 2026-12-05). Used only by the guard.
MODAL_GPU_USD_PER_HOUR = {
    "L4": 0.80,
    "L40S": 1.95,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
}


def estimated_cost_usd(gpu: str, timeout_s: int, runs: int = 1) -> float:
    """Upper-bound spend for a Modal run: rate * timeout * runs. A guard, not a measurement."""
    if gpu not in MODAL_GPU_USD_PER_HOUR:
        raise KeyError(f"unknown Modal GPU {gpu!r}; known: {sorted(MODAL_GPU_USD_PER_HOUR)}")
    return MODAL_GPU_USD_PER_HOUR[gpu] * (timeout_s / 3600.0) * runs


# ------------------------------------------------------------------------------------------------
# The system: tiers and models
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tier:
    """One memory tier in the cascade, with its own usable fraction and hierarchy."""

    name: str
    target_key: str
    generation: str
    usable_fraction: float  # of total capacity usable for weights + KV (OS/app overhead excluded)
    host_ram_gb: float  # 0 for unified-memory devices (no separate host tier)
    host_ram_gbps: float
    nvme_gb: float
    nvme_gbps: float
    wan_rtt_ms: float
    wan_gbps: float


#: Unified-memory devices share one pool with the OS, so the usable fraction is well below 0.9.
PHONE = Tier(
    "phone", "apple/a18-pro", "Apple A18 Pro (MLX/Metal)", 0.50, 0.0, 0.0, 128.0, 1.0, 40.0, 0.05
)
LAPTOP = Tier(
    "laptop", "apple/m4-pro", "Apple M4 Pro (MLX/Metal)", 0.75, 0.0, 0.0, 512.0, 3.0, 35.0, 0.10
)
#: Host-RAM link (PCIe Gen4/Gen5) and sustained NVMe per generation. NVMe is *not* the host link.
CLOUD_GENERATIONS = (
    Tier(
        "cloud-l4",
        "nvidia/ada-l4",
        "NVIDIA L4 (Ada, sm_89)",
        USABLE_VRAM_FRACTION,
        256.0,
        25.0,
        2000.0,
        3.5,
        0.0,
        0.0,
    ),
    Tier(
        "cloud-a100",
        "nvidia/ampere-a100-40gb",
        "NVIDIA A100-40GB (Ampere, sm_80)",
        USABLE_VRAM_FRACTION,
        512.0,
        25.0,
        4000.0,
        3.5,
        0.0,
        0.0,
    ),
    Tier(
        "cloud-h100",
        "nvidia/hopper-h100-sxm",
        "NVIDIA H100-SXM (Hopper, sm_90)",
        USABLE_VRAM_FRACTION,
        1024.0,
        50.0,
        8000.0,
        7.0,
        0.0,
        0.0,
    ),
    Tier(
        "cloud-b200",
        "nvidia/blackwell-b200",
        "NVIDIA B200 (Blackwell, sm_100)",
        USABLE_VRAM_FRACTION,
        2048.0,
        50.0,
        16000.0,
        7.0,
        0.0,
        0.0,
    ),
)

#: Models: an on-device SLM, an edge draft (same architecture on laptop and cloud), and a server
#: reasoning model. Dims match the published checkpoints.
SLM = ModelArchSpec(
    params_b=0.5, num_layers=24, num_heads=14, num_kv_heads=2, head_dim=64, kv_bits=8
)
DRAFT = MODEL_ARCH_PRESETS["meta-llama/Llama-3.1-8B-Instruct"]
REASON = MODEL_ARCH_PRESETS["meta-llama/Llama-3.1-70B-Instruct"]

MODELS = {"SLM-0.5B": SLM, "DRAFT-8B": DRAFT, "REASON-70B": REASON}
#: Weight formats chosen per tier (a 70B fp16 would never fit a 24 GB card).
QUANTS = {"SLM-0.5B": QuantId.FP16, "DRAFT-8B": QuantId.FP8_E4M3, "REASON-70B": QuantId.FP8_E4M3}
#: KV-cache precision per model: the on-device and server models use fp8 KV; the draft uses fp16.
KV_BITS = {"SLM-0.5B": 8, "DRAFT-8B": 16, "REASON-70B": 8}
BACKEND = get_backend("vllm")


def weights_gb(arch: ModelArchSpec, quant: QuantId) -> float:
    return arch.params_b * get_quant_format(quant).bytes_per_weight


def kv_spec(name: str, *, block_size: int = 16) -> KVBlockSpec:
    arch = MODELS[name]
    return KVBlockSpec(
        num_layers=arch.num_layers,
        num_kv_heads=arch.num_kv_heads,
        head_dim=arch.head_dim,
        kv_bits=KV_BITS[name],
        block_size=block_size,
    )


def prefill_tok_s(tier: Tier, model: str) -> float | None:
    """The roofline's per-device prefill rate for ``model`` on ``tier`` (None if infeasible)."""
    target = get(tier.target_key)
    arch = MODELS[model]
    res = evaluate_roofline(
        target=target,
        backend=BACKEND,
        arch=arch,
        quant=QUANTS[model],
        prompt_tokens=PROMPT_TOKENS,
        output_tokens=OUTPUT_TOKENS,
        batch=1,
    )
    return res.prefill_tok_s_per_device if res.feasible else None


# ------------------------------------------------------------------------------------------------
# Generated values: KVBlockSpec per model, residency per tier
# ------------------------------------------------------------------------------------------------


def test_generated_kv_block_specs_are_exact():
    """The generated KVBlockSpec values (hand-arithmetic: 2*L*H_kv*d_head*(kv_bits/8)*block)."""
    generated = {
        "SLM-0.5B": (6144, 98304),  # 2*24*2*64*1, *16
        "DRAFT-8B": (131072, 2097152),  # 2*32*8*128*2, *16
        "REASON-70B": (163840, 2621440),  # 2*80*8*128*1, *16
    }
    for name, (per_token, per_block) in generated.items():
        spec = kv_spec(name)
        assert spec.kv_bytes_per_token == per_token, name
        assert spec.bytes_per_block == per_block, name


def test_phone_slm_fits_and_admits_many_sequences():
    """0.5B fp16 (1 GB) on an 8 GB phone at 0.5 usable -> a wide KV budget and many sequences."""
    tier = PHONE
    target = get(tier.target_key)
    spec = kv_spec("SLM-0.5B")
    blocks, reason = blocks_per_gpu(
        spec,
        target.mem_capacity_gb,
        weights_gb(SLM, QUANTS["SLM-0.5B"]),
        usable_vram_fraction=tier.usable_fraction,
    )
    assert reason == "fits_in_vram"
    admitted = max_concurrent_sequences(blocks, SEQ_TOKENS, block_size=spec.block_size)
    # (0.5*8 - 1) GB = 3 GB / 98304 B = 30517 blocks; / 40 blocks-per-seq = 762.
    assert blocks == 30517
    assert admitted == 762


def test_laptop_draft_fits_but_is_tighter_than_the_phone_budget():
    tier = LAPTOP
    target = get(tier.target_key)
    spec = kv_spec("DRAFT-8B")
    blocks, reason = blocks_per_gpu(
        spec,
        target.mem_capacity_gb,
        weights_gb(DRAFT, QUANTS["DRAFT-8B"]),
        usable_vram_fraction=tier.usable_fraction,
    )
    assert reason == "fits_in_vram"
    # Hand calc: (0.75*24 - 8) GB = 10 GB / 2097152 B = 4768 blocks; / 40 blocks-per-seq = 119.
    admitted = max_concurrent_sequences(blocks, SEQ_TOKENS, block_size=spec.block_size)
    assert blocks == 4768
    assert admitted == 119
    # The laptop budget is tighter than the phone's (119 vs 762 sequences).
    assert admitted < 762


def test_reason_model_feasibility_across_gpu_generations():
    """A 70B fp8 (70.6 GB) cannot fit Ada/Ampere; it needs Hopper and above."""
    spec = kv_spec("REASON-70B")
    w = weights_gb(REASON, QUANTS["REASON-70B"])
    feasible = {}
    for tier in CLOUD_GENERATIONS:
        target = get(tier.target_key)
        blocks, reason = blocks_per_gpu(
            spec, target.mem_capacity_gb, w, usable_vram_fraction=USABLE_VRAM_FRACTION
        )
        feasible[tier.name] = (blocks, reason)
    assert feasible["cloud-l4"] == (0, "vram_oom")
    assert feasible["cloud-a100"] == (0, "vram_oom")
    assert feasible["cloud-h100"][1] == "fits_in_vram"
    assert feasible["cloud-b200"][1] == "fits_in_vram"
    # More VRAM admits more concurrent reasoning sequences.
    assert feasible["cloud-b200"][0] > feasible["cloud-h100"][0]


# ------------------------------------------------------------------------------------------------
# TierBreakEven test-cases per generation
# ------------------------------------------------------------------------------------------------


def test_tier_break_even_per_generation():
    """Host RAM always pays; NVMe's verdict flips with the generation's prefill rate.

    A fast prefill makes recomputation cheap, so spilling to NVMe stops paying: on Ada/Ampere (slow
    prefill) NVMe is worth it, on Hopper/Blackwell (fast prefill) it is not. The per-block break-even
    bandwidth rises with the prefill rate.
    """
    spec = kv_spec("DRAFT-8B")
    verdicts = {}
    for tier in CLOUD_GENERATIONS:
        rate = prefill_tok_s(tier, "DRAFT-8B")
        assert rate is not None  # the 8B draft fits every listed generation
        ram = tier_break_even(spec, "host-ram", tier.host_ram_gb, tier.host_ram_gbps, rate)
        nvme = tier_break_even(spec, "nvme", tier.nvme_gb, tier.nvme_gbps, rate)
        verdicts[tier.name] = (ram, nvme, rate)

    for ram, _, _ in verdicts.values():
        assert ram.reason == "worth_spilling"  # host RAM always pays
    # Slow prefill (Ada/Ampere) -> NVMe pays; fast prefill (Hopper/Blackwell) -> recompute is cheaper.
    assert verdicts["cloud-l4"][1].reason == "worth_spilling"
    assert verdicts["cloud-a100"][1].reason == "worth_spilling"
    assert verdicts["cloud-h100"][1].reason == "not_worth_spilling"
    assert verdicts["cloud-b200"][1].reason == "not_worth_spilling"
    # A faster GPU prefills faster, so the break-even bandwidth threshold is higher.
    assert verdicts["cloud-b200"][0].break_even_gbps > verdicts["cloud-l4"][0].break_even_gbps


def test_phone_tier_verdicts_use_the_phone_prefill_rate():
    """On the phone, slow prefill makes even flash spilling look attractive."""
    spec = kv_spec("SLM-0.5B")
    rate = prefill_tok_s(PHONE, "SLM-0.5B")
    assert rate is not None
    nvme = tier_break_even(spec, "nvme", PHONE.nvme_gb, PHONE.nvme_gbps, rate)
    assert nvme.reason == "worth_spilling"  # mobile prefill is slow enough that flash transfer pays


# ------------------------------------------------------------------------------------------------
# The delegation cascade: cross-tier handoff
# ------------------------------------------------------------------------------------------------


def test_handoff_rejects_cross_architecture_escalation():
    """Phone SLM (24L/2kv/64) -> cloud 70B reasoning (80L/8kv/128) is not portable KV: recompute."""
    verdict = handoff_break_even(
        kv_spec("SLM-0.5B"),
        kv_spec("REASON-70B"),
        SEQ_TOKENS,
        wan_transfer_gbps=PHONE.wan_gbps,
        server_prefill_tok_s=8000.0,
    )
    assert verdict.reason == "incompatible_kv_geometry"
    assert verdict.worth_handoff is False


def test_handoff_same_model_flips_on_wan_bandwidth():
    """Laptop draft and cloud both run Llama-3.1-8B: the KV geometry matches, so reuse is legal.

    At a 0.10 GB/s mobile uplink the transfer (5.37 s for a 640-token prefix) loses to the server's
    recompute; at a 5 GB/s datacentre link it wins.
    """
    slow = handoff_break_even(
        kv_spec("DRAFT-8B"),
        kv_spec("DRAFT-8B"),
        SEQ_TOKENS,
        wan_transfer_gbps=LAPTOP.wan_gbps,
        server_prefill_tok_s=8000.0,
    )
    fast = handoff_break_even(
        kv_spec("DRAFT-8B"),
        kv_spec("DRAFT-8B"),
        SEQ_TOKENS,
        wan_transfer_gbps=5.0,
        server_prefill_tok_s=8000.0,
    )
    assert slow.reason == "not_worth_spilling"
    assert fast.reason == "worth_spilling"
    assert slow.worth_handoff is False and fast.worth_handoff is True
    # 640 tokens / 16 = 40 blocks * 2097152 B = 0.0839 GB; /0.1 GB/s = 838 ms; /5 GB/s = 16.8 ms.
    assert slow.transfer_ms == pytest.approx(838.86, rel=1e-3)
    assert fast.transfer_ms == pytest.approx(16.78, rel=1e-2)


def test_edge_to_cloud_blended_frontier_prices_the_cascade():
    """The blended latency/cost frontier of routing a fraction of work to the phone."""
    phone_step = 9.0  # ms/step on the phone SLM (modelled)
    cloud_step = 1.8  # ms/step on the fused L4 pool (from the L4 probe)
    frontier = edge_to_cloud_strategy(
        phone_step,
        cloud_step,
        cloud_usd_per_1m_tokens=0.20,
        edge_device="apple/a18-pro",
        cloud_device="nvidia/ada-l4",
        network_rtt_ms=PHONE.wan_rtt_ms,
        edge_usd_per_1m_tokens=0.0,
        provenance="modelled",
    )
    assert len(frontier) == 5
    assert frontier[0].edge_fraction == 0.0 and frontier[-1].edge_fraction == 1.0
    # Full cloud is the most expensive and (here) the lowest blended latency; full edge the cheapest.
    assert frontier[-1].blended_usd_per_1m_tokens == 0.0
    assert frontier[0].cloud_cost_savings_pct == 0.0
    assert frontier[-1].cloud_cost_savings_pct == 100.0


def test_full_cascade_plan_is_coherent():
    """One plan_kv call per tier, with the tiers' own break-even verdicts, is self-consistent."""
    for tier in (PHONE, LAPTOP, *CLOUD_GENERATIONS):
        model = "SLM-0.5B" if tier is PHONE else "DRAFT-8B"
        rate = prefill_tok_s(tier, model)
        if rate is None:
            continue
        spec = kv_spec(model)
        target = get(tier.target_key)
        plan = plan_kv(
            spec,
            vram_capacity_gb=target.mem_capacity_gb,
            weights_gb=weights_gb(MODELS[model], QUANTS[model]),
            seq_len=SEQ_TOKENS,
            batch=1,
            tiers=(("nvme", tier.nvme_gb, tier.nvme_gbps),),
            prefill_tok_s=rate,
            usable_vram_fraction=tier.usable_fraction,
        )
        assert plan.feasibility == "fits_in_vram"
        assert plan.max_concurrent_sequences >= 1
        assert plan.kv_footprint_gb > 0
        assert len(plan.tiers) == 1


# ------------------------------------------------------------------------------------------------
# Modal budget guard + opt-in live probe
# ------------------------------------------------------------------------------------------------


def test_modal_budget_guard_keeps_the_live_plan_under_two_dollars():
    """The planned live runs (L4 + A100-40GB, 300 s each) must stay under the $2 budget."""
    planned = [("L4", 300), ("A100-40GB", 300)]
    total = sum(estimated_cost_usd(gpu, timeout_s) for gpu, timeout_s in planned)
    assert total < MODAL_BUDGET_USD
    # A single H100 run is already ~$0.33 for 5 minutes — still under, but a full-hour run is not.
    assert estimated_cost_usd("H100", 300) < MODAL_BUDGET_USD
    assert estimated_cost_usd("H100", 3600) > MODAL_BUDGET_USD


@pytest.mark.skipif(
    os.environ.get("PARETO_MODAL_TESTS") != "1",
    reason="opt-in: set PARETO_MODAL_TESTS=1 to spend Modal budget (guarded < $2)",
)
def test_modal_live_probe_is_budget_guarded():
    """Runs the existing L4 fused-vs-eager probe once, after checking the budget."""
    pytest.importorskip("modal")
    from paretoplanner.infra import JobSpec, ModalExecutionPlane

    gpu, timeout_s = "L4", 300
    assert estimated_cost_usd(gpu, timeout_s) < MODAL_BUDGET_USD
    plane = ModalExecutionPlane(
        "tools/probe_l4_fused_modal.py", "benchmark_l4_fused", gpu=gpu, timeout_s=timeout_s
    )
    result = plane.execute(JobSpec("tools/probe_l4_fused_modal.py", "benchmark_l4_fused"))
    assert result["measured"] is True
    assert result["returncode"] == 0, result.get("stderr", "")[-800:]


# ------------------------------------------------------------------------------------------------
# Generated table (run: python tests/test_hybrid_edge_cloud_e2e.py)
# ------------------------------------------------------------------------------------------------


def generated_report() -> str:
    """The generated KVBlockSpec + TierBreakEven table for the system, as markdown."""
    lines = [
        "| Tier | Model | kv_bytes/token | bytes/block | blocks | max seqs | nvme verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for tier in (PHONE, LAPTOP, *CLOUD_GENERATIONS):
        model = "SLM-0.5B" if tier is PHONE else "DRAFT-8B"
        spec = kv_spec(model)
        target = get(tier.target_key)
        rate = prefill_tok_s(tier, model)
        blocks, reason = blocks_per_gpu(
            spec,
            target.mem_capacity_gb,
            weights_gb(MODELS[model], QUANTS[model]),
            usable_vram_fraction=tier.usable_fraction,
        )
        seqs = (
            max_concurrent_sequences(blocks, SEQ_TOKENS, block_size=spec.block_size)
            if blocks
            else 0
        )
        verdict = (
            tier_break_even(spec, "nvme", tier.nvme_gb, tier.nvme_gbps, rate).reason
            if rate is not None
            else "infeasible"
        )
        lines.append(
            f"| {tier.generation} | {model} | {spec.kv_bytes_per_token} | {spec.bytes_per_block} "
            f"| {blocks} ({reason}) | {seqs} | {verdict} |"
        )
    lines.append("")
    lines.append(
        f"Modal budget: ${MODAL_BUDGET_USD:.2f}; planned live run "
        f"${sum(estimated_cost_usd(g, t) for g, t in [('L4', 300), ('A100-40GB', 300)]):.4f}."
    )
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - developer convenience
    print(generated_report())
    print()
    print(
        "REASON-70B footprint (block-aligned):",
        kv_footprint_gb(kv_spec("REASON-70B"), SEQ_TOKENS, 1),
    )
