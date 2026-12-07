"""Unit tests for the KV oracle (ticket S2.1, gates G-kv-arithmetic / -feasibility / -break-even / -handoff).

Every expected value is an independent hand calculation, never a value produced by the code under test
(ticket #6: "No test asserts a value produced by the code under test without an independent hand calc").
"""

from __future__ import annotations

import pytest

from paretoplanner.runtime import (
    KVBlockSpec,
    blocks_per_gpu,
    handoff_break_even,
    kv_footprint_gb,
    max_concurrent_sequences,
    plan_kv,
    tier_break_even,
)

pytestmark = pytest.mark.unit

# The ticket's canonical shape: 32 layers, 8 KV heads, head_dim 128, fp16, block 16.
SPEC = KVBlockSpec(num_layers=32, num_kv_heads=8, head_dim=128, kv_bits=16, block_size=16)


# --- G-kv-arithmetic ---------------------------------------------------------------


def test_kv_block_bytes_hand_arithmetic():
    """2 * 32 * 8 * 128 * (16/8) = 131072 B/token; * 16 = 2097152 B/block. Exact integers."""
    assert SPEC.kv_bytes_per_token == 131_072
    assert SPEC.bytes_per_block == 2_097_152
    assert SPEC.gb_per_block == pytest.approx(0.002097152)


def test_kv_bytes_per_token_matches_model_arch():
    """The oracle's per-token bytes equal ModelArchSpec.kv_bytes_per_token for the same shape."""
    from paretoplanner.workload import ModelArchSpec

    arch = ModelArchSpec(
        params_b=7.0, num_layers=32, num_heads=32, num_kv_heads=8, head_dim=128, kv_bits=16
    )
    assert KVBlockSpec.from_arch(arch).kv_bytes_per_token == int(arch.kv_bytes_per_token)


def test_kv_footprint_gb_aligned_and_unaligned():
    # 4096 tokens / 16 = 256 full blocks * 0.002097152 GB = 0.536870912 GB.
    assert kv_footprint_gb(SPEC, 4096, 1) == pytest.approx(0.536870912)
    # 4100 tokens -> ceil(4100/16) = 257 blocks (allocator reserves the partial block).
    assert kv_footprint_gb(SPEC, 4100, 1) == pytest.approx(257 * 0.002097152)
    # Unaligned = raw tokens: 4100 * 131072 / 1e9.
    assert kv_footprint_gb(SPEC, 4100, 1, paged_block_aligned=False) == pytest.approx(
        4100 * 131_072 / 1e9
    )


def test_kv_bits_halving_doubles_capacity():
    fp16 = KVBlockSpec(num_layers=32, num_kv_heads=8, head_dim=128, kv_bits=16, block_size=16)
    fp8 = KVBlockSpec(num_layers=32, num_kv_heads=8, head_dim=128, kv_bits=8, block_size=16)
    assert fp16.kv_bytes_per_token == 2 * fp8.kv_bytes_per_token
    assert fp16.bytes_per_block == 2 * fp8.bytes_per_block


def test_kv_block_spec_rejects_bad_geometry():
    with pytest.raises(ValueError):
        KVBlockSpec(num_layers=0, num_kv_heads=8, head_dim=128)
    with pytest.raises(ValueError):
        KVBlockSpec(num_layers=32, num_kv_heads=8, head_dim=128, kv_bits=12)  # not a multiple of 8


# --- G-kv-feasibility --------------------------------------------------------------


def test_blocks_per_gpu_hand_arithmetic():
    """(0.9 * 24 - 16) GB / 2 097 152 B = 2670 blocks; 2670 // 256 = 10 sequences at 4k."""
    blocks, reason = blocks_per_gpu(SPEC, vram_capacity_gb=24.0, weights_gb=16.0)
    assert (blocks, reason) == (2670, "fits_in_vram")
    assert max_concurrent_sequences(blocks, 4096, block_size=16) == 10


def test_blocks_per_gpu_vram_oom():
    # 24 GB card, 30 GB of weights -> no room for even one block.
    blocks, reason = blocks_per_gpu(SPEC, vram_capacity_gb=24.0, weights_gb=30.0)
    assert blocks == 0
    assert reason == "vram_oom"


def test_max_concurrent_sequences_uses_active_blocks():
    # 2670 blocks, 4100-token sequences -> ceil(4100/16) = 257 active blocks each -> 10 sequences.
    assert max_concurrent_sequences(2670, 4100, block_size=16) == 2670 // 257 == 10
    assert max_concurrent_sequences(0, 4096) == 0


# --- G-kv-break-even ---------------------------------------------------------------


def test_tier_break_even_flips_by_bandwidth():
    # RAM at 25 GB/s: 0.0839 ms/block < 0.4 ms of saved prefill -> worth spilling.
    ram = tier_break_even(SPEC, "host-ram", 64.0, 25.0, 40_000.0)
    assert ram.worth_spilling is True
    assert ram.reason == "worth_spilling"
    assert ram.transfer_ms_per_block == pytest.approx(0.08388608, rel=1e-6)
    assert ram.prefill_saved_ms_per_block == pytest.approx(0.4)
    # NVMe at 3.5 GB/s: 0.599 ms/block > 0.4 ms -> recompute instead.
    nvme = tier_break_even(SPEC, "nvme", 1000.0, 3.5, 40_000.0)
    assert nvme.worth_spilling is False
    assert nvme.reason == "not_worth_spilling"
    assert nvme.net_savings_ms_per_block < 0
    # The verdict flips on bandwidth alone.
    assert ram.break_even_gbps == pytest.approx(0.002097152 * 1000 / 0.4)
    assert ram.break_even_gbps < 25.0 < nvme.break_even_gbps * 10


def test_tier_break_even_rejects_sub_block_tier():
    # 0.001 GB holds floor(0.001e9 / 2097152) = 0 blocks.
    verdict = tier_break_even(SPEC, "tiny", 0.001, 25.0, 40_000.0)
    assert verdict.tier_capacity_blocks == 0
    assert verdict.worth_spilling is False
    assert verdict.reason == "tier_smaller_than_one_block"


def test_tier_break_even_safety_margin_can_flip_verdict():
    # A marginal tier (break-even 5.24 GB/s) at 5.5 GB/s is worth it without margin, not with 1.15x.
    lean = tier_break_even(SPEC, "t", 64.0, 5.5, 40_000.0, safety_margin=1.0)
    safe = tier_break_even(SPEC, "t", 64.0, 5.5, 40_000.0, safety_margin=1.15)
    assert lean.worth_spilling is True
    assert safe.worth_spilling is False


def test_tier_break_even_validates_inputs():
    with pytest.raises(ValueError):
        tier_break_even(SPEC, "t", 64.0, 0.0, 40_000.0)
    with pytest.raises(ValueError):
        tier_break_even(SPEC, "t", 64.0, 25.0, 0.0)
    with pytest.raises(ValueError):
        tier_break_even(SPEC, "t", 64.0, 25.0, 40_000.0, safety_margin=0.9)


# --- G-kv-handoff (cross-model delegation) -----------------------------------------


def test_handoff_break_even_flips_on_wan_bandwidth():
    # Same geometry -> legal. 4096-token prefix = 256 blocks = 0.5369 GB; server prefill saves 2048 ms.
    fast = handoff_break_even(SPEC, SPEC, 4096, wan_transfer_gbps=1.0, server_prefill_tok_s=2000.0)
    assert fast.reason == "worth_spilling"
    assert fast.worth_handoff is True
    assert fast.link_name == "wan-edge-to-server"
    assert fast.server_prefill_saved_ms == pytest.approx(2048.0)
    assert fast.handoff_state_gb == pytest.approx(256 * 0.002097152)
    # A 10x slower WAN makes the transfer (5369 ms) exceed the saved prefill (2048 ms).
    slow = handoff_break_even(SPEC, SPEC, 4096, wan_transfer_gbps=0.1, server_prefill_tok_s=2000.0)
    assert slow.reason == "not_worth_spilling"
    assert slow.worth_handoff is False


def test_handoff_rejects_incompatible_kv_geometry():
    other = KVBlockSpec(num_layers=64, num_kv_heads=8, head_dim=128, kv_bits=16, block_size=16)
    verdict = handoff_break_even(
        SPEC, other, 4096, wan_transfer_gbps=1.0, server_prefill_tok_s=2000.0
    )
    assert verdict.reason == "incompatible_kv_geometry"
    assert verdict.worth_handoff is False
    # Same geometry but a different kv_bits is also incompatible (block reuse is numerically invalid).
    fp8 = KVBlockSpec(num_layers=32, num_kv_heads=8, head_dim=128, kv_bits=8, block_size=16)
    assert handoff_break_even(SPEC, fp8, 4096, 1.0, 2000.0).reason == "incompatible_kv_geometry"


def test_handoff_validates_inputs_and_labels_provenance():
    with pytest.raises(ValueError):
        handoff_break_even(SPEC, SPEC, 4096, 1.0, 2000.0, safety_margin=0.9)
    with pytest.raises(ValueError):
        handoff_break_even(SPEC, SPEC, -1, 1.0, 2000.0)
    measured = handoff_break_even(SPEC, SPEC, 4096, 1.0, 2000.0, provenance="measured")
    assert measured.provenance == "measured"


# --- plan_kv convenience -----------------------------------------------------------


def test_plan_kv_assembles_the_full_answer():
    plan = plan_kv(
        SPEC,
        vram_capacity_gb=24.0,
        weights_gb=16.0,
        seq_len=4096,
        batch=1,
        tiers=(("host-ram", 64.0, 25.0), ("nvme", 1000.0, 3.5)),
        prefill_tok_s=40_000.0,
    )
    assert plan.feasibility == "fits_in_vram"
    assert plan.blocks_per_gpu == 2670
    assert plan.max_concurrent_sequences == 10
    assert plan.kv_footprint_gb == pytest.approx(0.536870912)
    verdicts = {t.tier_name: t for t in plan.tiers}
    assert verdicts["host-ram"].reason == "worth_spilling"
    assert verdicts["nvme"].reason == "not_worth_spilling"
    assert plan.provenance == "modelled"  # the default trust tier


def test_plan_kv_propagates_provenance_and_validates_inputs():
    plan = plan_kv(
        SPEC,
        vram_capacity_gb=24.0,
        weights_gb=16.0,
        seq_len=4096,
        tiers=(("host-ram", 64.0, 25.0),),
        prefill_tok_s=40_000.0,
        provenance="vendor_claim",
    )
    assert plan.provenance == "vendor_claim"
    assert plan.tiers[0].provenance == "vendor_claim"
    # Negative or impossible inputs fail closed instead of returning a misleading value.
    with pytest.raises(ValueError):
        blocks_per_gpu(SPEC, vram_capacity_gb=0.0, weights_gb=0.0)
    with pytest.raises(ValueError):
        blocks_per_gpu(SPEC, vram_capacity_gb=24.0, weights_gb=-1.0)
    with pytest.raises(ValueError):
        tier_break_even(SPEC, "t", -1.0, 25.0, 40_000.0)
    with pytest.raises(ValueError):
        max_concurrent_sequences(10, -1)
