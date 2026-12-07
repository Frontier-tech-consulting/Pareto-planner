"""End-to-end: the KV oracle and the roofline simulator agree on feasibility.

This is the "module use in the framework" check (Spec 13 §12): the oracle's block-level answer must be
consistent with the roofline's byte-level answer for the same (arch, target, workload), and both must
reject the same impossible configuration.
"""

from __future__ import annotations

from paretoplanner.runtime import KVBlockSpec, blocks_per_gpu, max_concurrent_sequences, plan_kv
from paretoplanner.simulate import MODEL_ARCH_PRESETS, evaluate_roofline, get_quant_format
from paretoplanner.targets import QuantId, get, get_backend

PROMPT_TOKENS = 512
OUTPUT_TOKENS = 128
SEQ_TOKENS = PROMPT_TOKENS + OUTPUT_TOKENS


def _weights_gb(arch, quant: QuantId) -> float:
    return arch.params_b * get_quant_format(quant).bytes_per_weight


def test_oracle_and_roofline_agree_on_a_feasible_configuration():
    target = get("nvidia/ada-l4")  # 24 GB
    backend = get_backend("vllm")
    arch = MODEL_ARCH_PRESETS["Qwen/Qwen2.5-7B"]
    quant = QuantId.FP8_E4M3

    spec = KVBlockSpec.from_arch(arch)
    blocks, reason = blocks_per_gpu(spec, target.mem_capacity_gb, _weights_gb(arch, quant))
    assert reason == "fits_in_vram"
    assert blocks > 0

    admitted = max_concurrent_sequences(blocks, SEQ_TOKENS, block_size=spec.block_size)
    assert admitted >= 1
    # The oracle never admits more sequences than its own block pool can hold.
    assert admitted * spec.blocks_for(SEQ_TOKENS) <= blocks

    # The roofline, run at the oracle's admission ceiling, agrees it is feasible.
    result = evaluate_roofline(
        target=target,
        backend=backend,
        arch=arch,
        quant=quant,
        prompt_tokens=PROMPT_TOKENS,
        output_tokens=OUTPUT_TOKENS,
        batch=admitted,
    )
    assert result.feasible is True
    assert result.bound in ("memory", "compute")


def test_oracle_and_roofline_reject_the_same_vram_oom():
    target = get("nvidia/ada-l4")  # 24 GB; has roofline datasheet numbers
    backend = get_backend("vllm")
    arch = MODEL_ARCH_PRESETS["meta-llama/Llama-3.1-70B-Instruct"]
    quant = QuantId.FP16  # 70B fp16 weights = 140 GB > 24 GB card

    spec = KVBlockSpec.from_arch(arch)
    blocks, reason = blocks_per_gpu(spec, target.mem_capacity_gb, _weights_gb(arch, quant))
    assert (blocks, reason) == (0, "vram_oom")

    result = evaluate_roofline(
        target=target,
        backend=backend,
        arch=arch,
        quant=quant,
        prompt_tokens=PROMPT_TOKENS,
        output_tokens=OUTPUT_TOKENS,
        batch=1,
    )
    assert result.feasible is False
    assert "vram_oom" in result.infeasible_reason


def test_plan_kv_returns_a_tier_verdict_per_tier_for_a_real_target():
    target = get("nvidia/hopper-h100-sxm")  # 80 GB HBM
    arch = MODEL_ARCH_PRESETS["meta-llama/Llama-3.1-8B-Instruct"]
    quant = QuantId.FP8_E4M3
    spec = KVBlockSpec.from_arch(arch)

    plan = plan_kv(
        spec,
        vram_capacity_gb=target.mem_capacity_gb,
        weights_gb=_weights_gb(arch, quant),
        seq_len=SEQ_TOKENS,
        batch=1,
        tiers=(("host-ram", 256.0, 25.0), ("nvme", 2000.0, 3.5)),
        prefill_tok_s=40_000.0,
    )
    assert plan.feasibility == "fits_in_vram"
    assert plan.max_concurrent_sequences >= 1
    reasons = {t.tier_name: t.reason for t in plan.tiers}
    # Host RAM is fast enough to beat recompute; NVMe is not (same arithmetic as the unit test).
    assert reasons == {"host-ram": "worth_spilling", "nvme": "not_worth_spilling"}
