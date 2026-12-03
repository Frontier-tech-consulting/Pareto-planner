"""Tests for T2: roofline simulator (G-roofline, G-sim, calibration, P/D partition)."""

from __future__ import annotations

from pathlib import Path

import pytest

from paretoplanner.environments import load_environment
from paretoplanner.evidence import (
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    Metrics,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
    record_to_json,
)
from paretoplanner.simulate import (
    CALIBRATED_UNCERTAINTY_PCT,
    DEFAULT_UNCERTAINTY_PCT,
    MODEL_ARCH_PRESETS,
    calibrate_efficiencies,
    evaluate_roofline,
    get_quant_format,
    partition_prefill_decode,
    simulate,
)
from paretoplanner.targets import QuantId, get, get_backend
from paretoplanner.workload import ModelArchSpec, WorkloadSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_nvfp4_microscaling_physics_and_uncited_unscored_bucket():
    fp8 = get_quant_format(QuantId.FP8_E4M3)
    nvfp4 = get_quant_format(QuantId.NVFP4)
    assert nvfp4.bits_per_weight == pytest.approx(4.5)
    assert nvfp4.group_size == 16
    # Weight-read speedup over FP8 is capped at 8 / 4.5 = 1.778x, not 2.0x.
    assert fp8.bytes_per_weight / nvfp4.bytes_per_weight == pytest.approx(8.0 / 4.5)

    # Uncited Qualcomm formats stay None (explicit unscored bucket, never fabricated).
    assert get_quant_format(QuantId.QNN_W8A8).quality_retention is None
    assert get_quant_format(QuantId.QNN_W4A16).quality_retention is None


def test_g_roofline_hand_arithmetic_and_batch_memory_to_compute_flip():
    """Closes BLOCKER #1: batch enters BOTH decode bytes & compute, flipping bound."""
    target = get("nvidia/hopper-h100-sxm")
    backend = get_backend("vllm")
    arch = MODEL_ARCH_PRESETS["Qwen/Qwen2.5-7B"]

    # Hand-arithmetic check at batch=1 (memory-bound):
    res_b1 = evaluate_roofline(
        target=target,
        backend=backend,
        arch=arch,
        quant=QuantId.FP8_E4M3,
        prompt_tokens=512,
        output_tokens=128,
        batch=1,
        prefill_efficiency=1.0,
        decode_efficiency=1.0,
    )
    assert res_b1.feasible is True
    assert res_b1.bound == "memory"
    expected_bytes = arch.effective_active_params * 1.0 + 1 * 640 * arch.kv_bytes_per_token
    expected_itl_ms = (expected_bytes / (target.mem_bandwidth_gbs * 1e9)) * 1000.0
    assert res_b1.itl_p50_ms == pytest.approx(expected_itl_ms, rel=1e-4)

    # At very large batch (short ctx so KV fits), arithmetic intensity crosses ridge -> compute-bound.
    res_large = evaluate_roofline(
        target=target,
        backend=backend,
        arch=arch,
        quant=QuantId.FP8_E4M3,
        prompt_tokens=16,
        output_tokens=16,
        batch=512,
        prefill_efficiency=1.0,
        decode_efficiency=1.0,
    )
    assert res_large.feasible is True
    assert res_large.bound == "compute"
    assert res_large.arithmetic_intensity > res_b1.arithmetic_intensity


def test_roofline_rejects_vram_oom_and_unstable_md1_queue():
    l4 = get("nvidia/ada-l4")  # 24 GB VRAM
    vllm = get_backend("vllm")
    llama_70b = MODEL_ARCH_PRESETS["meta-llama/Llama-3.1-70B-Instruct"]

    # 70B FP8 (~70.6 GB weights) must be rejected on a 24 GB L4.
    oom = evaluate_roofline(
        target=l4,
        backend=vllm,
        arch=llama_70b,
        quant=QuantId.FP8_E4M3,
        prompt_tokens=512,
        output_tokens=128,
        batch=1,
    )
    assert oom.feasible is False
    assert "vram_oom" in oom.infeasible_reason

    # Unstable M/D/1 arrival rate (rho >= 1) must be rejected.
    qwen_7b = MODEL_ARCH_PRESETS["Qwen/Qwen2.5-7B"]
    unstable = evaluate_roofline(
        target=l4,
        backend=vllm,
        arch=qwen_7b,
        quant=QuantId.FP8_E4M3,
        prompt_tokens=2048,
        output_tokens=512,
        batch=1,
        arrival_rate_rps=500.0,
    )
    assert unstable.feasible is False
    assert "queue_unstable" in unstable.infeasible_reason


def test_calibrate_efficiencies_rejects_l0_and_fits_prefill_decode_separately():
    target = get("nvidia/hopper-h100-sxm")
    backend = get_backend("vllm")
    arch = MODEL_ARCH_PRESETS["Qwen/Qwen2.5-7B"]

    # L0 kernel-only records must be rejected -> stays default with wide uncertainty.
    l0_rec = EvidenceRecord(
        spec_ref="01-triton",
        layer="L0",
        scope="kernel_l0",
        provenance=EvidenceStatus.MEASURED,
        source="ohlala",
        device=DeviceInfo(vendor="nvidia", name=target.key),
        software=SoftwareInfo(),
        workload=WorkloadFingerprint(seq_lens=[512, 128], batch=1),
        metrics=Metrics(ttft_p50_ms=20.0, itl_p50_ms=5.0),
        verdict=Verdict(gate="pass"),
    )
    rep_default = calibrate_efficiencies(
        [l0_rec, l0_rec, l0_rec],
        target=target,
        backend=backend,
        arch=arch,
        quant=QuantId.FP8_E4M3,
    )
    assert rep_default.efficiency_source == "default"
    assert rep_default.rejected_count == 3
    assert rep_default.uncertainty_pct == DEFAULT_UNCERTAINTY_PCT

    # 3 real serving_e2e measured rows calibrate prefill & decode independently.
    ideal = evaluate_roofline(
        target=target,
        backend=backend,
        arch=arch,
        quant=QuantId.FP8_E4M3,
        prompt_tokens=512,
        output_tokens=128,
        batch=1,
        prefill_efficiency=1.0,
        decode_efficiency=1.0,
    )
    assert ideal.prefill_ms and ideal.itl_p50_ms
    measured_rows = [
        EvidenceRecord(
            id=f"meas-{i}",
            spec_ref="12-bench",
            layer="L2",
            scope="serving_e2e",
            provenance=EvidenceStatus.MEASURED,
            source="vllm-bench",
            device=DeviceInfo(vendor="nvidia", name=target.key),
            software=SoftwareInfo(),
            workload=WorkloadFingerprint(seq_lens=[512, 128], batch=1),
            metrics=Metrics(
                ttft_p50_ms=ideal.prefill_ms / 0.60,
                itl_p50_ms=ideal.itl_p50_ms / 0.80,
            ),
            verdict=Verdict(gate="pass"),
        )
        for i in range(3)
    ]
    rep_cal = calibrate_efficiencies(
        measured_rows,
        target=target,
        backend=backend,
        arch=arch,
        quant=QuantId.FP8_E4M3,
    )
    assert rep_cal.efficiency_source == "calibrated"
    assert rep_cal.prefill_efficiency == pytest.approx(0.60, rel=1e-2)
    assert rep_cal.decode_efficiency == pytest.approx(0.80, rel=1e-2)
    assert rep_cal.uncertainty_pct == CALIBRATED_UNCERTAINTY_PCT
    assert len(rep_cal.prefill_record_ids) == 3
    assert len(rep_cal.decode_record_ids) == 3


def test_g_sim_deterministic_and_disaggregates_quickscale_90gpu_rack():
    workload = WorkloadSpec.from_yaml(EXAMPLES_DIR / "quickscale-rag.yaml")
    rack = load_environment(EXAMPLES_DIR / "rack-quickscale-90gpu.yaml")

    run1 = simulate(workload, rack)
    run2 = simulate(workload, rack)

    # 3 feasible node classes + 1 disaggregated P/D partition record.
    assert len(run1) >= 3
    assert all(r.provenance is EvidenceStatus.MODELLED for r in run1)
    assert all("bound" in r.config for r in run1)
    assert all("uncertainty_pct" in r.config for r in run1)

    # G-sim: byte-identical JSON across reruns.
    assert [record_to_json(r) for r in run1] == [record_to_json(r) for r in run2]

    # Partitioner succeeds on heterogeneous rack.
    plan = partition_prefill_decode(
        arch=ModelArchSpec(params_b=7.6, num_layers=28, num_heads=28, num_kv_heads=4, head_dim=128),
        env=rack,
        prompt_tokens=2048,
        output_tokens=512,
        batch=32,
    )
    assert plan.prefill.target_key
    assert plan.decode.target_key
