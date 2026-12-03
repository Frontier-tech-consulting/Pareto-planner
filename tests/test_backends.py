"""Tests for T1: llama.cpp-style backend matrix + environment power/compatibility guards."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from paretoplanner.environments import (
    EnvironmentCost,
    RackEnvironment,
    RackNode,
    load_environment,
)
from paretoplanner.targets import (
    ALL_BACKENDS,
    ISA,
    QuantId,
    backends_for_isa,
    get,
    get_backend,
    resolve,
)

PARETO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = PARETO_ROOT / "examples"


def test_backend_registry_is_immutable_and_has_expected_entries():
    assert len(ALL_BACKENDS) >= 12
    vllm = get_backend("vllm")
    assert vllm.supports_isa(ISA.CUDA)
    assert vllm.supports_quant(QuantId.FP8_E4M3)
    with pytest.raises(TypeError):
        vllm.efficiency["prefill"] = 0.99  # type: ignore[index]


def test_backends_for_isa_returns_matching_runtimes():
    metal = {b.key for b in backends_for_isa(ISA.METAL)}
    assert {"mlx", "llamacpp-metal", "llmd"}.issubset(metal)
    assert "llamacpp-cuda" not in metal

    cpu = {b.key for b in backends_for_isa(ISA.AVX)}
    assert "llamacpp-cpu" in cpu


def test_resolve_rejects_incompatible_isa_backend_quant_and_sm_floor():
    # Metal target + CUDA-only backend -> loud rejection
    bad_isa = resolve("apple/m3-max", "llamacpp-cuda")
    assert bad_isa.compatible is False
    assert "does not support" in bad_isa.reason
    assert "metal" in bad_isa.reason

    # Valid ISA, unsupported quant
    bad_quant = resolve("apple/m3-max", "mlx", QuantId.NVFP4)
    assert bad_quant.compatible is False
    assert "does not support quant" in bad_quant.reason

    # Ampere A100 (sm_80) cannot claim native FP8 (sm_89+) or NVFP4 (sm_100+)
    a100_fp8 = resolve("nvidia/ampere-a100-40gb", "vllm", QuantId.FP8_E4M3)
    assert a100_fp8.compatible is False
    assert "sm_89+" in a100_fp8.reason

    h100_nvfp4 = resolve("nvidia/hopper-h100-sxm", "vllm", QuantId.NVFP4)
    assert h100_nvfp4.compatible is False
    assert "sm_100+" in h100_nvfp4.reason

    # Blackwell B200 (sm_100) + NVFP4 -> compatible
    b200_nvfp4 = resolve("nvidia/blackwell-b200", "vllm", QuantId.NVFP4)
    assert b200_nvfp4.compatible is True


def test_rack_node_rejects_incompatible_engine_or_quant_at_load():
    with pytest.raises(ValueError, match="does not support"):
        RackNode(target="nvidia/ada-l4", engine="mlx", quant=QuantId.MLX_4BIT_G64)

    with pytest.raises(ValueError, match="sm_89"):
        RackNode(target="nvidia/ampere-a100-40gb", engine="vllm", quant=QuantId.FP8_E4M3)


def test_rack_quickscale_90gpu_yaml_loads_and_derives_honest_power():
    env = load_environment(EXAMPLES_DIR / "rack-quickscale-90gpu.yaml")
    assert isinstance(env, RackEnvironment)
    assert env.total_gpus == 90
    # (24*700 + 48*72 + 18*1000) W = 38.256 kW * 1.15 = 43.9944 kW
    assert env.derived_it_power_kw == pytest.approx(43.9944, rel=1e-4)
    assert env.effective_power_kw == pytest.approx(43.9944, rel=1e-4)
    assert env.power_warnings() == []


def test_rack_environment_warns_when_manual_power_override_drifts_over_25_pct():
    rack = RackEnvironment(
        name="inflated-power-test",
        nodes=[RackNode(target="nvidia/hopper-h100-sxm", count=1, gpus_per_node=8, engine="vllm")],
        cost=EnvironmentCost(
            model="sovereign_capex",
            capex_usd=300_000,
            amortization_months=36,
            power_kw=20.0,  # derived is 8*700W*1.15 = 6.44 kW -> >200% drift
        ),
    )
    warnings = rack.power_warnings()
    assert len(warnings) == 1
    assert "deviates" in warnings[0]


# ---------------------------------------------------------------------------
# Live hardware verification tests (opt-in so offline CI stays <5 s)
# ---------------------------------------------------------------------------

_MODAL_TO_TARGET = {
    "L4": "nvidia/ada-l4",
    "A100-40GB": "nvidia/ampere-a100-40gb",
    "H100": "nvidia/hopper-h100-sxm",
    "B200": "nvidia/blackwell-b200",
}


@pytest.mark.skipif(
    os.environ.get("PARETO_GPU_TESTS") != "1" or shutil.which("modal") is None,
    reason="live NVIDIA probe: set PARETO_GPU_TESTS=1 with modal CLI authenticated",
)
def test_live_nvidia_modal_silicon_matches_backend_matrix():
    """Verify targets/backends.py SM & FP8 rules against a real Modal NVIDIA GPU."""
    gpu_spec = os.environ.get("PARETO_MODAL_GPU", "L4")
    proc = subprocess.run(
        ["modal", "run", str(PARETO_ROOT / "tools" / "probe_nvidia_modal.py")],
        env={**os.environ, "PARETO_MODAL_GPU": gpu_spec},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"Modal probe failed:\n{proc.stdout}\n{proc.stderr}"

    payload_line = next(
        (ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE_JSON:")),
        None,
    )
    assert payload_line is not None, f"missing PROBE_JSON in output:\n{proc.stdout}"
    observed = json.loads(payload_line.split("PROBE_JSON:", 1)[1])

    target_key = _MODAL_TO_TARGET[gpu_spec]
    target = get(target_key)
    assert observed["fp16_ok"] is True
    assert observed["bf16_ok"] is True
    assert tuple(observed["compute_capability"]) == target.compute_capability

    # Check that our resolve() FP8 prediction matches the real hardware op result.
    fp8_verdict = resolve(target, "vllm", QuantId.FP8_E4M3)
    assert fp8_verdict.compatible is observed["fp8_native"]
    # And Metal must still be rejected for this real CUDA card.
    assert resolve(target, "mlx").compatible is False


@pytest.mark.skipif(
    not os.environ.get("PARETO_AMD_SSH"),
    reason="live AMD ROCm probe: set PARETO_AMD_SSH=user@host (e.g. AMD Developer Cloud MI300X)",
)
def test_live_amd_rocm_silicon_matches_backend_matrix():
    """Verify targets/backends.py ROCm rules against a real AMD Instinct VM over SSH."""
    ssh_target = os.environ["PARETO_AMD_SSH"]
    remote_cmd = (
        "python3 -c 'import json, torch; "
        "assert torch.cuda.is_available() and torch.version.hip; "
        "props = torch.cuda.get_device_properties(0); "
        "a = torch.randn((64, 64), device=\"cuda\", dtype=torch.float16); "
        "print(\"PROBE_JSON:\" + json.dumps({"
        "\"device_name\": props.name, "
        "\"hip_version\": torch.version.hip, "
        "\"vram_gb\": round(props.total_memory / (1024**3), 2), "
        "\"fp16_ok\": bool(torch.isfinite(a @ a).all().item())"
        "}))'"
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", ssh_target, remote_cmd],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"AMD SSH probe failed:\n{proc.stdout}\n{proc.stderr}"
    payload_line = next(
        (ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE_JSON:")),
        None,
    )
    assert payload_line is not None
    observed = json.loads(payload_line.split("PROBE_JSON:", 1)[1])
    assert observed["fp16_ok"] is True
    assert observed["hip_version"]

    amd_key = os.environ.get("PARETO_AMD_TARGET", "amd/cdna3-mi300x")
    target = get(amd_key)
    assert resolve(target, "vllm", QuantId.FP8_E4M3).compatible is True
    assert resolve(target, "llamacpp-rocm", QuantId.GGUF_Q4_K_M).compatible is True
    assert resolve(target, "llamacpp-cuda").compatible is False


@pytest.mark.skipif(
    os.environ.get("PARETO_FIREWORKS_TESTS") != "1",
    reason="live Fireworks serverless probe: set PARETO_FIREWORKS_TESTS=1 (reads FIREWORKS_API_KEY from .env)",
)
def test_live_fireworks_cheapest_serverless_probe():
    """Verify live Fireworks serverless inference on the cheapest model ($0.05/1M in)."""
    import sys

    sys.path.insert(0, str(PARETO_ROOT / "tools"))
    from probe_fireworks import load_fireworks_key, probe_serverless

    key = load_fireworks_key()
    assert key, "FIREWORKS_API_KEY missing in env or paretoplanner/.env"
    res = probe_serverless(key)
    assert res["ttft_ms"] is not None and res["ttft_ms"] > 0
    assert res["total_ms"] >= res["ttft_ms"]
    assert res["usage"].get("total_tokens", 0) > 0
