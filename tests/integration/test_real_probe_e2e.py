"""REAL integrative test: probe the actual configuration, then simulate from the measurements.

Unlike a modelled table, every tier parameter here comes from a live probe:

  * **Apple M4 laptop** — ``tools/probe_host.py`` measures unified-memory size, the real GPU working
    set, unified-memory bandwidth, and NVMe read bandwidth (``F_NOCACHE``).
  * **iPhone 16** — probed over USB (``ideviceinfo`` / ``devicectl``) for the real product type; its
    memory is a ``vendor_claim`` keyed by model id (the on-device bandwidth cannot be measured here).
  * **Modal L4 / A100-40GB** — ``tools/probe_nvidia_modal.py`` measures the real device name, VRAM, and
    device-memory bandwidth inside the container.

The measured numbers then feed the KV oracle and the roofline, so the ``KVBlockSpec`` / ``TierBreakEven``
values are computed from the *actual* configuration, not literals.

**Cost.** The host/iPhone probe is free. The Modal probes spend real money, so the GPU test is gated
behind ``PARETO_PROBE_TESTS=1`` and guarded by :func:`estimated_cost_usd` against a $2 ceiling. Run the
whole thing with::

    PARETO_PROBE_TESTS=1 python tests/test_real_probe_e2e.py
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from dataclasses import replace

import pytest

from paretoplanner.runtime import (
    KVBlockSpec,
    blocks_per_gpu,
    handoff_break_even,
    max_concurrent_sequences,
    tier_break_even,
)
from paretoplanner.simulate import MODEL_ARCH_PRESETS, evaluate_roofline, get_quant_format
from paretoplanner.targets import QuantId, get, get_backend
from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.live

ROOT = REPO_ROOT
PY = sys.executable
PROBE_TESTS = os.environ.get("PARETO_PROBE_TESTS") == "1"
#: The always-on host probe is Apple-silicon specific; skip it everywhere else (CI runs on Linux).
ON_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
MODAL_BUDGET_USD = 2.00
MODAL_GPU_USD_PER_HOUR = {"L4": 0.80, "A100-40GB": 2.10}
PROMPT_TOKENS, OUTPUT_TOKENS = 512, 128
SEQ_TOKENS = PROMPT_TOKENS + OUTPUT_TOKENS

SLM = MODEL_ARCH_PRESETS["meta-llama/Llama-3.1-8B-Instruct"]  # stand-in for the on-device draft
DRAFT = MODEL_ARCH_PRESETS["meta-llama/Llama-3.1-8B-Instruct"]
REASON = MODEL_ARCH_PRESETS["meta-llama/Llama-3.1-70B-Instruct"]
KV_BITS = {"slm": 8, "draft": 16, "reason": 8}
QUANTS = {"draft": QuantId.FP8_E4M3, "reason": QuantId.FP8_E4M3}
BACKEND = get_backend("vllm")


def estimated_cost_usd(gpu: str, timeout_s: int, runs: int = 1) -> float:
    return MODAL_GPU_USD_PER_HOUR[gpu] * (timeout_s / 3600.0) * runs


def _run(cmd: list[str], *, env: dict[str, str] | None = None, timeout: int = 900) -> str:
    merged = dict(os.environ)
    merged.update(env or {})
    proc = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, env=merged, cwd=ROOT
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({proc.returncode}): {proc.stderr[-800:]}")
    return proc.stdout


def probe_host() -> dict:
    """Live probe of this Mac and any connected iPhone."""
    return json.loads(_run([PY, "tools/probe_host.py"], timeout=300))


def probe_modal(gpu: str) -> dict:
    """Live probe of a Modal GPU; parses the ``PROBE_JSON:`` line the app prints."""
    assert estimated_cost_usd(gpu, 300) < MODAL_BUDGET_USD
    out = _run(
        ["modal", "run", "tools/probe_nvidia_modal.py"],
        env={"PARETO_MODAL_GPU": gpu},
        timeout=900,
    )
    line = next((ln for ln in out.splitlines() if ln.startswith("PROBE_JSON:")), None)
    if line is None:
        raise RuntimeError(f"no PROBE_JSON in modal output:\n{out[-1500:]}")
    return json.loads(line[len("PROBE_JSON:") :])


def spec(arch, kv_bits: int, block_size: int = 16) -> KVBlockSpec:
    return KVBlockSpec(
        num_layers=arch.num_layers,
        num_kv_heads=arch.num_kv_heads,
        head_dim=arch.head_dim,
        kv_bits=kv_bits,
        block_size=block_size,
    )


def measured_cloud_target(preset_key: str, probe: dict):
    """An ISATarget whose capacity and bandwidth are the *measured* ones (already SI GB)."""
    return replace(
        get(preset_key),
        mem_capacity_gb=probe["vram_gb"],
        mem_bandwidth_gbs=probe["mem_bandwidth_gbs"],
    )


def prefill_tok_s(target, arch, quant: QuantId) -> float | None:
    res = evaluate_roofline(
        target=target,
        backend=BACKEND,
        arch=arch,
        quant=quant,
        prompt_tokens=PROMPT_TOKENS,
        output_tokens=OUTPUT_TOKENS,
        batch=1,
    )
    return res.prefill_tok_s_per_device if res.feasible else None


# ------------------------------------------------------------------------------------------------
# Opt-in (PARETO_PROBE_TESTS=1): the host probe must return real, non-trivial measurements
# ------------------------------------------------------------------------------------------------


@pytest.mark.skipif(
    not (PROBE_TESTS and ON_APPLE_SILICON),
    reason="live Apple-silicon host probe; opt-in via PARETO_PROBE_TESTS=1 on an M-series Mac",
)
def test_host_probe_returns_real_measured_values():
    report = probe_host()
    host = report["apple_host"]
    assert host["mlx_available"] is True, host
    assert host["chip"].startswith("Apple M")  # any M-series, not one specific SKU
    assert host["memory_size_gb"] > 0
    assert 0.0 < host["usable_fraction_measured"] < 1.0
    assert host["unified_bandwidth_gbs"] > 10.0  # a real benchmark, not a datasheet
    assert host["nvme_read_gbs"] > 0.1
    phone = report["iphone"]
    if phone is not None:  # a phone is plugged in
        assert phone["product_type"].startswith("iPhone")
        assert phone["ram_gb"] is not None


# ------------------------------------------------------------------------------------------------
# Opt-in: the full real simulation from live probes
# ------------------------------------------------------------------------------------------------


@pytest.mark.skipif(
    not PROBE_TESTS, reason="opt-in: set PARETO_PROBE_TESTS=1 (spends Modal budget < $2)"
)
def test_real_configuration_simulation_from_measured_probes():
    host = probe_host()["apple_host"]
    l4 = probe_modal("L4")
    a100 = probe_modal("A100-40GB")

    # --- budget guard held ---
    assert estimated_cost_usd("L4", 300) + estimated_cost_usd("A100-40GB", 300) < MODAL_BUDGET_USD

    # --- the probes returned real hardware, not a stub ---
    assert "L4" in l4["device_name"]
    assert "A100" in a100["device_name"]
    assert l4["mem_bandwidth_gbs"] > 0 and a100["mem_bandwidth_gbs"] > 0
    assert a100["mem_bandwidth_gbs"] > l4["mem_bandwidth_gbs"]  # HBM beats GDDR
    assert a100["fp8_native"] is False  # Ampere has no native FP8
    assert l4["fp8_native"] is True  # Ada does

    # --- measured bandwidths land within a sane band of the datasheet presets ---
    for probe, preset_key in ((l4, "nvidia/ada-l4"), (a100, "nvidia/ampere-a100-40gb")):
        datasheet = get(preset_key).mem_bandwidth_gbs
        assert 0.6 * datasheet < probe["mem_bandwidth_gbs"] < 1.15 * datasheet, (probe, datasheet)

    # --- the KV oracle, computed from the MEASURED values ---
    l4_target = measured_cloud_target("nvidia/ada-l4", l4)
    a100_target = measured_cloud_target("nvidia/ampere-a100-40gb", a100)
    draft_spec = spec(DRAFT, KV_BITS["draft"])
    w_draft = DRAFT.params_b * get_quant_format(QUANTS["draft"]).bytes_per_weight

    # The 8B draft fits both measured cards, and the card with more measured VRAM admits more blocks.
    l4_blocks, l4_reason = blocks_per_gpu(draft_spec, l4_target.mem_capacity_gb, w_draft)
    a100_blocks, a100_reason = blocks_per_gpu(draft_spec, a100_target.mem_capacity_gb, w_draft)
    assert (l4_reason, a100_reason) == ("fits_in_vram", "fits_in_vram")
    assert a100_blocks > l4_blocks

    # A 70B fp8 (~70 GB) fits neither measured card: both are too small (Hopper+ is required).
    reason_spec = spec(REASON, KV_BITS["reason"])
    w_reason = REASON.params_b * get_quant_format(QUANTS["reason"]).bytes_per_weight
    assert blocks_per_gpu(reason_spec, l4_target.mem_capacity_gb, w_reason)[1] == "vram_oom"
    assert blocks_per_gpu(reason_spec, a100_target.mem_capacity_gb, w_reason)[1] == "vram_oom"

    # --- the tier break-even uses the MEASURED prefill rate and host-RAM bandwidth ---
    # (the host-RAM *capacity* is a nominal large value; the bandwidth is what the verdict turns on.)
    for target, probe in ((l4_target, l4), (a100_target, a100)):
        rate = prefill_tok_s(target, DRAFT, QUANTS["draft"])
        assert rate is not None and rate > 0
        ram = tier_break_even(draft_spec, "host-ram", 1024.0, probe["host_ram_bandwidth_gbs"], rate)
        assert ram.tier_capacity_blocks >= 1
        assert isinstance(ram.worth_spilling, bool)

    # --- the laptop tier, from the MEASURED M4 numbers ---
    mac_blocks, mac_reason = blocks_per_gpu(
        draft_spec,
        host["memory_size_gb"],
        w_draft,
        usable_vram_fraction=host["usable_fraction_measured"],
    )
    assert mac_reason == "fits_in_vram"
    assert max_concurrent_sequences(mac_blocks, SEQ_TOKENS, block_size=16) >= 1
    # The measured NVMe is far slower than the measured unified bandwidth.
    assert host["nvme_read_gbs"] < host["unified_bandwidth_gbs"]

    # --- cross-tier handoff: same model is legal, different model is not ---
    same = handoff_break_even(draft_spec, draft_spec, SEQ_TOKENS, 1.0, 8000.0)
    cross = handoff_break_even(draft_spec, reason_spec, SEQ_TOKENS, 1.0, 8000.0)
    assert same.reason in ("worth_spilling", "not_worth_spilling")
    assert same.worth_handoff is (same.reason == "worth_spilling")
    assert cross.reason == "incompatible_kv_geometry"


def real_report() -> str:
    """Run the real probes and return the measured configuration report as markdown."""
    host = probe_host()["apple_host"]
    phone = probe_host()["iphone"]
    l4 = probe_modal("L4")
    a100 = probe_modal("A100-40GB")
    rows = [
        "| Tier | Device (probed) | Capacity | Bandwidth (measured) | NVMe/RAM |",
        "|---|---|---|---|---|",
        f"| iPhone 16 | {phone['product_type']} ({phone['hardware_platform']}) | {phone['ram_gb']} GB ({phone['ram_provenance']}) | vendor_claim | vendor_claim |",
        f"| Apple laptop | {host['device_name']} ({host['architecture']}) | {host['memory_size_gb']} GB, {host['gpu_working_set_gb']} GB usable | {host['unified_bandwidth_gbs']} GB/s | NVMe {host['nvme_read_gbs']} GB/s |",
        f"| Modal L4 | {l4['device_name']} sm_{l4['compute_capability'][0]}{l4['compute_capability'][1]} | {l4['vram_gb']} GB | {l4['mem_bandwidth_gbs']} GB/s | host RAM {l4['host_ram_bandwidth_gbs']} GB/s |",
        f"| Modal A100 | {a100['device_name']} sm_{a100['compute_capability'][0]}{a100['compute_capability'][1]} | {a100['vram_gb']} GB | {a100['mem_bandwidth_gbs']} GB/s | host RAM {a100['host_ram_bandwidth_gbs']} GB/s |",
    ]
    return "\n".join(rows)


if __name__ == "__main__":  # pragma: no cover - developer runner
    print(real_report())
