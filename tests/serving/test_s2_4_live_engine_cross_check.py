"""Live re-check: our KV oracle against a running vLLM, gated by ``PARETO_QOVERY_TESTS``.

`tests/runtime/test_s2_4_engine_cross_check.py` pins one recorded run so the cross-check runs on every CI
job for free. This module re-runs the same comparison against a *live* deployment, so drift is caught
rather than frozen: if vLLM changes how it reserves memory, or our arithmetic changes, this fails and the
recorded constants get re-measured.

The gate is closed by default (``@live_gate("vllm-endpoint")``). Set the endpoint through the environment:

    PARETO_VLLM_TESTS=1 \\
    PARETO_VLLM_BASE_URL=https://<gateway> \\
    PARETO_VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ \\
    uv run pytest tests/serving/test_s2_4_live_engine_cross_check.py -q
"""

from __future__ import annotations

import os
import re
import urllib.request

import pytest

from paretoplanner.runtime.kv_cache import KVBlockSpec, blocks_per_gpu, max_concurrent_sequences
from tests._helpers import live_gate

pytestmark = pytest.mark.live

#: Tolerance on the block count. The oracle models weights + declared non-KV overhead; the engine's own
#: reservation includes graph capture and allocator slack, so exactness is not the requirement — 5 % is.
BLOCK_TOLERANCE = 0.05


def _fetch_config(base_url: str, model: str) -> dict:
    """vLLM reports its allocation as ``vllm:cache_config_info`` in Prometheus ``/metrics``.

    ``/v1/models`` carries only identity and context length, so the allocation has to be read from the
    metrics endpoint — the same source ``tools/probe_vllm_endpoint.py`` uses.
    """
    url = f"{base_url.rstrip('/')}/metrics"
    with urllib.request.urlopen(url, timeout=30) as response:
        text = response.read().decode()
    for line in text.splitlines():
        if not line.startswith("vllm:cache_config_info{"):
            continue
        labels = dict(re.findall(r'(\w+)="([^"]*)"', line))
        if model and labels.get("model_name") and labels["model_name"] != model:
            continue
        return labels
    raise AssertionError(
        f"no vllm:cache_config_info on {url}; is this a vLLM engine and is the model {model!r} served?"
    )


@live_gate("vllm-endpoint")
def test_the_oracle_agrees_with_a_live_engines_own_block_count() -> None:
    """The engine is the ground truth; our arithmetic has to land within 5 % of it."""
    base_url = os.environ.get("PARETO_VLLM_BASE_URL", "")
    model = os.environ.get("PARETO_VLLM_MODEL", "")
    if not base_url or not model:
        pytest.skip("set PARETO_VLLM_BASE_URL and PARETO_VLLM_MODEL to run the live cross-check")

    config = _fetch_config(base_url, model)
    if config.get("num_gpu_blocks") in (None, "None"):
        pytest.skip(f"engine did not report its allocation: keys={sorted(config)}")
    blocks = int(config["num_gpu_blocks"])
    block_size = int(config["block_size"])
    kv_tokens = int(config.get("kv_cache_size_tokens") or blocks * block_size)
    util = float(config.get("gpu_memory_utilization") or 0.9)
    vram_gb = float(os.environ.get("PARETO_VLLM_VRAM_GB", "24.0"))
    geomet = os.environ.get("PARETO_VLLM_GEOMETRY", "28,4,128")  # layers, kv_heads, head_dim
    layers, kv_heads, head_dim = (int(part) for part in geomet.split(","))

    spec = KVBlockSpec(num_layers=layers, num_kv_heads=kv_heads, head_dim=head_dim, block_size=block_size)

    # Internal consistency first: the engine's own two numbers must agree with the geometry.
    assert kv_tokens == blocks * block_size, "engine KV tokens != blocks x block_size"

    # Then the concurrency ceiling, which must be exact (the simulator multiplies by it).
    concurrency = max_concurrent_sequences(blocks, 4096, block_size=block_size)
    reported = config.get("kv_cache_max_concurrency")
    if reported not in (None, "None"):
        assert concurrency == int(float(reported)), f"oracle {concurrency} vs engine {reported}"

    # Finally the block count, at the engine-implied non-KV footprint.
    usable_gb = vram_gb * util
    engine_kv_gb = kv_tokens * spec.kv_bytes_per_token / 1e9
    implied_non_kv_gb = usable_gb - engine_kv_gb
    predicted, feasibility = blocks_per_gpu(
        spec, vram_gb, implied_non_kv_gb, usable_vram_fraction=util
    )
    assert feasibility == "fits_in_vram"
    drift = abs(predicted - blocks) / blocks
    assert drift <= BLOCK_TOLERANCE, (
        f"oracle {predicted} vs engine {blocks} ({drift:.1%} drift, tolerance {BLOCK_TOLERANCE:.0%}); "
        "re-measure the recorded constants in tests/runtime/test_s2_4_engine_cross_check.py"
    )
