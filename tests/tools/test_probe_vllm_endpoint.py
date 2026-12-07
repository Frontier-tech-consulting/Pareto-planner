"""Offline unit tests for tools/probe_vllm_endpoint.py (injected VllmHttpClient)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from paretoplanner.evidence import EvidenceStatus, EvidenceStore
from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.unit

ROOT = REPO_ROOT
_spec = importlib.util.spec_from_file_location(
    "probe_vllm_endpoint", ROOT / "tools" / "probe_vllm_endpoint.py"
)
probe_vllm = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules[_spec.name] = probe_vllm
_spec.loader.exec_module(probe_vllm)

GOLDEN_METRICS = """
# HELP vllm:kv_cache_usage_perc KV-cache usage.
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct-AWQ"} 0.0
vllm:cache_config_info{block_size="16",enable_prefix_caching="True",gpu_memory_utilization="0.9",kv_cache_max_concurrency="58.0",kv_cache_size_tokens="237568",num_gpu_blocks="14848"} 1.0
""".strip()


class _FakeVllmClient:
    def __init__(self, metrics_text: str, stream_samples: list[object]) -> None:
        self._metrics = metrics_text
        self._samples = list(stream_samples)

    def get_text(self, url: str, *, timeout_s: float) -> str:
        return self._metrics

    def post_chat_stream(self, url: str, payload: dict, *, timeout_s: float):
        return self._samples.pop(0)


def test_parse_vllm_cache_metrics_extracts_real_l4_kv_blocks():
    cfg = probe_vllm.parse_vllm_cache_metrics(GOLDEN_METRICS)
    assert cfg.num_gpu_blocks == 14_848
    assert cfg.kv_cache_size_tokens == 237_568
    assert cfg.kv_cache_max_concurrency == pytest.approx(58.0)
    assert cfg.block_size == 16
    assert cfg.gpu_memory_utilization == pytest.approx(0.9)
    assert cfg.enable_prefix_caching is True

    with pytest.raises(probe_vllm.VllmProbeError, match="vllm_metrics_missing"):
        probe_vllm.parse_vllm_cache_metrics("# empty metrics\n")


def test_measure_vllm_cloud_tier_builds_measured_record_and_persists(tmp_path: Path):
    store = EvidenceStore(tmp_path / "cloud.jsonl")
    fake = _FakeVllmClient(
        GOLDEN_METRICS,
        [
            probe_vllm.VllmStreamSample(
                prompt_tokens=57,
                completion_tokens=91,
                ttft_ms=395.4,
                decode_tok_s=52.1,
                total_ms=2123.0,
            ),
            probe_vllm.VllmStreamSample(
                prompt_tokens=57,
                completion_tokens=91,
                ttft_ms=405.4,
                decode_tok_s=54.1,
                total_ms=2060.0,
            ),
        ],
    )

    rec = probe_vllm.measure_vllm_cloud_tier(
        "https://vllm.example.com",
        "Qwen/Qwen2.5-7B-Instruct-AWQ",
        target_key="nvidia/ada-l4",
        n_samples=2,
        store=store,
        client=fake,
    )
    assert rec.provenance is EvidenceStatus.MEASURED
    assert rec.layer == "L2"
    assert rec.device.name == "nvidia/ada-l4"
    # Median of (395.4, 405.4) = 400.4; median of (52.1, 54.1) = 53.1.
    assert rec.metrics.ttft_p50_ms == pytest.approx(400.4)
    assert rec.metrics.tok_s_per_gpu == pytest.approx(53.1)
    assert rec.config["num_gpu_blocks"] == 14_848
    assert rec.config["kv_cache_max_concurrency"] == pytest.approx(58.0)
    assert len(store.load_all()) == 1

    with pytest.raises(probe_vllm.VllmProbeError, match="invalid_base_url"):
        probe_vllm.measure_vllm_cloud_tier("not-a-url", "m", client=fake)
