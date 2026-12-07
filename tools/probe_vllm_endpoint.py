#!/usr/bin/env python3
"""Live vLLM endpoint probe: measures TTFT, decode tok/s, and real GPU KV blocks -> EvidenceRecord.

Queries a running vLLM OpenAI-compatible server (for example a Qovery-deployed ``vllm-stack``
service on ``pareto-byok-l4``):
  1. ``GET /metrics`` — extracts ``vllm:cache_config_info`` (real ``num_gpu_blocks``,
     ``kv_cache_size_tokens``, ``kv_cache_max_concurrency``, ``block_size``).
  2. ``POST /v1/chat/completions`` (``stream=True``) — measures live TTFT (ms) and decode
     throughput (tok/s) into a validated ``EvidenceStatus.MEASURED`` :class:`EvidenceRecord`.

Usage::

    uv run python tools/probe_vllm_endpoint.py \\
        --base-url https://<qovery-vllm-gateway> \\
        --model Qwen/Qwen2.5-7B-Instruct-AWQ
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import ssl
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from paretoplanner.evidence import (
    CloudOpexCost,
    Cost,
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    EvidenceStore,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.evidence.metrics import Metrics
from paretoplanner.targets import get as get_target

_LABEL_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')


class VllmProbeError(RuntimeError):
    """Named fail-closed error raised when probing a vLLM endpoint fails."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {message}")


@dataclass(frozen=True)
class VllmStreamSample:
    """Measured timing and token counts from one streaming chat completion call."""

    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    decode_tok_s: float
    total_ms: float


@dataclass(frozen=True)
class VllmCacheConfigMetrics:
    """Real GPU KV-cache configuration parsed from Prometheus ``vllm:cache_config_info``."""

    num_gpu_blocks: int
    kv_cache_size_tokens: int
    kv_cache_max_concurrency: float
    block_size: int
    gpu_memory_utilization: float | None = None
    enable_prefix_caching: bool | None = None


class VllmHttpClient(Protocol):
    """HTTP abstraction for probing ``/metrics`` and streaming ``/v1/chat/completions`` (SOLID DIP)."""

    def get_text(self, url: str, *, timeout_s: float) -> str:
        """Fetch UTF-8 text from ``url``."""
        ...

    def post_chat_stream(
        self, url: str, payload: dict[str, Any], *, timeout_s: float
    ) -> VllmStreamSample:
        """Execute a streaming chat completion request and return measured timing/tokens."""
        ...


class UrllibVllmHttpClient:
    """Default :class:`VllmHttpClient` backed by :mod:`urllib.request`."""

    def __init__(self, *, verify_tls: bool = True) -> None:
        self._ctx = None if verify_tls else ssl._create_unverified_context()

    def get_text(self, url: str, *, timeout_s: float) -> str:
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, context=self._ctx, timeout=timeout_s) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raise VllmProbeError("vllm_http_error", f"{url} returned HTTP {exc.code}") from exc
        except Exception as exc:
            raise VllmProbeError("vllm_unreachable", f"{url} failed: {exc}") from exc

    def post_chat_stream(
        self, url: str, payload: dict[str, Any], *, timeout_s: float
    ) -> VllmStreamSample:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        first_tok_t: float | None = None
        chunks = 0
        usage: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(req, context=self._ctx, timeout=timeout_s) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    delta = choices[0].get("delta", {}) if choices else {}
                    if delta.get("content"):
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunks += 1
        except urllib.error.HTTPError as exc:
            raise VllmProbeError("vllm_http_error", f"{url} returned HTTP {exc.code}") from exc
        except Exception as exc:
            raise VllmProbeError("vllm_stream_failed", f"{url} failed: {exc}") from exc

        t1 = time.perf_counter()
        if first_tok_t is None:
            raise VllmProbeError(
                "vllm_empty_completion", "stream finished with zero content tokens"
            )

        completion_tokens = int(usage.get("completion_tokens") or chunks)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        ttft_ms = (first_tok_t - t0) * 1000.0
        decode_s = max(t1 - first_tok_t, 1e-6)
        decode_tok_s = max(completion_tokens - 1, 1) / decode_s
        return VllmStreamSample(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=round(ttft_ms, 2),
            decode_tok_s=round(decode_tok_s, 2),
            total_ms=round((t1 - t0) * 1000.0, 2),
        )


def parse_vllm_cache_metrics(metrics_text: str) -> VllmCacheConfigMetrics:
    """Parse ``vllm:cache_config_info`` Prometheus labels from ``/metrics`` text.

    Raises:
        VllmProbeError: With ``reason="vllm_metrics_missing"`` when ``vllm:cache_config_info``
            or its integer block/token fields are absent.
    """
    for line in metrics_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("vllm:cache_config_info{"):
            continue
        labels = {m.group(1): m.group(2) for m in _LABEL_RE.finditer(stripped)}
        try:
            num_blocks = int(float(labels["num_gpu_blocks"]))
            size_tokens = int(float(labels["kv_cache_size_tokens"]))
            max_conc = float(labels["kv_cache_max_concurrency"])
            block_size = int(float(labels["block_size"]))
        except (KeyError, ValueError) as exc:
            raise VllmProbeError(
                "vllm_metrics_missing", f"incomplete vllm:cache_config_info labels: {exc}"
            ) from exc
        util = (
            float(labels["gpu_memory_utilization"])
            if labels.get("gpu_memory_utilization") not in (None, "None", "")
            else None
        )
        prefix = (
            labels["enable_prefix_caching"].lower() == "true"
            if labels.get("enable_prefix_caching") not in (None, "None", "")
            else None
        )
        return VllmCacheConfigMetrics(
            num_gpu_blocks=num_blocks,
            kv_cache_size_tokens=size_tokens,
            kv_cache_max_concurrency=max_conc,
            block_size=block_size,
            gpu_memory_utilization=util,
            enable_prefix_caching=prefix,
        )
    raise VllmProbeError("vllm_metrics_missing", "vllm:cache_config_info not found in /metrics")


def measure_vllm_cloud_tier(
    base_url: str,
    model_id: str,
    *,
    target_key: str = "nvidia/ada-l4",
    prompt: str = (
        "In 3 concise sentences, summarize how PagedAttention block sizing interacts with "
        "host-RAM spilling and WAN delegation."
    ),
    max_tokens: int = 128,
    n_samples: int = 1,
    usd_per_hour: float = 0.75,
    timeout_s: float = 60.0,
    verify_tls: bool = True,
    store: EvidenceStore | None = None,
    client: VllmHttpClient | None = None,
) -> EvidenceRecord:
    """Measure live vLLM ``/metrics`` + streaming inference -> ``MEASURED`` :class:`EvidenceRecord`.

    Args:
        base_url: Public or port-forwarded vLLM endpoint (``http://...`` or ``https://...``).
        model_id: HuggingFace / vLLM served model id (for example ``Qwen/Qwen2.5-7B-Instruct-AWQ``).
        target_key: :data:`paretoplanner.targets.TARGETS` key for the backing GPU.
        prompt: User prompt sent in streaming chat completions.
        max_tokens: Maximum decode tokens per sample (``>= 1``).
        n_samples: Number of streaming requests to aggregate via median (``>= 1``).
        usd_per_hour: Hourly cloud GPU rate (``vendor_claim``, used for cost/1M-token derivation).
        timeout_s: HTTP timeout per call in seconds (``> 0``).
        verify_tls: Whether to verify TLS certificates on the default HTTP client.
        store: Optional :class:`EvidenceStore` to append the validated record to.
        client: Optional :class:`VllmHttpClient` override for unit testing.

    Returns:
        Validated ``EvidenceStatus.MEASURED`` :class:`EvidenceRecord` (``layer="L2"``).
    """
    origin = base_url.strip().rstrip("/")
    if not (origin.startswith("http://") or origin.startswith("https://")):
        raise VllmProbeError(
            "invalid_base_url", f"base_url must start with http:// or https://, got {base_url!r}"
        )
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens!r}")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples!r}")

    http = client or UrllibVllmHttpClient(verify_tls=verify_tls)
    cache_cfg = parse_vllm_cache_metrics(http.get_text(f"{origin}/metrics", timeout_s=timeout_s))

    samples: list[VllmStreamSample] = []
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    for _ in range(n_samples):
        samples.append(
            http.post_chat_stream(f"{origin}/v1/chat/completions", payload, timeout_s=timeout_s)
        )

    med_ttft_ms = round(float(statistics.median(s.ttft_ms for s in samples)), 2)
    med_decode_tok_s = round(float(statistics.median(s.decode_tok_s for s in samples)), 2)
    med_prompt = int(statistics.median(s.prompt_tokens for s in samples))
    med_out = int(statistics.median(s.completion_tokens for s in samples))

    target = get_target(target_key)
    cc = target.compute_capability
    sm_int = (cc[0] * 10 + cc[1]) if isinstance(cc, tuple) and len(cc) == 2 else int(cc or 0)
    usd_per_1m = round((usd_per_hour / 3600.0) / max(med_decode_tok_s, 1e-6) * 1_000_000.0, 4)

    record = EvidenceRecord(
        spec_ref="13-runtime-middle-layer",
        layer="L2",
        scope="serving_e2e",
        provenance=EvidenceStatus.MEASURED,
        source=f"vllm-endpoint-probe:{origin}",
        device=DeviceInfo(
            vendor=target.vendor,  # type: ignore[arg-type]
            name=target.key,
            sm=sm_int,
            vram_gb=target.mem_capacity_gb,
            interconnect=target.interconnect,
            status=EvidenceStatus.VENDOR_CLAIM,
        ),
        software=SoftwareInfo(
            versions={
                "python": platform.python_version(),
                "engine": "vllm",
            }
        ),
        workload=WorkloadFingerprint(
            profile="single",
            model=model_id,
            seq_lens=[med_prompt, med_out],
            batch=1,
        ),
        config={
            "base_url": origin,
            "num_gpu_blocks": cache_cfg.num_gpu_blocks,
            "kv_cache_size_tokens": cache_cfg.kv_cache_size_tokens,
            "kv_cache_max_concurrency": cache_cfg.kv_cache_max_concurrency,
            "block_size": cache_cfg.block_size,
            "gpu_memory_utilization": cache_cfg.gpu_memory_utilization,
            "enable_prefix_caching": cache_cfg.enable_prefix_caching,
        },
        metrics=Metrics(
            ttft_p50_ms=med_ttft_ms,
            tok_s_per_gpu=med_decode_tok_s,
            n_samples=n_samples,
        ),
        cost=Cost(
            model="cloud_opex",
            cloud_opex=CloudOpexCost(
                usd_per_hour=usd_per_hour,
                usd_per_1m_tokens=usd_per_1m,
                price_table_version="qovery-byok-probe-2026-12",
            ),
        ),
        verdict=Verdict(
            gate="pass",
            notes=(
                f"vLLM {model_id} on {target.key}: decode={med_decode_tok_s} tok/s, "
                f"ttft={med_ttft_ms} ms, num_gpu_blocks={cache_cfg.num_gpu_blocks}"
            ),
        ),
    )

    if store is not None:
        store.append(record)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure a live vLLM endpoint into EvidenceRecord")
    parser.add_argument("--base-url", required=True, help="vLLM endpoint URL (https://...)")
    parser.add_argument("--model", required=True, help="Served model ID")
    parser.add_argument("--target", default="nvidia/ada-l4", help="Target preset key")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--n-samples", type=int, default=1)
    parser.add_argument("--insecure", action="store_true", help="Disable TLS verification")
    args = parser.parse_args(argv)

    rec = measure_vllm_cloud_tier(
        args.base_url,
        args.model,
        target_key=args.target,
        max_tokens=args.max_tokens,
        n_samples=args.n_samples,
        verify_tls=not args.insecure,
    )
    print(rec.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
