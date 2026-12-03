"""Fireworks AI serverless & AMD deployment probe (reads FIREWORKS_API_KEY from .env).

Measures real TTFT, end-to-end latency, and token usage on Fireworks' cheapest
serverless model (``accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b``,
$0.05 / 1M input, $0.20 / 1M output per docs.fireworks.ai/serverless/pricing).

Note on provenance: Fireworks serverless routes across managed capacity and does
not expose the underlying GPU SKU per request, so results are recorded as
``cloud_opex`` API measurements rather than bare-metal AMD/NVIDIA silicon.
Dedicated AMD GPU deployments (``AMD_MI325X_256GB``, ``AMD_MI350X_288GB``)
require a verified Fireworks account with on-demand GPU quota.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import requests

CHEAPEST_SERVERLESS_MODEL = "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b"
INFERENCE_BASE_URL = "https://api.fireworks.ai/inference/v1"


def load_fireworks_key(env_path: Path | None = None) -> str | None:
    if os.environ.get("FIREWORKS_API_KEY"):
        return os.environ["FIREWORKS_API_KEY"]
    candidate = env_path or (Path(__file__).resolve().parents[1] / ".env")
    if candidate.is_file():
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "FIREWORKS_API_KEY":
                return v.strip().strip('"').strip("'")
    return None


def probe_serverless(
    api_key: str,
    *,
    model: str = CHEAPEST_SERVERLESS_MODEL,
    max_tokens: int = 16,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}

    with requests.post(
        f"{INFERENCE_BASE_URL}/chat/completions",
        headers=headers,
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "stream": True,
        },
        stream=True,
        timeout=30,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            text = delta.get("content") or delta.get("reasoning_content")
            if text:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(text)
            if obj.get("usage"):
                usage = obj["usage"]

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model": model,
        "reply": "".join(chunks).strip(),
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "total_ms": round(total_ms, 2),
        "usage": usage,
    }


if __name__ == "__main__":
    key = load_fireworks_key()
    if not key:
        raise SystemExit("FIREWORKS_API_KEY not found in env or .env")
    print("FIREWORKS_PROBE:" + json.dumps(probe_serverless(key)))
