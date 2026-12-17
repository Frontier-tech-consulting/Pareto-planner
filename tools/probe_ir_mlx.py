"""Measure real MLX prefill/decode on this Mac's Metal GPU — a `measured` IR input.

Spec 16 / ticket #7. The pipeline IR's ``expected_ms`` is only trustworthy when it is labelled, and
the label that matters most is ``measured``. This probe produces one, on the Apple silicon the
machine actually has, so the IR can be exercised with a real number instead of a modelled one.

It emits one JSON object on stdout:

    {"target_key": "apple/m4-pro", "device": "Apple M4", "model": "...",
     "prefill_ms": ..., "prefill_tok_s": ..., "decode_tok_s": ..., "provenance": "measured"}

The target key is **declared**, not inferred from the chip name: the registry has no plain ``apple/m4``
entry, so the caller passes the key it wants the measurement attributed to, and the device name is
reported alongside so the attribution is auditable.

Usage::

    uv run python tools/probe_ir_mlx.py
    uv run python tools/probe_ir_mlx.py --model LiquidAI/LFM2-350M --target apple/m4-max
"""

from __future__ import annotations

import argparse
import json
import time


def measure(model_id: str, prompt_repeat: int, max_tokens: int) -> dict:
    """Run a real MLX generation and time prefill and decode separately.

    Args:
        model_id: A Hugging Face repo ``mlx_lm`` can load (converted on first use).
        prompt_repeat: How many times the seed sentence is repeated, to size the prompt.
        max_tokens: Decode steps to time.

    Returns:
        A dict with the measured latencies and the device that produced them.
    """
    import mlx.core as mx
    from mlx_lm import load, stream_generate

    started = time.perf_counter()
    model, tokenizer = load(model_id)
    load_s = time.perf_counter() - started

    prompt = "Explain why the sky is blue. " * prompt_repeat

    # Warm up so the first measured step is not paying for lazy graph compilation.
    list(stream_generate(model, tokenizer, prompt="warm up", max_tokens=1))

    started = time.perf_counter()
    first_token_s: float | None = None
    decoded = 0
    for _ in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens):
        if first_token_s is None:
            first_token_s = time.perf_counter() - started
        decoded += 1
    total_s = time.perf_counter() - started

    prompt_tokens = len(tokenizer.encode(prompt))
    decode_s = max(total_s - (first_token_s or 0.0), 1e-9)
    info = mx.device_info()
    return {
        "device": info.get("device_name"),
        "architecture": info.get("architecture"),
        "memory_bytes": info.get("memory_size"),
        "model": model_id,
        "load_s": round(load_s, 3),
        "prompt_tokens": prompt_tokens,
        "prefill_ms": round((first_token_s or 0.0) * 1000, 3),
        "prefill_tok_s": round(prompt_tokens / first_token_s, 2) if first_token_s else None,
        "decode_tokens": decoded,
        "decode_tok_s": round(decoded / decode_s, 2),
        "provenance": "measured",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--target", default="apple/m4-pro", help="TARGETS key to attribute this to")
    parser.add_argument("--prompt-repeat", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    result = measure(args.model, args.prompt_repeat, args.max_tokens)
    result["target_key"] = args.target
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
