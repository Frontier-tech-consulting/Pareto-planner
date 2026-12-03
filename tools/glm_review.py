#!/usr/bin/env python3
"""Run a rigorous multi-persona review of a design spec through Z.ai's GLM.

GLM-5.4 is Z.ai's flagship on the **Loop Transformer** architecture: 28 shared
layers executed over two iterations with gated progressive updates and a hybrid
KV cache (global sharing + independent sliding window). That makes it a
credible reviewer for a spec whose whole thesis is about *measurement
boundaries* at the kernel and serving layers, so the persona set here is
deliberately engineering-first rather than product-first.

Transport is the plain REST chat-completions endpoint; no SDK dependency.

Auth
----
``ZAI_API_KEY`` from the environment. The key is never written to the artifact.
Because a truncated or duplicated paste is a common failure, the probe tries
``full``, ``first-32`` and ``last-32`` and reports which one authenticated. It
fails loudly with the provider's message rather than hanging.

Usage
-----
    export ZAI_API_KEY=...
    uv run python tools/glm_review.py --plan specs/02-zml-llmd-benchmark/SPEC.md \
        --out docs/reviews/ --model glm-5.4
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "glm-5.4"
DEFAULT_ENDPOINT = "https://api.z.ai/api/paas/v4/chat/completions"
# 128K output is the documented ceiling; thinking tokens come out of it, and the
# model is upstream-noted for long "marathon thinking" loops. A starved budget
# returns an empty message rather than an error, which reads as a bad response.
DEFAULT_MAX_TOKENS = 65536

PERSONAS = """
You are reviewing an engineering design spec as four independent, adversarial
critics. File findings independently per persona; do not merge voices.

1. **Kernel / Compiler Reviewer** — Is the split between the two backends
   (`zml-native` running an AOT-compiled executable in-process vs `llmd` running
   an HTTP server) actually isolating what the spec claims it isolates? Is
   `--backend=<stablehlo|cute|nki|metal>` a fair comparison axis, or does it
   conflate the attention kernel with the engine, the quantisation and the
   batching policy? Attack any place where a claimed "kernel" number is really a
   systems number.

2. **Numerics Reviewer** — Check every formula and unit. Is
   `tok_s_per_gpu = total_tokens / wall / tp_degree` correct, and does it stay
   correct when batching, MPS/shard fractions, or MIG instances are in play?
   Does `--seqlen=2048` (a documented default) silently invalidate long-context
   comparisons? Are the roofline and cache assumptions dimensionally sound? Where
   the spec says a metric is `None`, is that honest, or is it hiding a required
   measurement?

3. **Structural Reviewer** — Is the infeasibility matrix complete? Enumerate the
   axes (model x engine x ISA x attention backend x quant x tp_degree x sharing
   mode x allocation plane) and state which cells are unclassified, ambiguous, or
   reachable by two different code paths that disagree. Check that every
   acceptance gate names a command that can actually be run and that the
   dependency order between phases has no cycle.

4. **Tech Lead** — Is this executable by one engineer at the stated scope? Which
   step is most likely to overrun, and what is the cheapest experiment that would
   falsify the spec's central thesis? Identify any dependence on credentials,
   paid APIs, unavailable hardware, or an upstream alpha that is asserted rather
   than verified.

Focus areas specific to this spec:
- The Slurm allocation section: are heterogeneous-job semantics (het_job_id,
  het_job_offset, component-as-job accounting, backfill-only scheduling) used
  correctly? Is the GRES/AutoDetect mapping to the ISA enum sound? Does the
  NVLink/ChunkSizes topology discussion actually protect tensor-parallel timings?
- The honesty boundary: does any claim in the spec exceed what the described
  method could produce?
""".strip()

OUTPUT_CONTRACT = """
Return ONLY markdown, in exactly this structure and nothing else.

## Verdict
One paragraph. State whether this spec is executable as written: READY,
READY-WITH-FIXES, or NOT-READY, and the single biggest reason.

## Findings

| # | Severity | Persona | Section | Finding | Concrete fix | Falsified by |
|---|---|---|---|---|---|---|

Rules:
- `Severity` is exactly one of: BLOCKER, MAJOR, MINOR, NIT.
- `Section` quotes the exact heading or section number from the spec.
- `Finding` states the defect concretely. No praise, no summary of what the spec does.
- `Concrete fix` is an actionable edit, not a suggestion to "consider" something.
- `Falsified by` states the observation that would prove the finding wrong. If
  nothing could falsify it, it is not a defect - drop the row.
- Between 6 and 25 findings. Do not pad; drop weak rows instead.

## Arithmetic and unit audit
| Claim | My recomputation | Agrees? |
Include the throughput identities, the cost-model arithmetic, any unit
conversion, and any percentile or quantile aggregation claim. Write "cannot
check from the spec alone" rather than skipping a row.

## Missing from the spec
Bulleted list of things a spec at this scope must address and does not.
""".strip()


@dataclass
class Probe:
    label: str
    key_len: int
    status: int | None
    error: str = ""
    usable: bool = False


@dataclass
class ReviewResult:
    requested_model: str
    used_model: str
    key_label: str
    probes: list[Probe] = field(default_factory=list)
    text: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    prompt_tokens_est: int = 0


def _fail(message: str, code: int = 1) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def _error_message(response) -> str:
    try:
        payload = response.json()
        err = payload.get("error")
        if isinstance(err, dict):
            return str(err.get("message", ""))[:400]
        return str(err or payload)[:400]
    except Exception:
        return (response.text or "")[:400]


def _post(key: str, body: dict[str, Any], endpoint: str, timeout: int = 900):
    import requests

    return requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=body,
        timeout=timeout,
    )


def candidate_keys(raw: str) -> list[tuple[str, str]]:
    """full / first-32 / last-32 — a duplicated paste is the common failure."""
    out = [("full", raw)]
    if len(raw) == 64 and raw[:32] == raw[32:]:
        out.append(("first-32", raw[:32]))
        out.append(("last-32", raw[32:]))
    elif len(raw) > 32:
        out.append(("first-32", raw[:32]))
        out.append(("last-32", raw[-32:]))
    return out


def probe_keys(
    raw: str, model: str, endpoint: str, thinking: bool
) -> tuple[str | None, str, list[Probe]]:
    probes: list[Probe] = []
    for label, key in candidate_keys(raw):
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": "reply with the single word: ok"}],
            "max_tokens": 64,
            "temperature": 1,
        }
        if thinking:
            body["thinking"] = {"type": "enabled"}
        try:
            response = _post(key, body, endpoint)
        except Exception as exc:
            probes.append(Probe(label, len(key), None, f"{type(exc).__name__}: {exc}"))
            continue

        if response.status_code == 200:
            probes.append(Probe(label, len(key), 200, usable=True))
            return key, label, probes
        probes.append(Probe(label, len(key), response.status_code, _error_message(response)))

    return None, "", probes


def estimate_tokens(text: str) -> int:
    """~3.6 chars/token for mixed markdown and prose."""
    return int(len(text) / 3.6)


def build_prompt(spec_text: str, extras: dict[str, str]) -> str:
    parts = [
        PERSONAS,
        "",
        "Below is the spec under review. Judge it as written, not as you would",
        "have designed it. Every finding must point at a specific section.",
        "",
        "=== SPEC UNDER REVIEW ===",
        spec_text.strip(),
    ]
    for name, content in extras.items():
        parts += ["", f"=== SUPPORTING CONTEXT: {name} ===", content.strip()[:24000]]
    parts += ["", "=== OUTPUT ===", OUTPUT_CONTRACT]
    return "\n".join(parts)


def call_model(
    key: str,
    endpoint: str,
    model: str,
    prompt: str,
    max_tokens: int,
    thinking: bool,
    reasoning_effort: str | None,
) -> tuple[str, dict[str, Any]]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 1,
        "top_p": 0.95,
    }
    if thinking:
        body["thinking"] = {"type": "enabled", "clear_thinking": False}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort

    response = _post(key, body, endpoint)
    if response.status_code != 200:
        detail = _error_message(response)
        # 1113 = account has no balance/resource package. This is an account
        # state, not a bad request: say so plainly instead of looking like a
        # prompt or parse failure.
        if response.status_code == 402 or "1113" in detail:
            raise SystemExit(
                f"{model} requires balance on this Z.ai account: {detail}\n"
                "Recharge at https://z.ai, or run a free-tier model with "
                "--model glm-4.5-flash."
            )
        raise SystemExit(f"{model} returned {response.status_code}: {detail}")

    payload = response.json()
    choices = payload.get("choices") or []
    if not choices:
        raise SystemExit(f"no choices returned; raw payload keys: {sorted(payload)}")

    message = choices[0].get("message") or {}
    text = message.get("content") or ""
    if isinstance(text, list):
        text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
    if not text.strip():
        finish = choices[0].get("finish_reason")
        raise SystemExit(
            f"{model} returned empty content (finish_reason={finish!r}). "
            f"If MAX_TOKENS, raise --max-tokens (currently {max_tokens}); thinking "
            "tokens are drawn from the same budget and GLM-5.4 is known to over-think."
        )
    return text, payload.get("usage", {})


def extract_findings(review: str) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    start = review.find("## Findings")
    if start == -1:
        return findings
    section = review[start:]
    nxt = section.find("\n## ", len("## Findings"))
    if nxt != -1:
        section = section[:nxt]

    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("|") or line.startswith("|---") or "Severity" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 7:
            continue
        findings.append(
            {
                "num": cells[0],
                "severity": cells[1],
                "persona": cells[2],
                "section": cells[3],
                "finding": cells[4],
                "fix": cells[5],
                "falsified_by": cells[6],
            }
        )
    return findings


def render(result: ReviewResult, plan_path: Path, endpoint: str) -> str:
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        "# GLM-5.4 spec review",
        "",
        f"- **Generated:** {now}",
        f"- **Spec:** `{plan_path}`",
        f"- **Endpoint:** `{endpoint}`",
        f"- **Requested model:** `{result.requested_model}`",
        f"- **Model used:** `{result.used_model}`",
        f"- **Key variant that authenticated:** `{result.key_label}`",
        f"- **Prompt tokens (est.):** ~{result.prompt_tokens_est:,}",
    ]
    if result.usage:
        lines.append(f"- **Usage:** `{json.dumps(result.usage, sort_keys=True)}`")

    lines += ["", "### Key probes", "", "| Variant | Length | Status | Note |", "|---|---|---|---|"]
    for probe in result.probes:
        note = "usable" if probe.usable else (probe.error.replace("|", "/")[:160] or "-")
        lines.append(f"| `{probe.label}` | {probe.key_len} | {probe.status or 'ERR'} | {note} |")

    if result.key_label != "full":
        lines += [
            "",
            f"> **Key truncation.** The `full` key did not authenticate; the "
            f"`{result.key_label}` variant did. The supplied value was almost "
            "certainly a duplicated or concatenated paste. Rotate it.",
        ]

    lines += ["", "---", "", result.text.strip(), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="glm_review",
        description="Multi-persona design review of a spec via Z.ai GLM.",
    )
    parser.add_argument("--plan", required=True, help="path to the spec markdown")
    parser.add_argument("--out", default="docs/reviews", help="artifact directory")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--endpoint", default=os.environ.get("ZAI_ENDPOINT", DEFAULT_ENDPOINT))
    parser.add_argument("--context", action="append", default=[], help="extra context file (repeatable)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument(
        "--reasoning-effort",
        default="max",
        help="documented recommendation for glm-5.4 (default max; pass '' to omit)",
    )
    parser.add_argument("--no-thinking", action="store_true", help="disable thinking mode")
    parser.add_argument("--dry-run", action="store_true", help="assemble the prompt, call nothing")
    args = parser.parse_args(argv)

    plan_path = Path(args.plan).expanduser()
    if not plan_path.is_file():
        return _fail(f"spec not found: {plan_path}")

    spec_text = plan_path.read_text(encoding="utf-8")
    extras: dict[str, str] = {}
    for raw in args.context:
        path = Path(raw).expanduser()
        if path.is_file():
            extras[path.name] = path.read_text(encoding="utf-8", errors="replace")
        else:
            print(f"warning: context not found, skipping: {path}", file=sys.stderr)

    prompt = build_prompt(spec_text, extras)
    prompt_tokens = estimate_tokens(prompt)
    print(f"spec: {plan_path}  ({len(spec_text):,} chars)")
    print(f"prompt assembled: ~{prompt_tokens:,} tokens ({len(extras)} context file(s))")
    print(f"model: {args.model}  thinking: {not args.no_thinking}")

    if args.dry_run:
        print("\n--- prompt preview (first 1200 chars) ---")
        print(prompt[:1200])
        print("\ndry run: no API call made")
        return 0

    raw_key = os.environ.get("ZAI_API_KEY", "").strip()
    if not raw_key:
        return _fail(
            "ZAI_API_KEY is not set. Export it:\n"
            "    export ZAI_API_KEY=...\n"
            "Never commit the literal; rotate any key that appeared in a transcript."
        )

    key, key_label, probes = probe_keys(raw_key, args.model, args.endpoint, not args.no_thinking)
    if key is None:
        print("No key variant authenticated. Probes:", file=sys.stderr)
        for probe in probes:
            print(f"  {probe.label:10} len={probe.key_len:3} {probe.status or 'ERR'}  {probe.error}", file=sys.stderr)
        return 1
    if key_label != "full":
        print(
            f"WARNING: only the '{key_label}' variant authenticated — the supplied key "
            "looks duplicated/concatenated. Rotate it.",
            file=sys.stderr,
        )
    print(f"auth ok (variant: {key_label})")

    text, usage = call_model(
        key,
        args.endpoint,
        args.model,
        prompt,
        args.max_tokens,
        not args.no_thinking,
        args.reasoning_effort or None,
    )

    result = ReviewResult(
        requested_model=args.model,
        used_model=args.model,
        key_label=key_label,
        probes=probes,
        text=text,
        usage=usage,
        prompt_tokens_est=prompt_tokens,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
    review_path = out_dir / f"glm-plan-review-{stamp}.md"
    findings_path = out_dir / f"glm-plan-review-{stamp}.findings.json"

    review_path.write_text(render(result, plan_path, args.endpoint), encoding="utf-8")
    findings = extract_findings(text)
    findings_path.write_text(
        json.dumps(
            {
                "spec": str(plan_path),
                "model": args.model,
                "key_variant": key_label,
                "findings": findings,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nreview written: {review_path}")
    print(f"findings json: {findings_path}  ({len(findings)} rows parsed)")

    by_severity: dict[str, int] = {}
    for finding in findings:
        by_severity[finding["severity"]] = by_severity.get(finding["severity"], 0) + 1
    if by_severity:
        print("severity: " + ", ".join(f"{k}={v}" for k, v in sorted(by_severity.items())))

    blockers = [f for f in findings if f["severity"] == "BLOCKER"]
    if blockers:
        print("\nBLOCKERS:")
        for finding in blockers:
            print(f"  - [{finding['persona']}] {finding['finding'][:150]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
