#!/usr/bin/env python3
"""Run a rigorous multi-persona review of a design plan through Vertex AI.

Two transports, selected in this order:

1. **Gemini API (AI Studio)** with ``GEMINI_API_KEY``. This is the transport that
   actually serves frontier ids such as ``gemini-4-neon``; the Vertex publisher
   catalogue in a given project often does not carry them yet.
2. **Vertex AI** with Application Default Credentials
   (``gcloud auth application-default login``) as the fallback when no API key is
   present. No service-account key and no ``google-cloud-aiplatform`` dependency.

Both are plain REST ``generateContent`` calls, so the base package stays
dependency-light: only ``requests`` is required, with ``google-auth`` needed only
for the Vertex path — both behind the ``review`` extra.

Model resolution is deliberately honest. The requested model id is tried first on
the preferred transport. If that transport does not serve it, the tool probes the
other transport and a documented fallback chain, then *reports any substitution
prominently* in both the console and the review file it writes. It never pretends
the requested model ran.

Usage
-----
    export GEMINI_API_KEY=...            # or: gcloud auth application-default login
    uv pip install -e ".[review]"
    uv run python tools/gemini_review.py --plan ~/.commandcode/plans/foo.md --out docs/reviews/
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

# A Vertex publisher model, strongest first. The first entry is the requested
# default; the rest are what we fall back to when the region does not serve it.
DEFAULT_MODEL = "gemini-4-neon"
FALLBACK_MODELS = (
    "gemini-4-hydrogen",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
)
DEFAULT_REGION = "global"
SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]

# Gemini 2.5+ spends "thinking" tokens out of the same budget as the answer, and
# a starved budget returns candidates with no `content` at all — which reads as
# a malformed response rather than an exhausted budget. Keep this generous.
DEFAULT_MAX_OUTPUT_TOKENS = 32768

PERSONAS = """
You are reviewing an engineering design plan as four independent, adversarial critics.
Each persona must file findings independently; do not merge them into one voice.

1. **Tech Lead** — feasibility, dependency reality, runtime cost, operational risk,
   and whether the plan can actually be executed by one engineer in the stated scope.

2. **Design Critic** — schema and API design: are the abstractions load-bearing or
   decorative? Does the type system actually prevent the failure the plan claims it
   prevents, or is the invariant only in prose?

3. **Structural Validator** — internal consistency: does each phase actually gate the
   next? Are there dependency inversions, unreachable acceptance gates, or steps whose
   stated output cannot be produced by the stated mechanism?

4. **Numerics Reviewer** — the physics and arithmetic: roofline model correctness,
   unit consistency, dimensional analysis, cost-model arithmetic, and whether any
   claimed number could be produced by the described method.
""".strip()

OUTPUT_CONTRACT = """
Return ONLY markdown, in exactly this structure and nothing else.

## Verdict
One paragraph. State whether this plan is executable as written: READY, READY-WITH-FIXES,
or NOT-READY, and the single biggest reason.

## Findings

| # | Severity | Persona | Section | Finding | Concrete fix | Falsified by |
|---|---|---|---|---|---|---|

Rules for the findings table:
- `Severity` is exactly one of: BLOCKER, MAJOR, MINOR, NIT.
- `Section` quotes the exact heading or line reference from the plan.
- `Finding` states the defect concretely. No praise, no summary of what the plan does.
- `Concrete fix` is an actionable edit, not a direction to "consider" something.
- `Falsified by` states the observation that would prove the finding wrong. If nothing
  could falsify it, the finding is not a finding — drop it.
- At minimum 6 findings and at most 25. Do not invent findings to fill rows; drop
  weak ones instead.

## Arithmetic audit
A table of every quantitative claim you could check, with `Claim | My recomputation |
Agrees?`. Include the roofline formulas, the cost-model arithmetic, and any unit
conversions. If a number cannot be checked from the plan alone, say so in a row
rather than skipping it.

## Missing from the plan
Bullet list of things a plan at this scope must address and does not. Be specific.
""".strip()


@dataclass
class Transport:
    """One way to reach a Gemini model. Chosen once, then used for every call."""

    name: str  # "ai-studio" | "vertex"
    call: Any  # (_model, _body) -> requests.Response
    describe: str = ""


@dataclass
class ModelProbe:
    model: str
    transport: str
    status: int | None
    error: str = ""
    usable: bool = False


@dataclass
class ReviewResult:
    requested_model: str
    used_model: str
    used_transport: str
    substituted: bool
    probes: list[ModelProbe] = field(default_factory=list)
    text: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    prompt_tokens_est: int = 0


def _fail(message: str, code: int = 1) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def _ai_studio_transport(api_key: str) -> Transport:
    """AI Studio: x-goog-api-key. This is the one that serves gemini-4-neon."""
    import requests

    base = "https://generativelanguage.googleapis.com/v1beta/models"

    def call(model: str, body: dict[str, Any]):
        return requests.post(
            f"{base}/{model}:generateContent",
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=body,
            timeout=600,
        )

    return Transport("ai-studio", call, "Gemini API (AI Studio, GEMINI_API_KEY)")


def _vertex_transport(region: str, project: str | None) -> Transport:
    """Vertex AI via ADC. Falls back here when no API key is configured.

    Credentials are resolved on first call rather than at construction so that a
    missing ADC setup does not break the AI Studio path.
    """
    import requests

    state: dict[str, Any] = {}

    def credentials():
        if "creds" not in state:
            import google.auth
            import google.auth.transport.requests as google_requests

            creds, adc_project = google.auth.default(scopes=SCOPES)
            creds.refresh(google_requests.Request())
            state["creds"] = creds
            state["project"] = project or adc_project
            if not state["project"]:
                raise SystemExit(
                    "no GCP project: pass --project or set a quota project in ADC"
                )
        return state["creds"], state["project"]

    def call(model: str, body: dict[str, Any]):
        creds, resolved_project = credentials()
        host = (
            "aiplatform.googleapis.com"
            if region == "global"
            else f"{region}-aiplatform.googleapis.com"
        )
        url = (
            f"https://{host}/v1/projects/{resolved_project}"
            f"/locations/{region}/publishers/google/models/{model}:generateContent"
        )
        return requests.post(
            url,
            headers={
                "Authorization": f"Bearer {creds.token}",
                "Content-Type": "application/json",
                "x-goog-user-project": resolved_project,
            },
            json=body,
            timeout=600,
        )

    return Transport("vertex", call, f"Vertex AI (ADC, {region})")


def build_transports(region: str, project: str | None) -> list[Transport]:
    """Prefer the API-key transport; it is the only one serving the newest ids."""
    transports: list[Transport] = []
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        transports.append(_ai_studio_transport(api_key))
    transports.append(_vertex_transport(region, project))
    return transports


def _error_message(response) -> str:
    try:
        return str(response.json().get("error", {}).get("message", ""))[:300]
    except Exception:
        return (response.text or "")[:300]


def probe_models(
    transports: list[Transport], candidates: list[str]
) -> list[ModelProbe]:
    """Ask each (transport, candidate) for one token: availability is measured."""
    probes: list[ModelProbe] = []
    for transport in transports:
        for model in candidates:
            body = {
                "contents": [{"role": "user", "parts": [{"text": "ok"}]}],
                "generationConfig": {"maxOutputTokens": 1, "temperature": 0},
            }
            try:
                response = transport.call(model, body)
            except SystemExit:
                raise
            except Exception as exc:
                probes.append(
                    ModelProbe(model, transport.name, None, f"{type(exc).__name__}: {exc}")
                )
                continue

            if response.status_code == 200:
                probes.append(ModelProbe(model, transport.name, 200, usable=True))
            else:
                probes.append(
                    ModelProbe(model, transport.name, response.status_code, _error_message(response))
                )
    return probes


def resolve_model(
    transports: list[Transport], requested: str
) -> tuple[Transport, str, list[ModelProbe], bool]:
    """Return (transport, model, probes, substituted).

    The requested model is tried on every transport before any fallback is
    considered, so a model that exists only on the secondary transport still wins
    over a substitute on the primary.
    """
    chain = [requested] + [m for m in FALLBACK_MODELS if m != requested]
    probes = probe_models(transports, chain)

    best_rank = len(chain)
    best: tuple[Transport, str] | None = None
    for transport in transports:
        for rank, model in enumerate(chain):
            usable = next(
                (
                    p
                    for p in probes
                    if p.model == model and p.transport == transport.name and p.usable
                ),
                None,
            )
            if usable and rank < best_rank:
                best_rank = rank
                best = (transport, model)

    if best is None:
        raise SystemExit(
            "No candidate model is available on any transport. Probes:\n"
            + "\n".join(
                f"  {p.transport:10} {p.model:24} {p.status or 'ERR'}  {p.error}"
                for p in probes
            )
        )

    transport, model = best
    return transport, model, probes, model != requested


def estimate_tokens(text: str) -> int:
    """Cheap upper-bound estimate: ~3.6 chars/token for mixed markdown + code."""
    return int(len(text) / 3.6)


def build_prompt(plan_text: str, extras: dict[str, str]) -> str:
    parts = [
        PERSONAS,
        "",
        "Below is the plan under review. Judge it as written, not as you would",
        "have designed it. Every finding must point at a specific section.",
        "",
        "=== PLAN UNDER REVIEW ===",
        plan_text.strip(),
    ]
    for name, content in extras.items():
        parts += ["", f"=== SUPPORTING CONTEXT: {name} ===", content.strip()[:20000]]
    parts += ["", "=== OUTPUT ===", OUTPUT_CONTRACT]
    return "\n".join(parts)


def call_model(
    transport: Transport, model: str, prompt: str, max_output_tokens: int
) -> tuple[str, dict[str, Any]]:
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": max_output_tokens,
            "temperature": 0.2,
            "topP": 0.95,
        },
    }
    response = transport.call(model, body)
    if response.status_code != 200:
        raise SystemExit(
            f"{model} via {transport.name} returned {response.status_code}: "
            f"{_error_message(response)}"
        )

    payload = response.json()
    candidates = payload.get("candidates") or []
    if not candidates:
        raise SystemExit(
            "response contained no candidates; the prompt may have tripped a safety filter"
        )
    candidate = candidates[0]
    content = candidate.get("content") or {}
    text = "".join(part.get("text", "") for part in content.get("parts", []) or [])
    if not text.strip():
        raise SystemExit(
            f"{model} returned empty text (finishReason={candidate.get('finishReason')!r}). "
            f"If it was MAX_TOKENS, raise --max-output-tokens (currently {max_output_tokens}); "
            "thinking tokens are drawn from the same budget."
        )
    return text, payload.get("usageMetadata", {})


def extract_findings(review_markdown: str) -> list[dict[str, str]]:
    """Pull the findings table rows out of the markdown, losslessly enough to triage."""
    findings: list[dict[str, str]] = []
    header_idx = review_markdown.find("## Findings")
    if header_idx == -1:
        return findings

    section = review_markdown[header_idx:]
    next_header = section.find("\n## ", len("## Findings"))
    if next_header != -1:
        section = section[:next_header]

    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("|") or line.startswith("|---") or "Severity" in line:
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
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


def render_review_file(
    result: ReviewResult, plan_path: Path, region: str, project: str
) -> str:
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        "# Gemini plan review",
        "",
        f"- **Generated:** {now}",
        f"- **Plan:** `{plan_path}`",
        f"- **Transport:** `{result.used_transport}` (region `{region}`, project `{project or '-'}`)",
        f"- **Requested model:** `{result.requested_model}`",
        f"- **Model used:** `{result.used_model}`",
        f"- **Prompt tokens (est.):** ~{result.prompt_tokens_est:,}",
    ]
    if result.usage:
        lines.append(f"- **Usage:** `{json.dumps(result.usage, sort_keys=True)}`")

    if result.substituted:
        reason = next(
            (
                p.error
                for p in result.probes
                if p.model == result.requested_model and not p.usable
            ),
            "not available",
        )
        lines += [
            "",
            f"> **Model substitution.** `{result.requested_model}` was not served on any",
            f"> configured transport, so the review ran on `{result.used_model}` instead.",
            "> Reason given by the API:",
            "> " + (reason.replace("\n", " ")[:400] or "unknown"),
        ]

    lines += [
        "",
        "### Model availability probes",
        "",
        "| Transport | Model | Status | Note |",
        "|---|---|---|---|",
    ]
    for probe in result.probes:
        note = "usable" if probe.usable else (probe.error.replace("|", "/")[:160] or "-")
        lines.append(f"| `{probe.transport}` | `{probe.model}` | {probe.status or 'ERR'} | {note} |")

    lines += ["", "---", "", result.text.strip(), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gemini_review",
        description="Multi-persona design review of a plan via Vertex AI (ADC auth).",
    )
    parser.add_argument("--plan", required=True, help="path to the plan markdown under review")
    parser.add_argument("--out", default="docs/reviews", help="directory for the review artifacts")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"requested model (default {DEFAULT_MODEL})")
    parser.add_argument("--region", default=os.environ.get("VERTEX_REGION", DEFAULT_REGION))
    parser.add_argument("--project", default=None, help="GCP project (default: ADC quota project)")
    parser.add_argument(
        "--context",
        action="append",
        default=[],
        help="extra context file to include (repeatable), e.g. a deck extract or the README",
    )
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument(
        "--dry-run", action="store_true", help="assemble and measure the prompt, call nothing"
    )
    args = parser.parse_args(argv)

    plan_path = Path(args.plan).expanduser()
    if not plan_path.is_file():
        return _fail(f"plan not found: {plan_path}")

    plan_text = plan_path.read_text(encoding="utf-8")
    extras: dict[str, str] = {}
    for raw in args.context:
        path = Path(raw).expanduser()
        if path.is_file():
            extras[path.name] = path.read_text(encoding="utf-8", errors="replace")
        else:
            print(f"warning: context file not found, skipping: {path}", file=sys.stderr)

    prompt = build_prompt(plan_text, extras)
    prompt_tokens = estimate_tokens(prompt)
    print(f"plan: {plan_path}  ({len(plan_text):,} chars, ~{estimate_tokens(plan_text):,} tok)")
    print(f"prompt assembled: ~{prompt_tokens:,} tokens ({len(extras)} context file(s))")

    if args.dry_run:
        print("\n--- prompt preview (first 1200 chars) ---")
        print(prompt[:1200])
        print("\ndry run: no API call made")
        return 0

    credentials_probe = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    transports = build_transports(args.region, args.project)
    print(
        "transports: "
        + ", ".join(t.describe for t in transports)
        + ("" if credentials_probe else "  (no GEMINI_API_KEY; using ADC)")
    )

    transport, model, probes, substituted = resolve_model(transports, args.model)
    if substituted:
        failed = [
            p for p in probes if p.model == args.model and not p.usable
        ]
        detail = "; ".join(
            f"{p.transport}: {p.status or 'ERR'}" for p in failed
        ) or "not listed"
        print(
            f"WARNING: '{args.model}' is not available ({detail}); "
            f"reviewing with '{model}' instead.",
            file=sys.stderr,
        )
    print(f"model: {model}  transport: {transport.name}  region: {args.region}")

    text, usage = call_model(transport, model, prompt, args.max_output_tokens)

    result = ReviewResult(
        requested_model=args.model,
        used_model=model,
        used_transport=transport.name,
        substituted=substituted,
        probes=probes,
        text=text,
        usage=usage,
        prompt_tokens_est=prompt_tokens,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
    # Key the artifact on the spec's own directory so reviewing several specs on
    # the same day cannot overwrite an earlier review.
    spec_slug = plan_path.parent.name or plan_path.stem
    base = f"gemini-review-{spec_slug}-{stamp}"
    review_path = out_dir / f"{base}.md"
    findings_path = out_dir / f"{base}.findings.json"

    review_path.write_text(
        render_review_file(result, plan_path, args.region, args.project or ""),
        encoding="utf-8",
    )
    findings = extract_findings(text)
    findings_path.write_text(
        json.dumps(
            {
                "plan": str(plan_path),
                "requested_model": args.model,
                "used_model": model,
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
        ordered = ", ".join(f"{k}={v}" for k, v in sorted(by_severity.items()))
        print(f"severity: {ordered}")

    blockers = [f for f in findings if f["severity"] == "BLOCKER"]
    if blockers:
        print("\nBLOCKERS:")
        for finding in blockers:
            print(f"  - [{finding['persona']}] {finding['finding'][:150]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
