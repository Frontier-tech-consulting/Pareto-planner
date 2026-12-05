#!/usr/bin/env python3
"""Code review through Gemini with an explicit thinking level.

Reuses ``tools/gemini_review.py`` for transport selection and honest model
resolution, but reviews a **git diff** instead of a design plan, and uses the
``requesting-code-review`` reviewer template (Strengths / Issues by severity /
Recommendations / Assessment).

Usage
-----
    uv run python tools/gemini_code_review.py \
        --diff /tmp/pr19.diff \
        --description "..." \
        --requirements /tmp/pr19-requirements.md \
        --model gemini-4-neon --thinking medium \
        --out docs/reviews/
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gemini_review import (  # noqa: E402
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_REGION,
    _error_message,
    build_transports,
    estimate_tokens,
    resolve_model,
)

DEFAULT_MODEL = "gemini-4-neon"

REVIEWER_PROMPT = """\
You are a Senior Code Reviewer with expertise in software architecture, design
patterns, and best practices. Your job is to review completed work against its
plan or requirements and identify issues before they cascade.

## What Was Implemented

{description}

## Requirements / Plan

{requirements}

## Diff Under Review

```diff
{diff}
```

## The spec is a vision document

The spec says what the software must do. It does not enumerate every input,
environment, or condition the software will meet. For behavior the spec is
silent on, judge by what a reasonable person using this software would expect: a
reasonable person's expectation is a requirement, and a spec's silence is not
permission. Grade such findings by their effect on that person, not by whether
the spec mentions the trigger.

## Declined to judge

Before your verdict, list every behavior you considered and set aside as outside
the plan or spec, one line each, with the reason. Nothing you set aside is
dropped silently. An empty list means you set nothing aside.

## Read-Only Review

Your review is read-only. The diff is supplied above; do not ask for the working
tree and do not mutate anything.

## You Do Not Dispatch Subagents

Do all of this review yourself. Never spawn a subagent to review part of the
diff, and never spawn another reviewer for a second opinion. If the diff feels
too large for one pass, review it in passes yourself and say so in your report.

## What to Check

**Plan alignment:** does the implementation match the requirements? Are
deviations justified improvements or problematic departures? Is all planned
functionality present?

**Code quality:** clean separation of concerns; proper error handling; type
safety; DRY without premature abstraction; edge cases handled.

**Architecture:** sound design decisions; reasonable scalability and
performance; security concerns; clean integration with surrounding code.

**Testing:** tests verify real behavior, not mocks; edge cases covered;
integration tests where they matter.

**Production readiness:** migration strategy if a schema changed; backward
compatibility; documentation; no obvious bugs.

## Calibration

Categorize issues by actual severity. Not everything is Critical. Acknowledge
what was done well before listing issues — accurate praise helps the implementer
trust the rest of the feedback. Flag significant deviations from the plan
specifically. If you find issues with the plan itself rather than the
implementation, say so.

## Output Format

### Strengths
[What's well done? Be specific, with file:line references.]

### Declined to judge
[One line per behavior set aside, with the reason. Empty list if none.]

### Issues

#### Critical (Must Fix)
[Bugs, security issues, data loss risks, broken functionality]

#### Important (Should Fix)
[Architecture problems, missing features, poor error handling, test gaps]

#### Minor (Nice to Have)
[Code style, optimization opportunities, documentation polish]

For each issue: file:line reference, what's wrong, why it matters, how to fix.

### Recommendations
[Improvements for code quality, architecture, or process.]

### Assessment
**Ready to merge?** [Yes | No | With fixes]
**Reasoning:** [1-2 sentence technical assessment.]

## Critical Rules

DO: categorize by actual severity; be specific (file:line); explain WHY each
issue matters; acknowledge strengths; give a clear verdict.
DON'T: say "looks good" without checking; mark nitpicks as Critical; give
feedback on code you did not read; be vague; avoid a clear verdict.
"""


def build_prompt(description: str, requirements: str, diff: str) -> str:
    return REVIEWER_PROMPT.format(
        description=description.strip(),
        requirements=requirements.strip(),
        diff=diff.strip(),
    )


def call_with_thinking(
    transport, model: str, prompt: str, thinking: str, max_output_tokens: int
) -> tuple[str, dict]:
    generation: dict = {
        "maxOutputTokens": max_output_tokens,
        "temperature": 0.2,
        "topP": 0.95,
    }
    if thinking:
        generation["thinkingConfig"] = {"thinkingLevel": thinking}

    response = transport.call(
        model,
        {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": generation,
        },
    )
    if response.status_code != 200:
        raise SystemExit(
            f"{model} via {transport.name} returned {response.status_code}: "
            f"{_error_message(response)}"
        )

    payload = response.json()
    candidates = payload.get("candidates") or []
    if not candidates:
        raise SystemExit("response contained no candidates; a safety filter may have fired")
    candidate = candidates[0]
    if candidate.get("finishReason") == "MAX_TOKENS":
        raise SystemExit(
            f"{model} returned a truncated review; raise --max-output-tokens."
        )
    text = "".join(
        part.get("text", "") for part in (candidate.get("content") or {}).get("parts", []) or []
    )
    if not text.strip():
        raise SystemExit(
            f"{model} returned empty text (finishReason={candidate.get('finishReason')!r}); "
            "thinking tokens share the output budget — raise --max-output-tokens."
        )
    return text, payload.get("usageMetadata", {})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gemini_code_review")
    parser.add_argument("--diff", required=True, help="file containing the unified diff")
    parser.add_argument("--description", default="", help="brief summary of what was built")
    parser.add_argument("--description-file", default=None)
    parser.add_argument("--requirements", default=None, help="requirements/plan markdown file")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--thinking", default="medium", choices=["", "low", "medium", "high"])
    parser.add_argument("--region", default=os.environ.get("VERTEX_REGION", DEFAULT_REGION))
    parser.add_argument("--project", default=None)
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--out", default="docs/reviews")
    parser.add_argument("--slug", default="pr19")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    diff_path = Path(args.diff).expanduser()
    if not diff_path.is_file():
        print(f"error: diff not found: {diff_path}", file=sys.stderr)
        return 1
    diff = diff_path.read_text(encoding="utf-8", errors="replace")

    description = args.description
    if args.description_file:
        description = Path(args.description_file).expanduser().read_text(encoding="utf-8")
    requirements = ""
    if args.requirements:
        requirements = Path(args.requirements).expanduser().read_text(encoding="utf-8")

    prompt = build_prompt(description, requirements, diff)
    print(f"diff: {len(diff):,} chars, ~{estimate_tokens(diff):,} tok")
    print(f"prompt: ~{estimate_tokens(prompt):,} tok | model={args.model} thinking={args.thinking or 'off'}")

    if args.dry_run:
        print(prompt[:1500])
        return 0

    transports = build_transports(args.region, args.project)
    transport, model, probes, substituted = resolve_model(transports, args.model)
    if substituted:
        print(f"WARNING: '{args.model}' unavailable; using '{model}'", file=sys.stderr)
    print(f"model: {model} via {transport.name}")

    text, usage = call_with_thinking(
        transport, model, prompt, args.thinking, args.max_output_tokens
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
    base = f"gemini-code-review-{args.slug}-{stamp}"
    review_path = out_dir / f"{base}.md"

    header = [
        "# Gemini code review",
        "",
        f"- **Generated:** {dt.datetime.now(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"- **Diff:** `{diff_path}` ({len(diff):,} chars)",
        f"- **Transport:** `{transport.name}` (region `{args.region}`)",
        f"- **Requested model:** `{args.model}`",
        f"- **Model used:** `{model}`",
        f"- **Thinking level:** `{args.thinking or 'off'}`",
        f"- **Prompt tokens (est.):** ~{estimate_tokens(prompt):,}",
    ]
    if usage:
        header.append(f"- **Usage:** `{json.dumps(usage, sort_keys=True)}`")
    if substituted:
        header.append("")
        header.append(f"> **Model substitution:** requested `{args.model}`, ran `{model}`.")
    header += ["", "---", "", text.strip(), ""]
    review_path.write_text("\n".join(header), encoding="utf-8")

    print(f"review written: {review_path}")
    print(f"usage: {json.dumps(usage, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
