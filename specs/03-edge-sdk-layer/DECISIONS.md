# DECISIONS — Edge & Mobile SDK layer (Spec 03)

Append-only. Each entry: date, decision, rationale, alternatives rejected.

## 2026-12-05 — An empty env value is unset, not a token

**Context.** `load_qai_hub_token()` resolved `QAI_HUB_API_TOKEN` then
`QUALCOMM_API_KEY` from the process environment and then from `.env`. In the
`.env` path it returned the first matching key even when its value was empty, so
a template copied with `QAI_HUB_API_TOKEN=` (blank) and only `QUALCOMM_API_KEY`
filled returned `""` and never reached the alias. Raised in the Copilot review of
PR #22.

| Decision | Rationale | Rejected alternative |
|---|---|---|
| **Skip empty values in the `.env` scan; only a non-empty value resolves** | A key present with an empty value is *declared but unset* — the same state as an absent key. Returning `""` makes the alias unreachable and hands the caller a falsy token it would treat as "no token" anyway | Documenting "delete the primary line when using the alias" — it pushes a footgun onto every user of the template |
| **The process environment still wins over `.env`** | Unchanged from before; the fix only removes the empty-value shadow | — |

**Test:** `test_load_qai_hub_token_skips_empty_values_and_prefers_primary`
(`tests/test_qai_hub_runner.py`): empty primary + set alias ⇒ alias; both set ⇒
primary; all empty ⇒ `None`; process env beats the file.
