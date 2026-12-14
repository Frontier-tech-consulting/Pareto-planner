# Steering — the conventions that are mechanically enforced

Every rule here has a checker, because an unenforced convention is a preference. If you cannot name the check,
the rule does not belong in this file.

| Rule | Check | Where |
|---|---|---|
| Every commit names an **open** ticket; `main` only accepts PR merges | `tools/check_commit_tickets.py` | `.githooks/pre-push` + CI `process` |
| Every number is labelled `measured` / `modelled` / `vendor_claim` | `tools/check_provenance_honesty.py` | CI static gate |
| Spec status, gate count and the gate table agree | `tools/check_spec_index.py` | CI static gate |
| No vendor/ISA branch inside `simulate/` or `planner/` | `tools/check_no_vendor_branches.py` | CI static gate |
| Units live in field names (`_ms`, `_gb`, `_tok_s`, `_usd_per_1m_tokens`) | review + `G-honesty` | `CONTRIBUTING.md` |
| No silent defaults: a missing value fails closed with a **named** reason | review; `LoweringMissError`, `EtlNotEngaged`, `CliError` are the pattern | `CONTRIBUTING.md` |
| A predicate (`supports()`) is total: `False`, never an exception | `tests/targets/test_isa_contract.py` | Spec 15 `G-isa-totality` |
| Tests assert exit codes, not output substrings | review; `tests/planner/*` show the pattern | — |

## The three habits that produced the most defects (all found by review)

1. **A test that cannot fail.** `f(f⁻¹(y)) == y` was reported as "0.18 % agreement with vLLM". Before citing a
   number as validation, ask what would make the test fail.
2. **A gate that checks less than it claims.** The review-document gate checked 4 of 11 paths because the regex
   only matched prefixed ones.
3. **A scope that quietly narrowed.** A `cloud_opex` cost returned `0.0` instead of `None`, so unpriced records
   won frontiers. Absent is not zero.
