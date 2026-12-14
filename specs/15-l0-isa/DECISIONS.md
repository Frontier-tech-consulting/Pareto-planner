# DECISIONS — Spec 15 (L0/ISA contract)

DRAFT, uncommitted. Append-only once indexed. Each entry: date, decision, rationale, alternatives rejected.

## 2026-12-09 — the L0/ISA layer gets a contract spec, not only a document

**Decision.** Ticket #16 asked for `docs/l0-isa-design-review.md`. That document exists now (draft), but it is not
enough on its own: the vocabulary every other spec keys on (`ISA`, `ISATarget`, `RuntimeBackend`, `QuantId`,
kernel-package identity) had no owner, so a change to it had no gates. Spec 15 owns the vocabulary and makes the
document one of its gates.

**Rationale.** Four neighbours already depend on the vocabulary — 01 writes kernels for it, 02 benchmarks engines
across it, 03 probes it at the edge, 13 consumes its lowering seam — and none of them can change it safely.
`specs/00-core/DECISIONS.md` row 5 had *reclassified* the L0/ISA document as post-hoc precisely because it had been
treated as an architecture-locking gate without gates. A contract with gates inverts that: the document is
evidence, the gates are the contract.

**Alternatives rejected.** *Document only* (nothing fails when someone adds an ISA with no backend — that is how
the current drift happened). *Fold into 00-core §2* (00-core is cross-cutting and indexed as `IMPLEMENTED`; a new
layer's gates inside it would make its gate count meaningless). *Fold into Spec 02* (Spec 02 is about
benchmarking engines; the vocabulary must exist before any benchmark names it).

## 2026-12-09 — review triage (`gemini-4-hydrogen`, medium thinking, flex tier)

Review of the first draft returned 1 BLOCKER pair and 13 findings. Every one was checked against the drafts and
the code. **`CHANGES REQUIRED`**, and the drafts were revised before this file was written.

| # | Sev | Finding | Verdict | What changed |
|---|---|---|---|---|
| 1 | BLOCKER | the intro and §2 still claimed `LoweredPlan`, although §7/§8.1 assign its fields to Spec 13 | **ACCEPT** — the §2 row did contradict the boundary | §2 now claims the protocol/registry totality and the `ResolutionVerdict`; `LoweredPlan` and `stage_efficiencies()` removed |
| 2 | MAJOR | `Home:` claimed `stage intent`, which §7 says is Spec 13's | **ACCEPT** | `Home:` names only `standards/kernel_backends.py` |
| 3 | MAJOR | `gpu_adapters.py` owned but ungated | **ACCEPT** — owning a module without a gate is unverified scope | new gate `G-isa-adapters-declared-only` (red: the test does not exist yet) |
| 4 | MINOR | three specs claim `L0` | **ACCEPT** | layer is now `L0 (vocabulary contract — distinct from 01's L0 authoring)` |
| 5 | MAJOR | `G-isa-vocabulary-backends` demanded probes *and* backends; the cited test only covers backends | **ACCEPT** | split into `G-isa-vocabulary-backends` (✅) and `G-isa-probe-coverage` (red) — the property holds today *by coincidence* |
| 6 | BLOCKER | `G-isa-no-vendor-branch`'s cited test proves extensibility, not the absence of a branch | **ACCEPT — the most important finding.** `if target.vendor == "nvidia"` inside `simulate/` would pass it | the plugin test is relabelled `G-isa-extensibility` (✅); `G-isa-no-vendor-branch` is red and requires a static scan |
| 7 | MINOR | distribution gate is `flash-attn`-specific | **ACCEPT (partial)** — kept green, with the generalisation recorded as pending work in the row |
| 8 | MAJOR | `G-isa-totality` cites a missing-wheel test but claims three cases | **ACCEPT** | gate is red; the two unasserted cases are named |
| 9 | MAJOR | `G-isa-provenance` claimed more than the test, and §3 referenced a gate by number that does not exist | **ACCEPT** | the dangling reference is gone; the gate states the rule for *every* tier above `unverified` |
| 10 | MAJOR | the fabricated-measurement gate claimed adapter coverage the test lacks | **ACCEPT** | split into `G-isa-probe-not-measured` (✅) and `G-isa-adapters-declared-only` (red) |
| 11 | BLOCKER | §4 said "6 of 8 gates green" under a table with 7 ✅ and 1 ⛔ | **ACCEPT — a plain arithmetic error** | the table is rebuilt (11 gates) and the prose is **computed** from it, not written by hand; a check in this repo's style would assert the two agree |
| 12 | MAJOR | the document said seam rows are marked and no row lacks a path, while no row was marked and one had `—` | **ACCEPT** | three row kinds are now defined (`path` / `seam only` / `not built`) and applied; the last bare dash is a marker |
| 13 | MAJOR | "paged attention in `llmd`" misattributes vLLM's mechanism to `llmd`'s router | **ACCEPT** | the row names both mechanisms and says which is whose |
| 14 | MAJOR | §0 said nothing is quoted as a measurement while §2 quoted DFlash's "up to 10×" | **ACCEPT** | §0 says nothing is *adopted as one of our numbers*; the figure stays attributed to them |
| 15 | MINOR | `tools/probe_*` is a glob, not a path; `deterministic_id` "makes reruns byte-identical" overclaims | **ACCEPT** | a concrete file is named; the claim is now "keys identical configurations", which is what it does |
| 16 | MINOR | llama.cpp attributions: `src/llama-*.cpp` is now `src/models/*.cpp`; "packing our own container" is a strawman; `llama_kv_cache_seq_*` ≠ slot reuse | **ACCEPT** | all three corrected; where I could not verify a path from here, the row says "formerly" rather than asserting |

**Rejected:** none. The review's most valuable finding is #6: a gate that *looked* green while the property it
named could be violated. Finding #11 is the second most valuable — an arithmetic error in the one paragraph that
argues the spec is honest.

**Consequence recorded for the index.** At 6/11 green the status can only be `IN PROGRESS`; the ladder forbids
`IMPLEMENTED` with a red gate. The five red gates are the ticket's actual work.

## 2026-12-09 — cross-spec check found a defect in a neighbour, not fixed here

Spec 02 §3.1 names four target keys that do not exist (`cpu/x86-avx512`, `cpu/arm-neon`, `qualcomm/hexagon-npu`,
`nvidia/hopper-h100`); the registry has `generic/x86-avx512`, `generic/arm-neon`,
`qualcomm/snapdragon-8gen3-adreno-750`, `nvidia/hopper-h100-sxm`. Four of four are wrong.

**Decision.** Record it in Spec 15 §8 and **do not edit Spec 02 from this ticket**. Spec 02 owns that file, and a
drive-by edit in another spec's document is how two specs start disagreeing quietly. Proposed follow-up (needs its
own line in Spec 02's `DECISIONS.md`): correct the four keys, and add a gate there that every target key a spec
table names resolves against `TARGETS`.

**Alternatives rejected.** *Fix it while here* (unreviewed edit to another spec's source of truth). *Ignore it*
(a reader following the table lands nowhere, which is the state this whole ticket exists to end).

## 2026-12-09 — proposed cross-spec gate, scoped to registry data only

**Proposal.** A CI check that every **target/backend/ISA/quant key** a non-ROADMAP spec names resolves in code.

**Why scoped to data keys.** Names of functions and modules are legitimately aspirational in a spec written ahead
of its implementation; *data keys* are not — a target key either exists in `TARGETS` or the spec is wrong. The
review warned that naive backtick scanning hits prose (`arch_ready`, `prefill/decode`) and roadmap specs that
deliberately name unbuilt things; restricting to table cells and to the four key namespaces avoids both.

**Cost, honestly.** It breaks Spec 02 on day one (four keys), and it needs a waiver mechanism for roadmap rows.
Whether it is worth a script is a decision for the owner, not something to slip into this ticket.

## 2026-12-09 — indexed as `IN PROGRESS 6/11` (option A), not held until green

**Decision.** The spec is added to `specs/README.md` now, status `IN PROGRESS`, gates `6/11`, layer
`L0 (vocabulary contract)`.

**Why now rather than after the red gates close.** The ladder's rule is narrow and specific: a spec may not be
stamped `IMPLEMENTED` while a gate is red — `tools/check_spec_index.py` enforces exactly that and nothing more.
`IN PROGRESS` with red gates is the ordinary state of work in flight (01, 02, 13 and 14 sit there today).
Holding the index row would have left the vocabulary untracked while the five red gates were built, which is the
state this ticket exists to end.

**Verified, not assumed.** The rule was tested in a scratch copy of `tools/` + `specs/` before touching this
repository: `IN PROGRESS | 6/11` passes the checker; flipping the same row to `IMPLEMENTED | 11/11 ✅` fails with
one violation per red gate. So the sentence "index it only after the red gates are green" — which appeared in an
earlier draft of §6 — was wrong, and is replaced by the accurate rule: the *status* waits, the *row* does not.

**Alternatives rejected.** *Hold the row until 11/11* (untracked work, and the five red gates are the whole point
of the ticket). *Index as `IMPLEMENTED (core)` with the red gates deferred in prose* (the checker strips that:
`IMPLEMENTED (core)` still demands every current gate ✅, and deferral must be named in a Non-goals/Out-of-scope
heading — using it here would be a status upgrade without evidence, the one thing this repository forbids).

**What flips to `IMPLEMENTED`.** When `G-isa-probe-coverage`, `G-isa-no-vendor-branch`, `G-isa-totality`,
`G-isa-adapters-declared-only` and `G-isa-review-documented` are green, the index cell becomes `11/11 ✅` and the
SPEC header `IMPLEMENTED`. Nothing else changes.

## 2026-12-09 — second review (`gemini-4-hydrogen`, medium, flex): 4 blockers, 3 majors, 2 minors — all fixed

The deliverable was reviewed **after** its gates went green, on the principle that a gate closing is a claim, not
a proof. Nine findings, all verified against the code, all accepted.

| # | Sev | Finding | Verdict | Fix |
|---|---|---|---|---|
| 1 | BLOCKER | the review document had a **stray broken table row** (a fragment beginning `— **adopted**`), and **7 of its 11 repo paths were unprefixed** (`targets/backends.py`), so the path gate's regex never checked them | **ACCEPT** — the gate was checking 4 paths and claiming all | row repaired; every path prefixed; the gate's regex now includes `tools/` |
| 2 | BLOCKER | the distribution check was scoped to import-name **collisions**, so `flashinfer`, `triton` and `torch-sdpa` still resolved by import name — the opposite of §2/§4's claim | **ACCEPT.** The first attempt at this fix broke four tests, and I scoped the check instead of fixing the tests. That was backwards: a guarantee that holds *sometimes* is not a guarantee | check enforced for **every** declared distribution; the four plugin tests now inject `version_lookup` (already a constructor parameter, so plumbing cost nothing) |
| 3 | BLOCKER | the SPEC header said the status "flips to `IMPLEMENTED` in this PR" while it stayed `IN PROGRESS`; `G-isa-distribution` was marked ✅ with a *pending generalisation* note | **ACCEPT** | header now states why `IN PROGRESS` is deliberate; the distribution gate's note is gone because the generalisation test exists |
| 4 | MAJOR | the vendor-branch scan missed `match`/`case`, vendor-keyed dispatch dicts, and a dotted `targets.ISA.CUDA` | **ACCEPT — and the dotted form escaped my first fix too**, until its own negative test caught it | scanner now walks the whole attribute chain and inspects `MatchValue` and `Dict` keys; the negative test plants all three |
| 5 | MAJOR | `GpuAdapterSpec.status` was an untyped `str` with a default, so `"bogus"` was accepted; the gate only blacklisted `measured`/`modelled` | **ACCEPT** | typed as `Provenance` (the trust lattice), so a typo cannot be stored; the default stays the weakest tier, with the reason stated |
| 6 | MAJOR | the totality test used **one** target and **one** backend | **ACCEPT** — it proved nothing about NPU, Metal, or a below-envelope device, which are the cases the gate names | loops the whole `TARGETS × BACKENDS × StageIntent × plugin` matrix |
| 7 | MINOR | probe coverage checked key membership, so a non-callable stub would pass | **ACCEPT** | asserts `callable(PROBES[member])` |
| 8 | MINOR | the "no measurement claimed" check matched prose substrings, so a rewording would break it and a real claim elsewhere would pass | **ACCEPT** | derives from `TARGETS`: if a target ever becomes `measured`, the document must name it |
| 9 | MINOR | the document still said "DRAFT FOR REVIEW — not committed", and one row mixed a `not built` marker with a Spec 13 path | **ACCEPT** | header states it is delivered; the KV row now separates *what we do not build* from *where Spec 13's equivalent lives* |

**Rejected:** none. Findings 1 and 4 are the two I would have missed: a stray line in a table, and a scanner that
caught two of the three escape forms I tested. Both are exactly what a second pair of eyes is for.

**Consequence recorded.** The review cost ~15 k prompt tokens on flex; it found a gate that checked 4 of 11 paths
and a scanner that missed a dispatch table. Neither is visible from a green CI run.
