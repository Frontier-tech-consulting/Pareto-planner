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

## Review register

Every time-dependent review lives here, in one table, so a reader does not have to reconstruct the story from
prose. The last column is the owner's: a review is not closed until it is signed off by a human.

| # | Date | Reviewer | Scope | Findings | Disposition | Human sign-off |
|---|---|---|---|---|---|---|
| R1 | 2026-12-09 | `gemini-4-hydrogen`, flex, medium | draft `SPEC.md` + `docs/l0-isa-design-review.md` | 16 (2 blocker-blocking pairs, 9 major, 5 minor) | **all accepted, none waived**; fixed before indexing | ☐ |
| R2 | 2026-12-09 | `gemini-4-hydrogen`, flex, medium | delivered gates + document + the two code changes they drove | 9 (4 blocker, 3 major, 2 minor) | **all accepted**; fixed in PR #52, each with a regression test | ☐ |
| R3 | 2026-12-09 | `gemini-4-neon`, flex, medium | `specs/02-zml-llmd-benchmark/SPEC.md` — its nine inline TODO notes | 9 (one per TODO) | applied in PR #55; recorded in Spec 02's own decision log | ☐ |

**What the reviews changed, in one line each:** R1 turned the document's path gate into a real one and moved
`LoweredPlan`'s ownership back to Spec 13; R2 found a scanner that missed three escape forms and a distribution
check that applied to only two of five packages; R3 refuted "some tasks are already done" (all S1..Sn are unbuilt)
and rejected a HIP shim with a reason.

**Findings are not tracked here individually.** Each one is either fixed with a test (R1, R2), applied (R3), or
recorded as rejected with the reason in the decision entries above. A finding with no home is the failure mode this
register exists to prevent.
