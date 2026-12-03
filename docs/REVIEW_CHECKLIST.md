# REVIEW_CHECKLIST — offline design review

The offline fallback for `tools/gemini_review.py`. Use it when the Vertex API is
unreachable or unauthenticated, so the review gate degrades to a static review
instead of blocking the build.

Record the outcome in `DECISIONS.md` with the date, and note that the review was
completed manually rather than by a model.

---

## How to use

Answer every question against the plan document, not against what the plan
*intends*. A question answered "yes" without a pointer to the section that proves
it counts as unanswered.

For each defect found, record: severity (BLOCKER / MAJOR / MINOR / NIT), the
section, the concrete fix, and **what observation would falsify the finding**. If
nothing could falsify it, it is a preference rather than a defect — drop it.

---

## 1 · Tech Lead — feasibility and operational reality

- [ ] Is the scope executable by the stated team size, or does it bundle several
      independent projects? Name each bundle.
- [ ] Does every phase name its dependency, and is that dependency scheduled
      earlier?
- [ ] Which step is most likely to overrun, and what is the fallback if it does?
- [ ] Does the plan require credentials, paid APIs, or hardware that has not been
      verified as available? Was availability *measured*, or assumed?
- [ ] Can each phase be stopped after completion and still leave working code?

## 2 · Design Critic — schemas and abstractions

- [ ] For each invariant the plan claims to enforce: is it enforced by a type,
      a validator, or a test — or only by prose? Prose invariants are future bugs.
- [ ] Is each new abstraction used at least twice? If once, is it justified?
- [ ] Do defaults hide missing values, or do they force a decision?
- [ ] Is there a field that can hold two meanings depending on context?
- [ ] Are units carried in names or types everywhere a quantity appears?

## 3 · Structural Validator — internal consistency

- [ ] Does every acceptance gate name a command that can actually be run?
- [ ] Is there a dependency cycle between phases?
- [ ] Does any step produce an artifact that a later step consumes but cannot
      actually construct from the stated inputs?
- [ ] Are the non-goals consistent with the acceptance gates (no gate tests a
      non-goal)?
- [ ] Does the plan have a defined behaviour when required evidence is absent?

## 4 · Numerics Reviewer — physics and arithmetic

- [ ] Check every formula for dimensional consistency (units in = units out).
- [ ] Recompute every worked example by hand and compare to the stated result.
- [ ] For each model: state the regime where it is valid and where it breaks.
- [ ] Do memory-bound formulas account for the full working set actually read per
      step, including batch and context dimensions?
- [ ] Are quantile assumptions (p50 → p95) labelled as assumptions rather than
      measurements?
- [ ] Does any number appear that the described method could not produce?

---

## Verdict

State one of: **READY**, **READY-WITH-FIXES**, **NOT-READY** — and the single
biggest reason. Then list accepted fixes, and re-check them before implementation
begins.
