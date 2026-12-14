# Steering — the four principles, each with the failure it prevents

1. **Measured or labelled.** *Prevents:* a vendor datasheet entering a frontier as if we had run it.
   Concretely: `provenance` is a required field, `min_trust` folds inputs, and a `measured` record with no
   `source` is rejected by a validator.

2. **Fail closed with a named reason.** *Prevents:* an empty frontier with no explanation.
   Concretely: `LoweringMissError` names the reason and the candidates; `EtlNotEngaged` names
   `no_rows_loaded` / `missing_columns`; `CliError` carries an exit code. A bare `False` or a `0.0` where a value
   is missing is a defect, not a default.

3. **Delegate, never re-implement.** *Prevents:* a second source of truth for a vendor's own vocabulary.
   Concretely: backends come from `targets/backends.py`, kernel identity from distribution metadata,
   quantisation from `QuantId`, and a lowering plugin may *name* a technique but only calibration may move a dial.

4. **A gap must name itself.** *Prevents:* silent scope reduction (the most expensive defect in this repo's
   history: a `1e-9` edge plan that looked like a number).
   Concretely: `simulate` reports every skipped candidate with the engine's own reason; a red gate stays red
   until a test holds the property; a rejected alternative in `DECISIONS.md` says *why*.
