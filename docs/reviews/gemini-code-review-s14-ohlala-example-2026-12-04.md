# Gemini code review

- **Generated:** 2026-12-04T17:21:53Z
- **Diff:** `/tmp/s14.diff` (42,517 chars)
- **Transport:** `ai-studio` (region `global`)
- **Requested model:** `gemini-4-neon`
- **Model used:** `gemini-4-neon`
- **Thinking level:** `medium`
- **Prompt tokens (est.):** ~13,648
- **Usage:** `{"candidatesTokenCount": 2959, "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 2959}], "promptTokenCount": 15459, "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 15459}], "serviceTier": "standard", "thoughtsTokenCount": 8727, "totalTokenCount": 27145}`

---

### Strengths
- **Honesty discipline over synthetic placeholders**: Refusing to fabricate `provenance="measured"` rows when no Spec 01 `l0_evidence.jsonl` exists yet (`paretoplanner/examples/ohlala-kernel-example/emit_l0.py:13-18`, `49-67`) is the right engineering instinct for an evidence-first tool.
- **Two real product bugs caught and fixed alongside the extraction**:
  - Enforcing `ir_spill_count == 0` in `validate_l0_evidence_gate` (`paretoplanner/src/paretoplanner/evidence/l0_import.py:210-217`) closes a real validation gap with a clear docstring explaining the v0.1 blanket-zero policy.
  - Forcing `is_exact_target=False` on modelled records via non-mutating `model_copy` (`paretoplanner/src/paretoplanner/simulate/engine.py:363-368`) fixes a genuine provenance-honesty bug on `edge-mac-lite.yaml`.
- **Real subprocess CLI tests**: `paretoplanner/tests/test_example_ohlala.py` exercises `emit_l0.py` end-to-end as a subprocess rather than mocking it, and verifies that the vendored benchmark markdown actually contains the headline numbers cited in the README (`test_example_ohlala.py:104-114`).
- **Clean decoupling of `test_real_ohlala_benchmarks.py`**: Moving `OHLALA_RESULTS` to `examples/ohlala-kernel-example/results` (`paretoplanner/tests/test_real_ohlala_benchmarks.py:37-38`) removes the sibling-repo dependency for the benchmark suite.

### Declined to judge
- `tests/test_l0_import.py` (Subtask 4): not part of this diff, so I could not verify directly whether it already had no sibling-tree path assumption.
- Other `dev.runtime_stack()` call sites in `src/paretoplanner/simulate/engine.py`: outside the diff hunks provided, so I could not verify whether any other modelled-record path also inherits `is_exact_target`.
- Live GPU re-measurement of Spec 01 kernels (`rmsnorm`, `flash_attn`) on Modal: explicitly out of scope per the ticket.
- The benchmark numbers and prose in `results/mamba3-mimo-benchmark.md` and `results/egm-loop-spec01.md`: vendored artifacts moved from the kernel repo, not newly authored code.

### Issues

#### Critical (Must Fix)
1. **`emit_l0.py` writes gate-failing records to `--out` before evaluating `G-evidence`** (`paretoplanner/examples/ohlala-kernel-example/emit_l0.py:107-112`)
   - **What's wrong**: `import_l0_jsonl(path, store, skip_failed=args.skip_failed)` appends records directly to `args.out` *before* `validate_l0_evidence_gate(records)` runs on line 112.
   - **Why it matters**: If a consumer runs `emit_l0.py --jsonl bad.jsonl --out evidence.jsonl` on a file containing a 7-spill row, `emit_l0.py` exits `1` saying `G-evidence failed`, yet the failing row has already been persisted into the planner's `evidence.jsonl` store. A gate that fails *after* mutating the target store defeats the purpose of gating.
   - **How to fix**: Always import into the scratch store first, run `validate_l0_evidence_gate(records)`, and only persist to `EvidenceStore(args.out)` when `gate.passed` is `True` (and set `"store": str(args.out)` only if actually written). Add a subprocess test in `test_example_ohlala.py` verifying that a gate-failing run exits `1` and does not create/append to `--out`.

#### Important (Should Fix)
1. **Unacknowledged spec deviation on Acceptance Criterion #3, Outcome, and Subtask 5** (`paretoplanner/examples/ohlala-kernel-example/emit_l0.py:70-76,99-102`)
   - **What's wrong**: The ticket's Acceptance Criterion #3 requires `uv run python examples/ohlala-kernel-example/emit_l0.py` to print the emitted record count, and the Outcome/Subtask 5 state that this directory alone emits L0 `EvidenceRecord`s from its own `results/` dir. In this commit, invoking `emit_l0.py` with no arguments (or with `--results examples/ohlala-kernel-example/results/`) exits `2` with no record count, because no `l0_evidence.jsonl` exists in `results/` and `_resolve_jsonl` has no default path.
   - **Why it matters**: The commit checks off all ticket criteria while quietly altering the verification command in the commit message (`--jsonl <row>`). The implementer's refusal to synthesize `provenance="measured"` rows is principled — the underlying conflict is in the ticket itself (Spec 01 iterations in `results/egm-loop-spec01.md` are still `pending`, so no real `rmsnorm`/`flash_attn` JSONL exists yet). That conflict needs to be resolved explicitly rather than silently bypassed.
   - **How to fix**: Either (a) explicitly amend ticket #1's Outcome and Acceptance Criterion #3 to specify the exit-2 contract until real Spec 01 measurements land (and default `--results` to `Path(__file__).resolve().parent / "results"` so running bare `emit_l0.py` at least looks in its own `results/` dir once a file lands), or (b) vendor a real measured `l0_evidence.jsonl` if one already exists upstream.

2. **README does not document "the two functions to call", contains broken copy-paste commands, and overstates `G-evidence`** (`paretoplanner/examples/ohlala-kernel-example/README.md:27-38,53-68`)
   - **What's wrong**:
     1. Both Subtask 1 and the commit message claim the README documents "the two functions to call" / "the two-function contract", but `README.md` never names `import_l0_jsonl`, `validate_l0_evidence_gate`, or `l0_row_to_record`.
     2. In `## Run it` (lines 27-37), commands #2 and #3 run `python examples/ohlala-kernel-example/emit_l0.py` (repo-root relative) with `--results results/` and `--jsonl results/l0_evidence.jsonl` (example-dir relative). Even with fixed paths, `results/l0_evidence.jsonl` does not exist in the repo, so both commands exit `2` without warning the reader.
     3. Line 67 states `G-evidence` checks `≥1 record per kernel`, which is not backed by the code: `validate_l0_evidence_gate` passes with a single kernel (`rmsnorm` only), as exercised by `test_emitter_validate_only_writes_no_store` (`test_example_ohlala.py:159-164`).
   - **Why it matters**: A consumer following the README hits broken paths, an unexplained exit 2, missing API names, and an inaccurate description of what the gate enforces.
   - **How to fix**: Add a short "Python API" section naming `import_l0_jsonl` and `validate_l0_evidence_gate` (and noting `l0_row_to_record` for single-row use); make all CLI examples consistently repo-root relative and clearly label which commands require a locally generated `l0_evidence.jsonl`; correct line 67 to match what `validate_l0_evidence_gate` actually checks (`≥1 record`, zero register spills, typed controls & metrics present, unique keys).

3. **`check_provenance_honesty.py` vacuously passes if its example fixtures are missing** (`paretoplanner/tools/check_provenance_honesty.py:74-89`)
   - **What's wrong**: In `main()`, missing YAML files trigger `continue`. If the files in `WORKLOAD_ENV_PAIRS` are renamed or moved, the loop checks zero pairs, `failures` stays empty, and the gate prints `{"gate": "G-honesty", "status": "pass"}` and exits `0`.
   - **Why it matters**: A CI gate that silently passes when it checks nothing can hide regressions indefinitely after a routine directory/file refactor.
   - **How to fix**: Fail explicitly (append to `failures`) whenever a file listed in `WORKLOAD_ENV_PAIRS` is missing, and assert that at least one pair was checked.

4. **Unhandled exceptions in `emit_l0.py` dump raw tracebacks and collide with exit code 1** (`paretoplanner/examples/ohlala-kernel-example/emit_l0.py:109`)
   - **What's wrong**: `import_l0_jsonl` raises `ValueError` (e.g., on a failing parity row or duplicate key) or Pydantic `ValidationError` on malformed input. `emit_l0.py` does not catch these, so the CLI crashes with a Python traceback and exit code `1` (which the docstring/README reserve for "`rows imported but the gate failed`").
   - **Why it matters**: Consumers scripting around `emit_l0.py`'s documented exit codes cannot distinguish a schema/ingest error from a `G-evidence` gate failure, and get a stack trace instead of a CLI error message.
   - **How to fix**: Catch ingest/validation errors around `import_l0_jsonl`, print a concise message to `sys.stderr`, and document the exit code (or use a distinct exit code if distinguishing ingest failure from gate failure).

#### Minor (Nice to Have)
1. **Sibling-repo path assumption still exists in `test_real_ohlala_benchmarks.py` via `.parent`** (`paretoplanner/tests/test_real_ohlala_benchmarks.py:41`)
   - `OHLALA_SRC = PROJECT_ROOT.parent / "kernel-engineering" / "ohlala-v1-model" / "src"` passes the literal `"../"` grep check while still encoding a sibling checkout path. Reading an opt-in env var (e.g., `OHLALA_SRC_DIR`) is cleaner for a standalone repo.
2. **Test precision and coverage in `test_example_ohlala.py`**:
   - Line 183: `assert lenient.returncode == 2 or lenient.returncode == 1` should be `assert lenient.returncode == 1` (exit 2 is only for a missing input file and never emits JSON to stdout).
   - Line 187: `test_g_evidence_gate_rejects_a_row_that_forgot_its_controls` actually tests `ir_spill_count=7`, not missing controls; rename to match what it asserts, and add a subprocess test covering exit `1` on gate failure.
   - Consider adding a test for `emit_l0.py` with no arguments (exits `2`).
3. **Mutually exclusive CLI flags** (`paretoplanner/examples/ohlala-kernel-example/emit_l0.py:84-85`): Putting `--jsonl` and `--results` in `parser.add_mutually_exclusive_group()` prevents `--results` from being silently ignored if both are passed.
4. **Docstring phrasing** (`paretoplanner/src/paretoplanner/evidence/l0_import.py:188`): "Tightening later" refers to replacing `ir_spill_count == 0` with a per-`head_dim` budget (> 0), which is *relaxing/refining* the rule rather than tightening it.

### Recommendations
- Keep the `tools/check_provenance_honesty.py` gate covered by a lightweight pytest test (including a check that a missing fixture fails rather than passing vacuously).
- Note that `emit_l0.py` uses `import_l0_jsonl` (which wraps `l0_row_to_record`) rather than calling `l0_row_to_record` directly as written in Subtask 3 — this is a sensible improvement for a JSONL CLI, just make sure the README documents the actual public functions.

### Assessment
**Ready to merge?** With fixes
**Reasoning:** The core architecture, `ir_spill_count == 0` gate tightening, `is_exact_target` fix, and `G-honesty` gate are solid, but `emit_l0.py` currently persists gate-failing rows to `--out` before checking `G-evidence`, `check_provenance_honesty.py` can vacuously pass on missing fixtures, and the README/ticket contract has several mismatches that need to be reconciled before merge.
