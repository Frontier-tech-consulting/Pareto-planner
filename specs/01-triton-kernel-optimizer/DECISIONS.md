# DECISIONS — Spec 01 (triton-kernel-optimizer)

Append-only. Each entry: date, decision, rationale, alternatives rejected.

| Date | Decision | Rationale | Rejected alternatives |
|---|---|---|---|
| 2026-11-29 | Spec 01 executes first, before the M1–M4 core build | Owner decision. L0 mastery is already evidenced (Mamba-3 scan, Amdahl table); Spec 01's job is the living EGM-loop demonstration the QuickScale pitch needs — commercial pull, not bottom-up pride | EGM recommendation to freeze Spec 01 until post-pilot (overridden by owner) |
| 2026-11-29 | Flash-attn scope = forward only; backward + tile-GEMB deferred to W3 | EGM Tech Lead: 3–4-week backward epic delivers zero pilot value; W3 places tile findings next to the MoE GEMMs they serve | Full FA2 fwd+bwd in W1 (rejected: scope trap) |
| 2026-11-29 | RMSNorm offset support via `weight_offset` param, default 0.0 | Zero-centered gamma is a silent-every-layer-wrong bug; default-preserving param keeps all existing callers/tests identical | Hard-coding (1+w) unconditionally (breaks Qwen/Llama callers); separate kernel variant (duplicates maintenance) |
| 2026-11-29 | EGM loop recorded per-iteration in `docs/results/egm-loop-spec01.md`, not as a tool | The loop is a discipline executed by the engineer + agent; premature tooling would bloat it. The skill (S4) codifies the procedure once proven | Building an EGM orchestrator script now (rejected: skeleton-first taste rule) |
| **2026-11-29 → REVISED 2026-12-02** | **`weight_offset` default is REVERSED** — see Gemini review #6 below | The 0.0 default preserved the very silent bug this spec exists to fix | (superseded) |

## 2026-12-02 — Gemini-4-hydrogen review triage

**Artifact:** `docs/reviews/gemini-review-01-triton-kernel-optimizer-2026-12-02.md`
Model: `gemini-4-hydrogen` (AI Studio). **18 findings: 4 BLOCKER, 9 MAJOR, 5 MINOR.**

One earlier decision is **explicitly reversed** (#6); three findings are genuine
technical errors in the spec, most importantly a bf16 precision bug in the
`weight_offset` arithmetic (#17).

| # | Sev | Persona | Verdict | Rationale / action |
|---|---|---|---|---|
| 1 | BLOCKER | Tech Lead | **ACCEPT** | §2 froze the Makefile/pipeline while §4 requires a run script chaining `pipeline`+`ncu`+`dump_ir`+interpreter controls to the results volume. Fix: remove the freeze; add an explicit `make evidence` target and `infra/app.py::emit_evidence` entrypoint. |
| 2 | MAJOR | Tech Lead | **ACCEPT** | Parity on L4 but timing on A100 means `pipeline` records wrong-SKU numbers, and L4-tuned autotune configs never get validated on SM80. Fix: `parity` on L4 for CI, `parity` + `pipeline` + `ncu` on A100 for evidence, and key autotune caches by `sm_arch`. |
| 3 | MAJOR | Tech Lead | **ACCEPT** | `TRITON_INTERPRET=1` over the full parity matrix (including `@triton.autotune`) runs Python block loops per CTA on CPU — it will time out. Fix: interpreter mode limited to a pinned micro-shape smoke test with autotune bypassed. |
| 4 | MAJOR | Tech Lead | **ACCEPT (verify in S1)** | `--launch-skip past autotune` skips the target kernel when the autotune cache is already warm, and Modal containers may lack perf-counter capability. Fix: pass the winning config explicitly and `--launch-count 1`; verify `ncu --query-metrics` permissions on the Modal image in S1 before S2 starts. |
| 5 | MINOR | Tech Lead | **ACCEPT** | `liger-kernel` and `torch>=2.4` are imported by S1.2 but not pinned in the Modal image. Fix: pin them in the *dev/test* image, separate from runtime deps; drop `torch.nn.functional` as an offset baseline (it has no `weight_offset`). |
| 6 | **BLOCKER** | Design Critic | **ACCEPT — reverses the 2026-11-29 decision** | A 0.0 default preserves the exact silent bug: any caller constructing `TritonRMSNorm` directly on a `zero_centered_gamma: true` model without going through the patcher computes `w` instead of `1+w`. Fix: `weight_offset` becomes **required keyword-only** on `TritonRMSNorm.__init__`, plus `TritonRMSNorm.from_arch_config(cfg)`; the `0.0` default survives only inside an explicitly named compatibility helper. The earlier "default-preserving" rationale was optimizing for caller convenience over correctness — the wrong trade for a correctness fix. |
| 7 | MAJOR | Design Critic | **ACCEPT** | `EvidenceRecord` for this spec exists only as prose: `metrics` keys change meaning between RMSNorm (GB/s) and flash-attn (TFLOP/s + quantiles), `controls` is merely "non-empty". Fix: use the *already-existing* `paretoplanner.evidence.EvidenceRecord` (schema 0.2, now 0.3) rather than inventing a second shape, with a discriminated metrics union and typed controls. This also resolves §9 Q2 (ownership) — the planner owns the schema. |
| 8 | MAJOR | Design Critic | **ACCEPT** | `G-quality` has no numeric threshold, and unguarded `max_rel_err` diverges when any reference element is `0.0`; `atol=rtol=1e-2` also masks wrong `eps` on small activations. Fix: bounded relative L2 error `‖out−ref‖₂ / max(‖ref‖₂, 1e-6)` plus `max_abs_err`, explicit thresholds, and tightened parity `atol` (1e-3 fp16 / 5e-3 bf16). |
| 9 | MINOR | Design Critic | **ACCEPT** | Exposing forward-only `flash_attn()` through `torch.autograd.Function` yields a half-implemented autograd node that explodes on `.backward()`. Fix: forward-only `torch.library.custom_op` (or a plain wrapper raising a clear `RuntimeError` when `requires_grad=True`), avoiding `ctx.save_for_backward` retention. |
| 10 | **BLOCKER** | Structural | **ACCEPT** | S3's "export one record per closed iteration through the importer" requires the S4 importer to already exist, and the EGM loop is defined as the S1/S2 authoring workflow. Fix: extract a prerequisite **S0** (EGM log format + importer + ownership decision) that gates S1 and S2. |
| 11 | MAJOR | Structural | **ACCEPT** | Four conflicting statements about where things are logged and how many records are emitted. Fix: `DECISIONS.md` = architecture choices only; `docs/results/egm-loop-spec01.md` = every proposed/accepted/rejected iteration; `EvidenceRecord` rows **only for parity-passing** iterations, keyed `(kernel, config-winner, shape)`. |
| 12 | MAJOR | Structural | **ACCEPT** | `G-parity` tests standalone `rmsnorm`, so broken arch-registry wiring in `patch_ohlala_model.py` passes the gate. Fix: add `test_patcher.py` constructing an Olala block with `zero_centered_gamma` True *and* False, running the patcher, and checking fwd/bwd parity — executed inside `infra/app.py::parity`. |
| 13 | MINOR | Structural | **ACCEPT** | S2 says each sub-step is independently testable, but `flash_attn()` isn't wired until S2.5 and `log2e` fp32 guidance arrives after softmax runs in S2.1. Fix: wire a minimal launcher + fp32 `log2e` in S2.1 so S2.1–S2.4 validate through `flash_attn()`. |
| 14 | MINOR | Structural | **ACCEPT** | ROCm (Wave 2) was deferred to S3 where it has no gate and no relation to EGM instrumentation. Fix: remove from Spec 01; track as a Wave 2 pre-flight item. |
| 15 | **BLOCKER** | Numerics | **ACCEPT** | `G-bench` requires `>= measured roofline` with no percentage — literally demanding ≥100%, which is impossible; it also calls DRAM "HBM" while running on L4 (GDDR6, ~300 GB/s); and no byte formula is given. Fix: exact bytes (`fwd ≈ 4ND`, `bwd ≈ 6ND`), rename to DRAM-roofline via `get_dram_gbps()`, and set `>= 75%` on A100-40GB for large N,D. |
| 16 | MAJOR | Numerics | **ACCEPT** | "GQA: no re-load of shared tiles" is false under a `(cdiv(L_q,BLOCK_M), B·H_q)` grid — separate CTAs for each Q-head re-issue global K/V loads once KV exceeds L2 (256 MB working set vs 40 MB L2 → reloaded GROUP_SIZE times). Fix: either grid over `B·H_kv` with an intra-CTA loop over `GROUP_SIZE` Q-heads, or strike the claim and state L2-cache-only sharing. |
| 17 | MAJOR | Numerics | **ACCEPT — genuine bug** | Folding `w_eff = w + offset` into the load without fp32 promotion is wrong in bf16: at 1.0 the ULP is `7.8e-3`, so any `\|w\| < 3.9e-3` rounds to exactly `1.0`, corrupting both forward output and backward `dx`. Fix: cast `w` to `tl.float32` *before* the add, multiply `(x*rstd)` in fp32, and cast down only at `tl.store`. |
| 18 | MINOR | Numerics | **ACCEPT** | Causal `TFLOP/s` is ambiguous between dense (`4BHL²D`) and useful (`2BHL²D`) FLOPs — a 2× discrepancy between S2.2 and S2.3. Fix: define `TFLOP/s = (2.0 if causal else 4.0) · B·H_q·L_q·L_k·D / latency_s / 1e12` and gate S2.3 on p50 latency vs S2.2. |

### Consequence

Findings 6, 10, 15 and 17 change the spec materially, so Spec 01 is **not
implementation-ready** until the spec file is amended. The ordered base work is:

1. Amend Spec 01 (S0 prerequisite, required `weight_offset`, fp32 promotion,
   DRAM-roofline threshold, patcher test).
2. Amend Spec 02 and split it into 02 / 02b / 02c per the 02 triage.
3. Then implement base-first: core schema → Spec 02 base → Spec 01 kernels.

---

## 2026-12-05 — L0 reference-code tests are opt-in

**Context.** `tests/test_real_ohlala_benchmarks.py` defaulted `OHLALA_SRC_DIR`
to a sibling checkout (`../kernel-engineering/ohlala-v1-model/src`). A standalone
checkout with Torch installed therefore raised `ModuleNotFoundError` inside
`_load_reference_module()` instead of skipping, and the sibling path contradicted
the example's "no path outside the repo tree" rule. Raised in the Copilot review
of PR #21.

| Decision | Rationale | Rejected alternative |
|---|---|---|
| **`OHLALA_SRC_DIR` is the only source; unset or absent ⇒ skip the reference-code tests** | The reference kernels are the ohlala repo's code, not ours. A standalone checkout must not assume a sibling tree, and a skip names the missing input honestly | Keeping the sibling default (encodes an assumption this repo explicitly dropped) |
| **Skip, never fail, when the tree is unavailable** | A missing optional input is not a test failure; the suite reports why it did not run | `importorskip` on a path (it checks modules, not directories) |

**Also fixed (same review):** the `examples/ohlala-kernel-example/README.md`
Python API snippet now ingests into a scratch store and runs the G-evidence gate
before appending to the destination, matching `emit_l0.py` — the snippet had
recreated the persistence-before-gate defect this branch fixed.

**Suite:** 221 passed, 14 skipped; `ruff` clean; `grep -rn '../' src tests` empty.
