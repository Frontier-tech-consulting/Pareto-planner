# Spec 01 — Custom Triton Kernel Optimizer (EGM loop edition)

**Layer:** L0 (silicon kernels) · **Wave:** W1 (starts immediately, owner decision)
**Status:** IN PROGRESS (SPEC amended 2026-12-02 after `gemini-4-hydrogen` review — implementation-ready)
**Home repo:** `kernel-engineering/ohlala-v1-model/` (kernels, gates, infra stay there)
**Framework linkage:** emits `paretoplanner.evidence.EvidenceRecord` rows (`scope="kernel_l0"`, schema 0.2/0.3) via the planner-owned L0 importer; the spec's EGM loop is the reference implementation for the `triton-kernel-optimizer` skill.

---

## 1. Problem

Olala's RMSNorm layer applies the stored weight as `1 + w` (`zero_centered_gamma: true`), but the completed fused RMSNorm kernel applies `w` directly. Wired into the model as-is, every norm on every layer is silently wrong. Separately, `kernels/flash_attn.py` is a structured stub: signature, grid, bring-up order, and GQA guidance exist; the kernel body does not.

This spec closes both, using neither as an end in itself: the real deliverable is the **Elephant–Goldfish loop running on real silicon** — the kernel-authoring workflow ParetoPlanner sells as its L0 methodology, demonstrated end to end with parity, IR, and Nsight evidence recorded in the planner's evidence store.

## 2. Non-goals

- **Flash-attention backward.** Deferred to Wave 3 (pairs with Spec 05 MoE). The forward pass through the bring-up order is the full scope here.
- **Tile-GEMM vs cuBLAS benchmark.** Deferred to Wave 3; the tile-programming findings land then, next to the MoE GEMMs where they matter.
- **`selective_scan.py` (Mamba-1 form).** Dead code path — Olala uses the Mamba-3 MIMO chunked triangular form, already implemented in `mamba3_mimo.py`. Out of scope; noted for later deletion.
- **New autotune policies or Gluon work.** The existing `registry.autotune_configs()` and SMEM helpers are the interface; changing them is a different spec.
- **ROCm / AMD execution.** Tracked as a Wave 2 pre-flight item; out of scope for Spec 01.
- **Unrelated Modal / Makefile churn.** The two-plane pattern and `parity -> bench` ordering stay intact; this spec adds only the `make evidence` target and `infra/app.py::emit_evidence` entrypoint needed to emit L0 evidence.

## 3. Interface

**CLI (existing + new evidence entrypoint):**

```bash
OHLALA_GPU=L4        modal run infra/app.py::parity         # CI gate: correctness + patcher test
OHLALA_GPU=A100-40GB modal run infra/app.py::parity         # evidence-card parity (SM80 autotune validation)
OHLALA_GPU=A100-40GB modal run infra/app.py::pipeline       # parity -> bench on pinned A100-40GB
OHLALA_GPU=A100-40GB modal run infra/app.py::dump_ir        # TTIR/TTGIR/PTX + spill count
OHLALA_GPU=A100-40GB modal run infra/app.py::ncu            # explicit winning config + --launch-count 1
OHLALA_GPU=A100-40GB modal run infra/app.py::emit_evidence  # make evidence: parity + pipeline + dump_ir + ncu + smoke interpret -> JSONL
```

Notes on CLI behavior:
- Autotune caches are keyed by `sm_arch` so L4 CI configs never silently collide with A100-40GB evidence configs.
- `ncu` receives the winning config explicitly and passes `--launch-count 1` (never `--launch-skip` past autotune, which skips the target kernel on a warm cache). `ncu --query-metrics` permissions on the Modal image are verified in S1 before S2 starts.
- Dev/test Modal image pins `liger-kernel` and `torch>=2.4` separately from runtime dependencies.

**EGM loop interface (new, this spec's actual product):** a documented, repeatable cycle
`Elephant proposes kernel delta → Modal runs parity + IR + ncu → Goldfish personas critique (spills, occupancy, vectorization, numerics) → accepted deltas land, rejected deltas logged`.
Logging boundaries (strictly separated):
- `specs/01-triton-kernel-optimizer/DECISIONS.md` — architecture choices only.
- `docs/results/egm-loop-spec01.md` — every proposed, accepted, and rejected EGM iteration.
- `paretoplanner.evidence` JSONL — `EvidenceRecord` rows emitted **only for parity-passing** iterations, keyed by `(kernel, config-winner, shape)`.

**Python:**

```python
from ohlala_kernels.kernels.rmsnorm import (
    TritonRMSNorm,             # __init__(..., *, weight_offset: float) + from_arch_config(cfg)
    rmsnorm,                   # rmsnorm(x, w, eps, *, weight_offset: float)
    rmsnorm_legacy_no_offset,  # explicit 0.0-offset compatibility helper
)
from ohlala_kernels.kernels.flash_attn import flash_attn       # forward-only custom_op / wrapper
from ohlala_kernels.reference import rmsnorm_ref, attention_ref  # parity targets of record
```

- `weight_offset` is a **required keyword-only** parameter on `TritonRMSNorm.__init__` and `rmsnorm()` so a caller on a `zero_centered_gamma: true` model cannot silently fall back to `0.0`. `TritonRMSNorm.from_arch_config(cfg)` reads `zero_centered_gamma` directly. Legacy callers needing `0.0` use the explicitly named `rmsnorm_legacy_no_offset` compatibility helper.
- `flash_attn()` is exposed via a forward-only `torch.library.custom_op` (or plain wrapper raising a clear `RuntimeError` when `requires_grad=True`) rather than a half-implemented `torch.autograd.Function`.

## 4. Data contracts (`paretoplanner.evidence.EvidenceRecord`, schema 0.2/0.3)

This spec reuses `paretoplanner.evidence.EvidenceRecord` directly (planner owns the schema; no second L0 record shape):

| Field | Value from this spec |
|---|---|
| `spec_ref` | `"specs/01-triton-kernel-optimizer"` |
| `layer` / `scope` | `"L0"` / `"kernel_l0"` (routes to Amdahl ceiling, never 3D serving frontier) |
| `provenance` | `"measured"` (with `source` naming the Modal run + git sha) |
| `device` | pinned card per timing (`A100-40GB` default via `OHLALA_BENCH_GPU`), from `registry.describe()`, `status="vendor_claim"` for datasheet specs |
| `software` | torch/triton/git sha + Modal image digest from `registry.describe()` |
| `workload` | `{profile: "single", model: <norm shapes / attention shapes>, seq_lens, batch}` |
| `config` | `sm_arch`, autotune winners (`num_warps`, `num_stages`, `BLOCK_*`), `weight_offset`, `causal`, `gqa_group_size` |
| `metrics` | discriminated L0 kernel metrics: RMSNorm (`dram_gbps`, `dram_roofline_pct`, `bytes_moved`) OR Flash-Attn (`tflops`, `latency_p50_ms`, `latency_p95_ms`, `causal_flops_formula`) |
| `quality` | `{eval_suite: "parity@fp16:1e-3,bf16:5e-3", score: rel_l2_err, baseline_delta: max_abs_err}` plus third-opinion check (`LigerRMSNormFunction` for RMSNorm; `attention_ref` for Flash-Attn) |
| `cost` | omitted (L0 records feed per-op / Amdahl comparison; serving cost enters at L2) |
| `controls` | typed controls: `torch_twice_self_consistency`, `interpret_micro_smoke` (`TRITON_INTERPRET=1` on pinned micro-shape, autotune bypassed), `ir_spill_count`, `ncu_metrics_verified` |
| `verdict` | per-gate results from §6 |

Emission point: `make evidence` (`infra/app.py::emit_evidence`) writes structured `l0_evidence.jsonl` to the results volume for parity-passing iterations only, keyed `(kernel, config-winner, shape)`; the planner-owned L0 importer reads and validates them into `paretoplanner.evidence`.

## 5. Implementation plan

Each step is independently testable; a step starts only when the previous one is green. Bring-up order for flash-attn follows the stub's documented sequence — the order exists because each step isolates one bug class.

**S0 — Prerequisite: EGM log format & L0 importer (gates S1 and S2).**
1. Create the `docs/results/egm-loop-spec01.md` iteration table schema (iteration id, proposed delta, parity result, IR spill count, ncu headline metrics, Goldfish verdict, accepted/rejected).
2. Implement the planner-owned L0 JSONL importer in `paretoplanner.evidence` (validating `scope="kernel_l0"`, discriminated L0 metrics, and typed controls) and wire `make evidence` / `infra/app.py::emit_evidence`.
3. Gate: offline round-trip unit test ingests a sample L0 JSONL record into `paretoplanner.evidence` with `G-evidence` green.

**S1 — RMSNorm `zero_centered_gamma` (the known correctness gap).**
1. Add required keyword-only `weight_offset: float` to `rmsnorm()` / `TritonRMSNorm.__init__`, add `TritonRMSNorm.from_arch_config(cfg)`, and keep `rmsnorm_legacy_no_offset` for explicit `0.0` callers.
2. **bf16 precision fix:** in the fwd/bwd kernels, cast `w` to `tl.float32` *before* adding `offset` (`w_eff = w.to(tl.float32) + offset`), multiply `(x * rstd)` in fp32, and cast down only at `tl.store`. Backward's `dw` gradient is unchanged (`d(y)/dw = x * rstd`), verified against the reference in step 3.
3. Extend `test_parity.py` with an offset variant asserting `rmsnorm(x, w, eps, weight_offset=1.0)` against `rmsnorm_ref_offset` and, as third opinion, `LigerRMSNormFunction.apply(x, w, eps, 1.0, "llama", False)` (do not use `torch.nn.functional.rms_norm` as an offset baseline — it has no `weight_offset`).
4. Update `patch_ohlala_model.py` to use `TritonRMSNorm.from_arch_config(cfg)`. Add `test_patcher.py` constructing an Olala block with `zero_centered_gamma=True` **and** `False`, running the patcher, and asserting fwd/bwd parity — executed inside `infra/app.py::parity`.
5. Pre-flight check: verify `ncu --query-metrics` permissions on the Modal A100-40GB image before starting S2.
6. Gate: full parity + patcher suite green on L4 (CI) and A100-40GB (evidence).

**S2 — Flash-attn forward, bring-up order.**
1. **S2.1 (minimal launcher + non-causal single head):** wire the forward-only `flash_attn()` launcher (`torch.library.custom_op` or wrapper rejecting `requires_grad=True`) and fp32 `log2e` scaling up front so S2.1–S2.4 all validate through `flash_attn()`. Implement `(QKᵀ·scale) softmax V` tiled over KV (no tile skip); parity vs `attention_ref(causal=False)` with `hq=hkv=1`.
2. **S2.2 (causality):** add per-tile block mask (still no skip); parity vs `attention_ref(causal=True)`.
3. **S2.3 (fully-masked-tile skip):** skip upper-triangular masked KV tiles; gate on p50 latency improvement vs S2.2.
4. **S2.4 (GQA grouping):** either grid over `B·H_kv` with an intra-CTA loop over `GROUP_SIZE` Q-heads to share KV loads in-CTA, or use a `(cdiv(L_q, BLOCK_M), B·H_q)` grid and explicitly document L2-cache-only sharing (never claim zero KV re-load under a `B·H_q` grid).
5. **S2.5 (matrix sign-off):** full parity matrix (`b/hq/hkv/len/dim`, fp16+bf16, causal+non-causal, GQA) green on L4 and A100-40GB, plus `TRITON_INTERPRET=1` pinned micro-shape smoke test (autotune bypassed).

**S3 — EGM loop instrumentation.**
1. Record every loop iteration (proposed delta, parity result, IR spill count, ncu headline metrics, Goldfish verdict, accepted/rejected) into `docs/results/egm-loop-spec01.md`.
2. Run `make evidence` on A100-40GB to emit `EvidenceRecord` rows for every parity-passing iteration through the S0 importer.

**S4 — Skill codification.**
1. Write `skills/triton-kernel-optimizer/SKILL.md` encoding this exact loop with the verified commands — only after S0–S3 are green.

## 6. Acceptance gates

| Gate | Threshold |
|---|---|
| **G-parity** | RMSNorm (with offset, fwd+bwd), `test_patcher.py` (`zero_centered_gamma` True & False), and flash-attn forward pass full parity on L4 and A100-40GB at `atol=1e-3` (fp16) / `5e-3` (bf16), `rtol=1e-2`; `TRITON_INTERPRET=1` pinned micro-shape smoke test (autotune bypassed) clean (no OOB) |
| **G-quality** | `quality` block populated on every record with bounded relative L2 error `‖out−ref‖₂ / max(‖ref‖₂, 1e-6) ≤ 1e-3` (fp16) / `5e-3` (bf16) and `max_abs_err` within parity `atol`, plus third-opinion check (`LigerRMSNormFunction` for RMSNorm; `attention_ref` for Flash-Attn) |
| **G-bench** | RMSNorm: `≥ 75%` of measured DRAM roofline (`get_dram_gbps()`) on A100-40GB for large `(N, D)` using exact byte counts (`fwd ≈ 4ND`, `bwd ≈ 6ND` for 2-byte fp16/bf16). Flash-Attn: `TFLOP/s = (2.0 if causal else 4.0) · B · H_q · L_q · L_k · D / latency_s / 1e12`, latency quantiles vs eager reference, S2.3 p50 latency < S2.2, crossover points reported as measured |
| **G-evidence** | ≥1 `EvidenceRecord` (`scope="kernel_l0"`, `provenance="measured"`) per parity-passing `(kernel, config-winner, shape)`, planner-ingestible via the S0 importer, typed `controls` populated |

## 7. Consumers

- **Meghdoot:** the zero-copy patcher + offset support is what lets Meghdoot's serving images swap norms on any HF checkpoint; the EGM loop write-up feeds its engineering-log style.
- **Sarthi:** none directly at L0 — recorded as "indirect via serving layers" (honest non-fit).
- **QuickScale:** this spec is the live demonstration of the EGM/`Agentic coding` loop in the pitch (slide 7); its EvidenceRecords are the L0 rows in the sample dossier.

## 8. EGM review (Goldfish, pre-code)

**Tech Lead:** "Backward-pass flash-attn in December is the Phase-1 trap — cut it." → **Accepted.** Backward + tile-GEMM moved to W3; S2 covers forward only.
**Design Critic:** "Parity-only quality is not a quality axis." → **Accepted in shape:** L0's quality metric is max-rel-err vs the reference of record plus third opinions; it feeds the frontier's quality axis at the serving layer where task metrics exist. A kernel-level task-accuracy metric is meaningless and is not pretended.
**Structural Validator:** "This spec is really the EGM loop, not the kernels." → **Accepted.** S3 makes the loop the first-class artifact; the kernels are its first two iterations.
**Tech Lead (rejected):** "Skip the gamma fix, it's minor." → **Rejected.** It is a silent-wrong-every-layer bug; shipping the patcher without it would embed a correctness lie in the showcase.
**2026-12-02 `gemini-4-hydrogen` review (18 findings: 4 BLOCKER, 9 MAJOR, 5 MINOR):** All 18 accepted and folded into this spec (see `DECISIONS.md` for full triage, including the reversal of the `weight_offset=0.0` default and the bf16 fp32-promotion fix).

## 9. Open questions

1. Does Modal's A100-40GB container grant perf-counter permissions for `ncu --query-metrics`? Verified in S1 before S2 begins.
2. *(Resolved 2026-12-02)* Importer ownership: lives in `paretoplanner.evidence`, reading structured `l0_evidence.jsonl` from the results volume. Keeps `ohlala_kernels` dependency-clean and schema owned by the planner.
3. *(Moved to Wave 2)* Modal ROCm availability is tracked as a Wave 2 pre-flight item, outside Spec 01.
