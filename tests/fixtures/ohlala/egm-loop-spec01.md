# Spec 01 — EGM Loop Iteration Log (Custom Triton Kernel Optimizer)

**Spec:** `paretoplanner/specs/01-triton-kernel-optimizer/SPEC.md`
**Target silicon (pinned evidence card):** `A100-40GB` (`OHLALA_BENCH_GPU=A100-40GB`) · **CI parity card:** `L4`
**Logging boundary:** This file records **every** Elephant–Goldfish iteration (proposed, accepted, and rejected). Architecture decisions live in `paretoplanner/specs/01-triton-kernel-optimizer/DECISIONS.md`; parity-passing measurements are emitted via `make evidence` (`infra/app.py::emit_evidence`) into `l0_evidence.jsonl` and ingested into `paretoplanner.evidence`.

---

## Iteration Table Schema

| Column | Meaning |
|---|---|
| `iter_id` | Monotonic identifier (`S1-01`, `S2.1-01`, …) tying the delta to its spec step |
| `kernel` | Target kernel (`rmsnorm`, `flash_attn`) and git commit / diff ref |
| `proposed_delta` | Elephant's concrete kernel/launcher change and hypothesis |
| `parity_result` | `pass` or `fail` + worst `rel_l2_err` / `max_abs_err` on L4 & A100-40GB + `TRITON_INTERPRET=1` smoke status |
| `ir_spill_count` | Count of `local.st` / `local.ld` markers from `dump_ir` PTX |
| `ncu_headline` | `dram__throughput`, `lts__t_sector_hit_rate`, `sm__warps_active`, `long_scoreboard` (or `N/A — blocked: ERR_NVGPUCTRPERM`) |
| `goldfish_verdict` | Persona critiques (spills, occupancy, vectorization, numerics) |
| `status` | `accepted` (landed + eligible for `l0_evidence.jsonl`) or `rejected` (reverted, never emitted to evidence store) |

---

## Iterations

| `iter_id` | `kernel` | `proposed_delta` | `parity_result` | `ir_spill_count` | `ncu_headline` | `goldfish_verdict` | `status` |
|---|---|---|---|---|---|---|---|
| *(pending S1)* | `rmsnorm` | `weight_offset` required kwarg + fp32 promotion before `w + offset` | — | — | — | — | `pending` |
| *(pending S2.1)* | `flash_attn` | Minimal forward-only launcher + non-causal single-head tiled KV loop | — | — | — | — | `pending` |
| *(pending S2.2)* | `flash_attn` | Per-tile causal block mask | — | — | — | — | `pending` |
| *(pending S2.3)* | `flash_attn` | Fully-masked upper-triangular KV tile skip | — | — | — | — | `pending` |
| *(pending S2.4)* | `flash_attn` | GQA head grouping (explicitly documented sharing model) | — | — | — | — | `pending` |

---

## Notes

- **Parity-passing gate:** Only `accepted` iterations with `parity_result = pass` emit rows to `l0_evidence.jsonl`, keyed by `(kernel, config_winner, shape)`.
- **Third-opinion baselines:** RMSNorm offset parity checks against `rmsnorm_ref_offset` and `LigerRMSNormFunction.apply(x, w, eps, 1.0, "llama", False)`. Flash-Attn forward parity checks against `attention_ref`.
