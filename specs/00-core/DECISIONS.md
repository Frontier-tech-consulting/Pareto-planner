# DECISIONS — ParetoPlanner core

Append-only. Each entry: date, decision, rationale, alternatives rejected.

## 2026-12-01 — Gemini-4-neon review triage (plan v1)

**Review artifacts:**
- `docs/reviews/gemini-plan-review-2026-12-01.md` — **authoritative**. Model:
  `gemini-4-neon`, transport `ai-studio` (`GEMINI_API_KEY`). 21 findings:
  6 BLOCKER, 13 MAJOR, 2 MINOR.
- `docs/reviews/gemini-plan-review-2026-12-01.vertex-2.5-pro.superseded.md` —
  superseded first attempt (10 findings), kept for the record.

**Transport note (resolves review finding #6).** `gemini-4-neon` is served by the
Gemini API (AI Studio) but **not** by the Vertex publisher catalogue in project
`ultimate3dreconstructionstack/us-central1` (404). `tools/gemini_review.py`
therefore prefers `GEMINI_API_KEY` and falls back to ADC/Vertex. Probes this run:
`ai-studio/gemini-4-neon` 200; `ai-studio/gemini-2.5-pro|2.5-flash|2.0-flash` 404
(retired for new users); `vertex/gemini-4-neon` 404; `vertex/gemini-2.5-pro` 200.
The earlier Vertex-only list endpoint is gone — discovery is now a per-model
`generateContent` probe, which is a real method.

| # | Sev | Persona | Verdict | Rationale / action |
|---|---|---|---|---|
| 1 | BLOCKER | Numerics | **ACCEPT — my formula was wrong** | `batch` was missing from both the KV-read and the compute term while `tok_s` multiplied by it, so throughput grew without bound. Fixed in `simulate/roofline.py`: `decode_bytes = weights_bytes + batch * ctx * kv_bytes_per_token`; `decode_flops = 2 * batch * P_active`. Test asserts arithmetic-intensity and a genuine compute→memory flip above the ridge point. |
| 2 | BLOCKER | Numerics | **ACCEPT — source document is inconsistent** | Verified against `ohlala/docs/results/mamba3-mimo-benchmark.md`: it states an 11.2% scan share (85/760 ms) *and* a 1.06× ceiling. Those are incompatible — 11.2% ⇒ cap 1/0.888 = **1.126×**; a 1.06× cap ⇒ share **5.7%**. And `1.28× e2e > 1.06× cap` is impossible under Amdahl. Resolution: the plan **no longer asserts all three numbers as mutually consistent**. `G-amdahl` asserts only *internal* consistency (`e2e ≤ cap`, cap = 1/(1−f)) for whatever `(f, S_iso)` is supplied, and a `DECISIONS` note records the source contradiction for the ohlala owner. The 1.28× figure is retained only as a *measured whole-model* row, never as an Amdahl prediction. |
| 3 | BLOCKER | Design | **ACCEPT** | One enum, not two. `EvidenceStatus = measured \| vendor_claim \| modelled \| arch_ready \| unverified` lives in `evidence/` and is imported by `targets/`. `arch_ready` now exists on records, so the §12 claim is backed by the type system. `peak_flops` becomes a `MappingProxyType` over a frozen dict (no mutable state in a frozen dataclass). **Critical correction adopted:** `nvidia/ampere-a100` hardware specs are `vendor_claim`, *not* `measured` — ohlala measured kernel timings, never peak FLOP/s, HBM bandwidth, TDP, or street price. Record provenance is computed as `min_trust(target, backend, quant, emitter)` on a true-trust lattice. |
| 4 | BLOCKER | Design | **ACCEPT** | Legacy migration no longer fails open. Unknown v0.1 rows become `unverified`, which is excluded from the measured frontier; `paretoplanner migrate-v01` is the only path that can promote a row, and only with an explicit `--trust` flag. |
| 5 | BLOCKER | Structural | **ACCEPT** | Real ordering bug: §6.5 constructed records carrying `provenance` before §7.1 added the field. Execution order is now **P1 = evidence schema**, then targets → environments → simulate. `docs/l0-isa-design-review.md` is reclassified as post-hoc documentation (§13 P7), not an architecture-locking gate. |
| 6 | BLOCKER | Tech Lead | **ACCEPT (already mitigated)** | The blocking gate is real but no longer trips: the tool prefers the AI Studio key that does serve Neon, the bogus list endpoint is replaced by per-model probing, and `docs/REVIEW_CHECKLIST.md` is the offline fallback. Any `G-review` waiver must be stated in both §4 and §10 — adopted. |
| 7 | MAJOR | Numerics | **ACCEPT** | Three gaps confirmed: (a) attention's O(S²) FLOPs added to prefill plus a `weights_bytes/bandwidth` floor; (b) a VRAM feasibility check (`weights + batch*ctx*kv_bytes ≤ 0.9 * capacity`) so a 70B FP8 on a 24 GB card is rejected rather than recorded; (c) `queueing()` is replaced by an explicit M/D/1 term parameterised by `arrival_rate_rps`, returning *infeasible* at ρ ≥ 1, with units stated. |
| 8 | MAJOR | Numerics | **ACCEPT** | `power_kw: 92.0` was inflated ~2× against ~38–45 kW of GPU TDP. Environment cost gains `electricity_usd_kwh`; default IT power is **derived** as `Σ(count × target.power_w) × host_overhead`, with a warning on manual override >25%. Cost apportionment is specified: per-target records price from `street_usd`/`power_w`; environment records price from the environment block. |
| 9 | MAJOR | Numerics | **ACCEPT** | Calibration splits into `prefill` (from TTFT) and `decode` (from ITL) — one ratio cannot identify two unknowns; L0 kernel-only records are explicitly rejected as calibration input. **`nvfp4` corrected to 4.5 bits/weight, group 16** (microscaling), which caps weight-read speedup over FP8 at 8/4.5 = 1.78×, not the "~2×" the deck implies. |
| 10 | MAJOR | Design | **ACCEPT** | Canonical `QuantId` / `DType` StrEnums shared across modules; `QuantFormat.compute_dtype` added so a weight-only format has a defined compute dtype (kills the `KeyError`); `resolve(target, backend, quant)` now takes quant; example YAMLs corrected (`fp8` → `fp8-e4m3`; explicit quant on every device). |
| 11 | MAJOR | Design | **ACCEPT** | `gb300-nvl72` is a 72-GPU rack, not an accelerator. Single-package `nvidia/blackwell-gb300` becomes the `ISATarget`; the NVL72 becomes a preset `RackEnvironment`. |
| 12 | MAJOR | Design | **ACCEPT** | `quality_delta` becomes normalised `quality_retention ∈ [0,1]`; formats without a citation yield `None` and land in an explicit **`unscored`** bucket that the dossier reports — never a silently empty frontier. |
| 13 | MAJOR | Structural | **ACCEPT** | The opt-in gate moves into the library: `recommend(..., allow_modelled=False)` returns `None` rather than a modelled pick. The CLI flag wires straight to it, so Python consumers cannot bypass it. |
| 14 | MAJOR | Structural | **ACCEPT (partly)** | `workload/` gains `ModelArchSpec` (params, layers, heads, head_dim, kv_bits) — genuinely missing. `partition.py` is **scoped to stage-level prefill/decode placement**; op-level GEMM/embedding claims are withdrawn (the reviewer's own falsifier was right that stages are the unit). Unpriced targets are excluded from bandwidth-per-dollar ranking instead of crashing. |
| 15 | MAJOR | Structural | **ACCEPT** | `simulate` semantics unified: `backend`/`quant` accept a wildcard and sweep all compatible entries; record count is `N_triples + N_partitions`; modelled `record_id = sha256(canonical_inputs)[:12]` with no wall-clock timestamp, so byte-identical reruns are achievable. |
| 16 | MAJOR | Structural | **ACCEPT** | `targets --status measured` now derives from the `EvidenceStore` instead of a hardcoded preset flag (the gate was tautological). A100 parity + spill audit added to the A100 benchmark path, not just L4. |
| 17 | MAJOR | Tech Lead | **ACCEPT** | Split delivery: **v1.0** = offline framework + the 2-line RMSNorm `weight_offset` fix; **v1.1** = FlashAttention forward + EGM loop. The blanket "0 spills" gate becomes a per-`head_dim` spill budget plus a throughput floor, with a capped Modal budget. |
| 18 | MAJOR | Tech Lead | **ACCEPT** | `trtllm` is not a flag-table clone (build-time engine options, different bench schema). v1 ships `sglang` only; `trtllm` moves to Spec 12 with a `build_or_config()` hook. |
| 19 | MAJOR | Tech Lead | **ACCEPT** | The markdown-regex importer is not extended. `infra/app.py::pipeline` emits structured `l0_evidence.jsonl`; records gain `scope: Literal["serving_e2e","kernel_l0"]` so `kernel_l0` routes to `amdahl_ceiling()` only and never into the 3D frontier. |
| 20 | MINOR | Design | **ACCEPT** | `G-honesty` becomes a pytest JSON-AST assertion (every numeric metric carries a provenance value); rendered K8s/Terraform output is prefixed with a `# PROVENANCE:` banner. |
| 21 | MINOR | Tech Lead | **ACCEPT** | Plot rendering is an optional test path: `pytest.importorskip("matplotlib")` and a cold-font-cache guard so `G-offline` stays under 10 s. |

### Adopted from "Missing from the plan"

- **Error/uncertainty propagation** → each modelled record carries
  `config["uncertainty"]` = a relative band keyed by efficiency source
  (`default` wide, `calibrated` narrow). Printed in the dossier, never dropped.
- **Definition of quality** → v1: `quality.score` is `quality_retention`
  relative to the unquantised baseline (`1.0` = no degradation); `eval_suite`
  names the source. Task suites arrive with Specs 04/06; the shape already fits.
- **Calibration state** → calibrated efficiencies are never mutated in place.
  `calibrate.py` returns a `CalibrationReport` naming the record ids fitted; the
  engine embeds that report in each record's `config`.
- **Multi-stage simulation** → explicit v1 limitation: one serving stage modelled;
  DAG schema accepted and stage placement supported, but inter-stage transfer
  cost is v0.2. Stated in README, not implied.
- **Kernel build system** → Triton cache pinning (`TRITON_CACHE_DIR` on the Modal
  volume) documented in the ohlala spec, not re-solved here.

### Standing invariants this review established

1. A hardware datasheet value is **never** `measured` because *some* measurement
   ran on that hardware. Record provenance is `min_trust()` over everything that
   contributed.
2. Migration never promotes. Unknown provenance is `unverified` and excluded.
3. Any physics formula ships with a hand-arithmetic test; a dimension mismatch is
   a test failure, not a review comment.
4. A feasibility bound (VRAM, ρ < 1) rejects a config before it becomes a record.

---

## 2026-12-01 — BLOCKER resolution log

Ticked one by one. Each entry states the blocker, what changed, and the test that
now prevents regression.

### ✅ BLOCKER #3 — split provenance vocabulary → **RESOLVED**

- **Before:** `EvidenceStatus{measured, vendor_claim, arch_ready}` on targets vs
  `Provenance{measured, vendor_claim, modelled}` on records. `arch_ready` had no
  home on a record, so the "excluded by code" claim was unbacked.
- **After:** a single `EvidenceStatus{unverified, arch_ready, modelled,
  vendor_claim, measured}` in `evidence/`, imported by `targets/`. A trust
  lattice (`min_trust`, `_TRUST_RANK`) and `effective_input_trust` property.
  `EvidenceRecord.provenance` is **required** — a new emitter must state what it is.
- **Correctness fix adopted:** `nvidia/ampere-a100` datasheet is `vendor_claim`,
  not `measured`. ohlala measured kernel timings, never peak FLOP/s, bandwidth,
  TDP or price.
- **Guards:** `_measured_needs_silicon` validator rejects a `measured` record on
  an `arch_ready` device, and rejects a `measured` record with no `source`.
- **Tests:** `test_min_trust_returns_the_weakest_input`,
  `test_measured_record_cannot_claim_arch_ready_silicon`,
  `test_measured_record_requires_a_source`,
  `test_modelled_record_on_arch_ready_silicon_is_allowed`,
  `test_frontier_eligibility_is_measured_only`,
  `test_datasheet_status_does_not_upgrade_a_record`.

### ✅ BLOCKER #4 — fail-open migration → **RESOLVED**

- **Before:** `"mock" in software.versions → modelled, else → measured`. Any
  unlabelled or vendor-claimed v0.1 row silently became a measurement.
- **After:** the `else` branch is **`unverified`**, which is excluded from the
  measured frontier. Every migrated row is tagged
  `migration_flags=["inferred_provenance"]`. Promotion happens only through
  `migrate_v01(..., trust=...)` — an explicit human assertion that writes
  `source="migrate-v01:trust=<status>"` into the row.
- **Tests:** `test_legacy_row_without_provenance_is_unverified_not_measured`,
  `test_legacy_mock_row_is_modelled`,
  `test_migration_promotes_only_when_explicitly_trusted`.

### ✅ BLOCKER #5 — Phase 2 → Phase 3 schema inversion → **RESOLVED**

- **Before:** §6.5 built records carrying `provenance`/`source` before §7.1 added
  those fields; the execution order contradicted the prose.
- **After:** `evidence/` schema 0.2 landed **first**, and it is the only change
  in this batch — no `targets/` or `simulate/` code exists yet, so the inversion
  cannot recur. `docs/l0-isa-design-review.md` is reclassified as post-hoc
  documentation (P7), not an architecture-locking gate.
- **Also landed:** `scope: Literal["serving_e2e","kernel_l0"]` (review #19) so L0
  kernel rows can never be plotted as serving points, and `deterministic_id()`
  (review #15) so a modelled rerun is byte-identical.
- **Tests:** `test_deterministic_id_is_order_insensitive_for_keys`,
  `test_deterministic_id_differs_on_input_change`.

**Suite state after these three:** `69 passed, 5 skipped` in 2.9 s, `ruff` clean.

### ⏳ BLOCKER #1 — roofline omits `batch` → **OPEN**

Belongs to `simulate/roofline.py`, which does not exist yet. Resolved when that
module lands, together with the `decode_bytes = weights_bytes + batch * ctx *
kv_bytes_per_token` correction and the arithmetic-intensity test.

### ⏳ BLOCKER #2 — impossible Amdahl triple → **OPEN**

Partially mitigated in writing: the plan no longer asserts 2.92×/1.28×/1.06× as
mutually consistent, and the source contradiction (11.2% ⇒ 1.126× cap vs a stated
1.06× cap) is recorded for the ohlala owner. The gate itself (`e2e ≤ cap`,
`cap = 1/(1−f)`) cannot be implemented until `amdahl_ceiling` is extended; it is
covered by `test_amdahl_ceiling_matches_ohlala_numbers` once the reconciled inputs
are fixed.

### ⏳ BLOCKER #6 — blocking Gemini gate targets an invalid model → **OPEN**

The *tool* half is done: `tools/gemini_review.py` now prefers `GEMINI_API_KEY`
(which does serve `gemini-4-neon`), probes each model rather than calling a
non-existent list endpoint, and reports substitutions in the artifact. What
remains is committing the plan inside the repo and making the `G-review` waiver
explicit in the plan's §4 and §10 — a documentation edit, tracked in P7.

---

## 2026-12-02 — Edge SDK integration: delegate, don't duplicate

**Context.** The evidence wrapper named infrastructure vendors as free-text
strings, so a record could not distinguish which SDK actually produced a number.
For Qualcomm the gap is material: a QAIRT/QNN graph on the Hexagon HTP and a
LiteRT GPU delegate on the same Snapdragon are different systems.

**Verified inputs** (`docs/research/edge-sdk-notes.md`): `litert-lm-api` 0.20.0
and `qai-hub` 0.59.0, both installed and probed. LiteRT-LM docs, its GitHub
repo, the AI Hub docs, and `qai_hub.client.api_pb` descriptors were read
directly. The supplied Qualcomm URL (`docs.qualcomm.com/doc/80-70033-15B/...`)
is JS-rendered and returns an empty body; the same material was taken from the
AI Hub documentation, which is the written source for that workflow.

| Decision | Rationale | Rejected alternative |
|---|---|---|
| **Installed packages are the source of truth.** `litert_backend` takes its value from `litert_lm.Backend.get_name()`; compute units are read from the `qai_hub` protobuf descriptor | A local copy of a vendor enum drifts from the package it copies, and a drift here mislabels every edge measurement | Local `StrEnum` mirroring the SDK (my first attempt — rejected after the owner flagged it, and correctly) |
| **Capability is probed, not declared** | `litert_lm.Backend.NPU()` raises at construction on darwin; any static table is wrong on most hosts | A capability matrix asserted from the datasheet |
| Two local enums retained: `EdgeRuntime`, `DeviceKind` | No package names either concept; `EdgeRuntime` answers "which SDK", `DeviceKind` is AI Hub documentation-level | Forcing them into an SDK type that does not exist |
| **`RuntimeStack` is required on measured L4 records** | The SDK path is part of the measurement identity, not metadata | Leaving it optional and hoping callers set it |
| **Proxy/similar devices are not target measurements** | Qualcomm: proxy metrics "will vary from what is published"; proxies are always NPU-profiled | Treating a proxy number as the device's number |
| **µs→ms conversion lives at the adapter boundary**, tested by hand arithmetic | `execution_summary` is microseconds; every `_ms` field is milliseconds. A miss understates latency 1000× | Converting lazily at render time, where it is invisible |
| **Qualcomm step time never populates `ttft_*`** | `estimated_inference_time` is a repeated-inference step, i.e. our decode interval | Mapping it to TTFT (a category error that survives unit tests) |
| `Metrics` extracted to `evidence/metrics.py` as a leaf module | `edge.metrics` needs it; keeping it in `evidence/__init__` closed an import cycle | Resolving the cycle with a lazy import |
| Edge SDKs as an optional extra `[edge]` with graceful degradation | The layer must import and probe (reporting `not-installed`) on a machine without the packages, and backend names must be identical in both cases | Hard dependency |

**New schema fields (0.3, additive, no migration):** `compile_ms`,
`cold_start_ms`, `warm_load_ms`, `queue_wait_ms`, `artifact_mb`,
`prefill_tok_s_per_gpu`.

**Invariants now enforced by code, each with a test:** measured L4 ⇒
`runtime_stack`; backend name must match the SDK's own; compute unit must exist
in the installed package's enum; proxy ⇒ NPU and not a target measurement.

**Suite:** 130 passed, 5 skipped; `ruff` clean.

---

## 2026-12-02 — Edge metric semantics, corrected after review

**Context.** The edge layer was committed, then put in front of `gemini-4-neon`
(`docs/reviews/edge-encapsulation-neon.md`, 21 findings). Twelve were real
defects in the code just committed. Three would have silently corrupted every
edge measurement while passing unit tests written against the values themselves.

| Decision | Rationale | Rejected alternative |
|---|---|---|
| **`estimated_inference_time` → `graph_exec_ms`, with a mandatory `graph_role`** | It is one invocation of one submitted static graph. An LLM is normally split into AR-1 decode / AR-N prefill / shards, and a graph run excludes sampling and host KV bookkeeping. It is neither a TTFT nor an ITL | Mapping it to `itl_p50_ms` (the first version — wrong by construction) |
| `graph_role` is a **required** argument, not defaulted | One number means different things for decode / prefill / encoder / full-model; a default would mislabel every non-decode job | Defaulting to `DECODE_STEP` |
| **`peak_ram_mb` separate from `artifact_size_mb`** | Peak resident RAM is what causes an OOM kill; bytes on disk are a deployment cost. Qualcomm's `*_memory_increase_range` exists because the point estimate is noisy, so both bounds are kept | `estimated_inference_peak_memory → artifact_mb` (the first version) |
| **`first_load_ms` / `warm_load_ms` / `cold_start_ms` are three fields** | Deserialising weights, steady-state model swap, and end-to-end engine start are different costs; edge apps evict and reload under memory pressure | `first_load_time → cold_start_ms` with `warm_load_time` dropped (the first version) |
| **`backend_config` stores the SDK backend's dataclass fields** | `CPU(thread_count=1)` and `CPU(thread_count=4)` share a name and differ in latency by multiples | Storing only `Backend.get_name()` |
| **`NumericsSpec` + `comparable_to()`** | W4A16 on a Hexagon NPU is int16 affine activations + LUT transcendentals; on Adreno it is fp16. Different functions. A ratio between them compares a degraded model against an accurate one | Flat `dtype`/`quant` strings |
| **`is_exact_target`, False for `family`/`similar`/`proxy`** | A family device may be a different OEM SKU: cooling, RAM, OS build all differ | Treating `family` as the target |
| **`MIN_SAMPLES_FOR_P95 = 40`; `n_samples` and `kv_len_start` recorded** | A p95 over 5 non-stationary decode steps is the maximum sample. Decode cost also rises monotonically with context, so a quantile without `kv_len_start` mixes sequence growth with jitter | Reporting a p95 regardless of n |
| **`ProbeLayer`: construction ≠ hardware** | `GPU()` is a plain dataclass and constructs with no driver. Reporting it as available lets a record claim a GPU measurement that never ran on a GPU | Treating `probe_host()` construction as availability (the first version) |
| **`ExecutionAudit.is_pure()` fails closed** | Mobile runtimes silently fall back unsupported ops to CPU. A run labelled `npu` that is 35% CPU fallback is not an NPU measurement | Trusting the declared compute unit |
| **Nearest-rank uses `ceil(q*n)`** | `round()` is banker's rounding, so the same quantile picks different samples by parity | `round(q*n + 0.5)` (the first version) |
| **`metrics_from_litert_benchmark_info()`** | `enable_benchmark=True` exposes native C++ TTFT/rates, free of the GIL and detokeniser chunking. A chunk is not a token | Timing `send_message_async` deltas only |
| Power/energy fields added (`avg_power_mw`, `energy_per_token_mj`, `power_source`) | A 3 W NPU and a 9 W GPU at equal latency are different operating points; a battery-life decision turns on this | Latency and memory only |

**Deferred, with the reason:** a `MeasurementSource` enum that forces an explicit
opt-in before mixing `vendor_published` rows with measured ones (belongs in the
planner query layer); `EnvironmentState` thermal/DVFS capture (belongs with the
session runner, which has the device in hand); golden contract tests against real
`download_profile()` payloads (needs a Workbench token).

**Schema 0.3 is additive except for the renames**, which are breaking for any
caller: `itl_p50_ms` set from a Qualcomm profile, `artifact_mb` from peak memory,
and `cold_start_ms` from first-load. No such records are persisted yet, so no
migration is needed — the ohlala importer is unaffected because it parses real
measured tables, not Qualcomm profiles.

**Suite:** 149 passed, 5 skipped (87 edge-related); `ruff` clean.

---

## 2026-12-05 — Retire the temporary review tooling

**Context.** The repo carried the review/consultation scaffolding used to
evaluate the codebase: `tools/gemini_review.py`, `tools/glm_review.py`,
`tools/gemini_code_review.py`, `tools/edge_design_consult.py`, `docs/reviews/`,
and `docs/REVIEW_CHECKLIST.md`. None is imported by the framework, by a gate, or
by a test. Ticket #23.

| Decision | Rationale | Rejected alternative |
|---|---|---|
| **Delete the review/consultation scripts and their artifacts** | They are process output, not product surface; the first design rule is *measured or labelled*, and a review artifact is neither. Keeping them invites treating review prose as code and adds ~2.4k lines of dead weight | Keeping them behind a documented extra |
| **Remove the `review` extra** (`google-auth`, `requests`) | Its only consumer was the deleted tooling; an extra with no consumer is a dependency the framework pays for but never uses | Leaving it declared "in case" |
| **Declare `probe-cloud = ["requests>=2.32"]`** | `tools/probe_fireworks.py` imports `requests` at module load. With `review` gone, that import had no declared owner and would rely on an unrelated package installing `requests` transitively | Relying on `[modal]`'s transitive `requests`, or a stdlib rewrite of the probe |
| **Regenerate `uv.lock`** | CI uses `uv sync --frozen`; a stale lock still declared the retired extra and its deps (`cryptography`, `google-auth`, `pyasn1*`), so frozen and non-frozen installs disagreed | Hand-editing the lock |
| **Leave `specs/**/DECISIONS.md` records intact** | They are append-only history; the removed tools are named there as provenance for past decisions, not as live code | Scrubbing historical references |

**Rejected exception considered and dropped:** keeping `gemini_code_review.py`
(the diff-review tool) as a "useful" carve-out. It is the same category as the
rest — a one-off reviewer — so it is removed too.

**Suite:** 222 passed, 14 skipped; `ruff` clean; `G-honesty` pass; `uv lock --check` clean.

## 2026-12-09 — CLI: the merge rule and the exit-code taxonomy are decided here, not in the spec

Two rules the `plan` command depends on had no home: 00-core's SPEC names the planner's *behaviour* ("3D
dominance, Amdahl ceiling, provenance-partitioned dossier, `recommend()`, CLI") but not how a command combines a
simulation with an existing store, and nothing anywhere fixed the process exit codes. Both were decided while
building `plan --environment` (#48) and are recorded here so a reader finds the rule instead of assuming the
spec covers it.

**Decision 1 — the merge.** `plan --environment` simulates the environment in-process and merges the result with
the evidence store **by `EvidenceRecord.id`**; on a collision the record whose `EvidenceStatus` is higher in the
trust lattice wins, so a projection can never displace a measurement. Rationale: ids are deterministic
(`deterministic_id`), so a merge is idempotent and re-running a plan cannot change the answer; and the trust
lattice already exists (§3), so the tie-break needs no new vocabulary. Rejected alternatives: *append both*
(a duplicate id in a dossier makes the frontier ambiguous); *always prefer the simulated record* (a projection
would overwrite a measurement — the exact dishonesty `min_trust` exists to prevent); *refuse to merge* (then
`--environment` is useless whenever a store exists, which is the normal case).

**Decision 2 — the exit codes.** `paretoplanner` distinguishes:

| Code | Meaning |
|---|---|
| `0` | the command did what was asked |
| `2` | usage: an unknown flag, an unknown identifier, an unreadable file, or a request the command cannot start |
| `3` | the answer exists but may not be emitted: a modelled-only recommendation without `--allow-modelled` (the dossier is still written, with `recommendation: null`) |
| `4` | the hardware says no: no candidate survived, an incompatible triple, or nothing with both a cost and a latency to plot |
| `5` | `doctor` found a fatal environment or registry failure |

Rationale: a script has to tell "you asked wrong" from "the answer is untrusted" from "the physical answer is
no". Collapsing `3` into `2` — the obvious shortcut — makes an untrusted answer look like a typo. Rejected
alternatives: *a single non-zero code* (callers then parse stderr); *exit `0` with a warning on `stderr`*
(silently succeeds in `set -e` pipelines, which is how an unlabelled recommendation reaches a slide).

**Where these are enforced.** The merge is `src/paretoplanner/planner/cmd_plan.py::merge_records` (a test asserts
measured wins on a collision); the codes are `src/paretoplanner/planner/cli_support.py::ExitCode` (tests assert
the integers, not the messages). The state-diagram note
(`docs/research/plan-pipeline-states.md`) cites both this entry and the SPEC/DECISIONS rows above, and marks the
two rules it could not cite as *no spec* rather than implying coverage that never existed.
