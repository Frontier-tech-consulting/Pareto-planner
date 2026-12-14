# Spec 15 — L0/ISA contract: the hardware and kernel vocabulary every other layer keys on

**Layer:** L0 (vocabulary contract — distinct from 01's L0 *authoring*) · **Wave:** W1
**Status:** IN PROGRESS — 11/11 gates green. The status stays `IN PROGRESS` on purpose: two scope questions
(§6.3 whether `GPU_ADAPTERS` belongs here, §6.4 whether #16 splits) are genuinely unsettled, and `IMPLEMENTED`
would claim they are closed. `tools/check_spec_index.py` permits `11/11` under `IN PROGRESS`; flipping to
`IMPLEMENTED` additionally requires a per-row `Status` column.
**Home:** `src/paretoplanner/targets/` (ISA, presets, backends, gpu_adapters, probes) ·
`src/paretoplanner/standards/kernel_backends.py` (`StageIntent` itself is Spec 13's; consumed here) ·
`docs/l0-isa-design-review.md` (the #16 artifact)
**Ticket:** #16 (design review). This spec supersedes it in scope: #16 asked for a *document*; this asks for
a *contract* with gates, and the document becomes one of those gates.
**Neighbours:** Spec 01 (kernel *authoring*), Spec 02 (engine benchmarking, L0–L3), Spec 03 (edge SDKs, L4),
Spec 13 (runtime middle layer, L1), Spec 14 (e2e benchmarks, L1–L4)

> **Why this spec exists.** Every other spec keys on vocabulary this one owns: `ISA`, `ISATarget`,
> `RuntimeBackend`, `QuantId`, `LoweredPlan`. That vocabulary lives in code and in three different specs'
> footnotes, so a reviewer cannot find the contract in one place — and a change to it (a new ISA, a new backend,
> a new kernel package) has no gates to satisfy. Spec 01 writes kernels, Spec 02 benchmarks engines, Spec 13
> consumes the seam; **none of them owns the taxonomy they share.**

---

## 1. Problem

Three concrete symptoms, all observed:

1. `docs/l0-isa-design-review.md` — the file #16 promised — **has never existed**. The architecture claim
   ("llama.cpp-shaped backend matrix, ZML-shaped lowering seam") lives in chat logs, so it cannot be reviewed or
   falsified.
2. The taxonomy drifted before: the L0/ISA review document was *reclassified as post-hoc documentation*
   (`specs/00-core/DECISIONS.md` row 5) precisely because it had been treated as an architecture-locking gate
   without gates.
3. Adding hardware has no checklist. `ISA` has **10 members**, `TARGETS` **16** presets, `BACKENDS` **13**
   engines, `QuantId` **13** formats, `KERNEL_BACKENDS` **5** packages, `GPU_ADAPTERS` **23** declared adapters —
   and the only thing telling a contributor what else must change is reading the source.

## 2. What this spec owns (and what it explicitly does not)

| Owns | Evidence it already exists |
|---|---|
| The **ISA vocabulary** and the rule that a new ISA is an enum member + a probe + a backend, never a branch | `targets/isa.py` (10 members), `targets/probes.py` (`PROBES`, 10 entries) |
| **Target presets** and their provenance: `status` + `source`, folded through the trust lattice | `targets/presets.py` (16 presets: 12 `vendor_claim`, 4 `arch_ready`) |
| The **backend matrix** `RuntimeBackend × ISA × QuantId` | `targets/backends.py` (13 backends, `resolve()` → `ResolutionVerdict`) |
| **Kernel-package identity** by distribution, gated by hardware envelope, verified by symbol binding | `standards/kernel_backends.py` (`KERNEL_BACKENDS`: 5 packages, `rank_backends_for_target`, `kernel_generation_for`, `load_kernel_backend`, `resolve_symbol`) |
| The **declared adapter taxonomy** (what a vendor claims, before any probe) | `targets/gpu_adapters.py` (23 adapters) |
| The **lowering protocol and registry**: `LoweringPlugin` (four methods), `LoweringRegistry` (ordering, miss type, `probe_only`), `supports()` totality | `targets/dsl_lowering.py` |
| The **verdict L1+ consumes**: `resolve()` → `ResolutionVerdict` with a named `reason` | `targets/backends.py` |

| Explicitly does **not** own | Owner |
|---|---|
| Writing or tuning kernels (RMSNorm, FlashAttention forward, tile GEMMs) | Spec 01 (L0 authoring, separate repo) |
| Benchmarking an inference engine or allocating a cluster | Spec 02 (ZML/LLMD, L0–L3) |
| KV tiering, the ETL seam, prefill/decode partition | Spec 13 (L1) |
| Edge SDK probing, on-device runtimes | Spec 03 (L4), roadmap 11 |
| End-to-end benchmark scenarios and acceptance for them | Spec 14 |
| MoE kernels, quantisation/calibration, K8s/KEDA | roadmap 05, 06, 08 |

**Rule for the boundary.** If a change alters *what hardware or kernel packages we can name and price*, it lands
here. If it alters *how fast a named configuration is*, it lands in the spec that measures it. The test is the
gate table: this spec's gates are all about vocabulary, provenance and totality — never about throughput.

## 3. Data contracts

- **`ISA`** (10 members): `cuda, rocm, oneapi, metal, vulkan, sycl, neon, avx, npu, cpu`. Additive only: a new
  member is an enum value plus a probe plus at least one backend, or `doctor` fails
  (`registry:target_backend_coverage`).
- **`ISATarget`**: `vendor, family, slug, isa, device_class, mem_kind, peak_flops{quant: this}, mem_bandwidth_gbs,
  mem_capacity_gb, smem_kb, interconnect, power_w, street_usd, compute_capability, status, source, notes`. Units in
  names; `status` is **derived** (gate G-isa-provenance), and `source` is mandatory for anything above
  `unverified` — the derivation folds a missing source to `unverified` for *every* tier, not just `measured`.
- **`RuntimeBackend`**: `key, isa, quant{...}, efficiency{prefill, decode}, status`. A backend declares what it
  supports; it does not declare how fast it is.
- **`QuantId`** (13): `bf16, fp16, fp8-e4m3, int8, int4-awq, int4-gptq, nvfp4, gguf-q8_0, gguf-q4_k_m, mlx-8bit,
  mlx-4bit-g64, qnn-w8a8, qnn-w4a16`. An edge declaration with no matching id must **fail closed**
  (`unmapped_edge_numerics`), never be mapped to a near neighbour — that rule was learned in #47.
- **`KernelBackendSpec`**: identified by **distribution** (`flash-attn`, `flash-attn-4`, `flashinfer`,
  `triton`, `torch-sdpa`), because `flash-attn` and `flash-attn-4` share the import name `flash_attn`.
  Carries `stage_mapping` (onto `StageIntent`) and a `hardware_envelope` (minimum compute capability).
- **`ResolutionVerdict`**: `target_key, backend_key, quant, compatible, reason`. `reason` is a named cause
  (`ok`, `wrong_isa`, `quant_unsupported`, `compute_capability_too_low`, …), never a bare `False`.

## 4. Acceptance gates

**Status is honest, not flattering.** All gates are green, and the review that produced this table is the reason they are listed rather than glossed: four of them
were cited against tests that would have passed even if the property were violated.

| Gate | Threshold | Status |
|---|---|---|
| **G-isa-vocabulary-backends** | Every `ISA` used by a target has ≥1 backend; `doctor` fails (`FATAL isa_without_backend`) when one does not | ✅ `tests/planner/test_cli_simulate_and_doctor.py::test_an_isa_without_a_backend_is_fatal` |
| **G-isa-probe-coverage** | Every `ISA` member has an entry in `PROBES`, so "we support this silicon" is never a matrix entry without a way to observe it | ✅ `tests/targets/test_isa_contract.py::test_every_isa_member_has_a_probe` |
| **G-isa-no-vendor-branch** | `simulate/` and `planner/` contain no branch on a vendor string or an `ISA` member. Requires a static scan (AST or a allowlisted grep) of those two trees | ✅ `tools/check_no_vendor_branches.py` (AST scan of `simulate/` and `planner/`) + `tests/targets/test_isa_contract.py::test_the_guarded_trees_branch_on_no_vendor_or_isa` and `::test_the_scanner_catches_a_planted_leak` |
| **G-isa-extensibility** | Registering a new plugin changes the outcome *only* by being registered: the simulation output for an unchanged pool is byte-identical | ✅ `tests/simulate/test_simulate_efficiencies.py::test_registering_a_plugin_needs_no_edit_to_simulate` |
| **G-isa-distribution** | Kernel packages are identified by distribution, not import name — enforced for *every* entry that declares one, not only where two names collide — and the hardware envelope is checked **before** any import | ✅ `tests/standards/test_kernel_backends.py::test_flash_attn_4_is_not_satisfied_by_a_flash_attn_install`, `::test_hardware_envelope_gates_flash_attention_4_before_any_import`, and `tests/targets/test_isa_contract.py::test_all_kernel_packages_declare_a_distribution_and_an_envelope` (generalised over every entry) |
| **G-isa-totality** | `supports()` never raises for an absent wheel, an unsupported ISA or a below-envelope device | ✅ `tests/targets/test_isa_contract.py::test_ranking_is_total_for_a_target_below_every_envelope`, `::test_ranking_answers_for_every_registered_target`, `::test_every_registered_plugin_supports_is_a_bool_for_any_intent` |
| **G-isa-provenance** | A target's tier is derived: a tier above `unverified` with no `source` folds down, for **every** tier, and `targets --status` follows a status that changes | ✅ `tests/planner/test_cli_taxonomy.py::test_a_target_with_no_source_cannot_claim_a_tier`, `::test_the_status_filter_is_derived_so_a_moved_status_changes_the_output` |
| **G-isa-probe-not-measured** | A probe result can never be written as a `measured` record | ✅ `tests/targets/test_probes.py::test_probe_result_cannot_become_a_measured_record` |
| **G-isa-adapters-declared-only** | All 23 `GPU_ADAPTERS` declare `arch_ready` or `vendor_claim`; none declares `measured` or `modelled` | ✅ `tests/targets/test_isa_contract.py::test_no_adapter_claims_to_be_measured` (the record gained a provenance field: `GpuAdapterSpec.status`, default `arch_ready`) |
| **G-isa-review-documented** | `docs/l0-isa-design-review.md` exists; every **repo** path it names resolves; every row's `Rejected because` is non-empty; rows that are seams say `seam only`; rows for things we do not build say `not built` | ✅ `tests/standards/test_l0_isa_review_doc.py` (paths resolve, every row states a disposition and a reason, zero targets are `measured`) |
| **G-isa-quant-fail-closed** | An edge numerics declaration with no matching `QuantId` fails closed by name (`unmapped_edge_numerics`) and is reported as a skipped candidate — never mapped to a near neighbour | ✅ `tests/planner/test_hybrid_fleet_e2e.py::test_a_declaration_we_cannot_price_fails_closed_by_name` |

**11 of 11 gates green.** Five were red when this spec was indexed; closing them produced two new checks
(`tools/check_no_vendor_branches.py` and the review-document gate) and three tests that hold invariants the
earlier tests only gestured at. One of them found a real defect: `flashinfer`, `triton` and `torch-sdpa`
declared no distribution, so their identity fell back to the import name.

## 5. Non-goals

- **No throughput numbers.** This spec never states a tok/s, a latency or a price; those belong to 01/02/13/14.
- **No new dependency.** The ISA/backend layer is data plus `importlib`; a kernel package is optional everywhere.
- **No benchmark harness.** `docs/l0-isa-design-review.md` compares *mechanisms*, not measurements: "we adopt
  llama.cpp's GGUF packaging" is a design statement, not a claim that our numbers match theirs.
- **No re-litigation of Spec 13 §8.** The lowering seam's *behaviour* (precedence, calibration) is Spec 13's;
  this spec owns only the **vocabulary** the seam is keyed on. §7 records that boundary explicitly.

## 6. Decisions taken at indexing (2026-12-09)

1. **Does L0/ISA deserve a spec at all?** — **Yes, decided.** Indexed as `IN PROGRESS 6/11`. The alternative
   (fold §2 into `00-core/SPEC.md`) was rejected because 00-core is cross-cutting and indexed `IMPLEMENTED`; a
   layer's gates inside it would make its own gate count meaningless. The "red at birth" worry was about the
   *status*, not the index row: `IN PROGRESS` with red gates is what the ladder expects, and the checker accepts
   it (verified). What must wait is the `IMPLEMENTED` stamp.
2. **Layer column.** — **Answered:** `L0 (vocabulary contract)`. `01` owns L0 *authoring*, this spec owns the
   vocabulary those kernels are priced with; the parenthetical keeps the two distinguishable in the index.
3. **Does `gpu_adapters.py` belong here?** 23 adapters describe what a vendor *declares*; they are closer to Spec
   02's benchmark surface than to the ISA vocabulary. Either they are named here as declared-only records, or
   they move.
4. **Ticket split.** #16 is one ticket ("design review"); this spec implies at least two deliverables (the
   document; the two pending gates). Split, or keep #16 as the umbrella?

## 7. Boundary with Spec 13 (recorded so it cannot drift)

| Concern | Owner |
|---|---|
| `ISA`, `ISATarget`, `RuntimeBackend`, `QuantId`, kernel distribution identity, hardware envelope | **this spec** |
| `LoweringPlugin` **protocol** (the four methods), `LoweringRegistry` (ordering, miss type, `probe_only`), `supports()` totality | this spec (vocabulary) |
| `LoweredPlan` **fields and their meaning** (`eff_flops`, `eff_bw`, `tile_bytes` from `smem_kb`, `arithmetic_intensity` left `None` rather than guessed, `technique`/`technique_verified`, `kernel_backend`, `kernel_generation`), and the rule that a plugin names a technique but never manufactures uplift | **Spec 13 §8** — confirmed by reading it: §8 lists exactly those fields and that rule |
| Lowering **precedence** (calibrated > plugin > backend basis), calibration (≥3 rows), what may move a dial | **Spec 13 §8 / §11** |
| Stage vocabulary (`StageIntent` v1, 5 members) and its published artifact | **Spec 13** (`standards/stage_intent.py`), consumed here |
| KV geometry, tier break-even, hand-off | Spec 13 |
| Kernel **authoring** and its parity/IR gates | Spec 01 |

A change that edits both sides (e.g. adding a stage) must add a row here **and** amend Spec 13, with a
`DECISIONS.md` entry in each.

## 8. Cross-spec check (done 2026-12-09, before indexing)

Read against the four neighbour specs. Two findings changed *this* draft; one is a defect in a neighbour and is
recorded here rather than fixed silently, because it is not this spec's file to edit.

**1. `LoweredPlan` is already documented — in Spec 13 §8, not here.** The first draft of this spec claimed
ownership of the `LoweredPlan` *fields*. Spec 13 §8 lists them explicitly (`eff_flops`, `eff_bw`, `tile_bytes`
from `smem_kb`, `arithmetic_intensity` `None` rather than guessed, `technique` + `technique_verified`,
`kernel_backend`, `kernel_generation`) and states the "name but never manufacture uplift" rule. **Corrected:**
this spec owns the *protocol, registry and totality*; §8 of Spec 13 keeps the field semantics. A duplicate claim
in two specs is exactly how they drift.

**2. Spec 02's tier tables name four target keys that do not exist.** `specs/02-zml-llmd-benchmark/SPEC.md` §3.1
lists `cpu/x86-avx512`, `cpu/arm-neon`, `qualcomm/hexagon-npu` and `nvidia/hopper-h100`; the registry contains
`generic/x86-avx512`, `generic/arm-neon`, `qualcomm/snapdragon-8gen3-adreno-750` and `nvidia/hopper-h100-sxm`.
Four of four are wrong, so a reader (or a future test) following that table lands nowhere. **Not fixed here** —
Spec 02 owns that file. Proposed: a one-line correction in Spec 02 plus a gate there that every target key in a
spec table resolves against `TARGETS`. This spec's own key claims are all real (`16 targets`, `13 backends`,
`10 ISA members`, `5 kernel packages`, `23 adapters`, statuses `12 vendor_claim` / `4 arch_ready`), each
verified by running the registry, not by reading it.

**3. No neighbour claims the vocabulary.** Spec 01 never names `ISA`/`RuntimeBackend` (it lives in another repo);
Spec 03 is about SDK probing; Spec 02 *registers* `RuntimeBackend{zml-native, llmd}` — registration is an action
in that spec, the type is defined here. No conflict.

### Open question this raises

Should the ladder carry a **cross-spec gate**: every backticked identifier a spec names (`TARGETS` keys, symbol
names) must resolve in code? It would have caught finding 2 mechanically. Cost: one script, plus a waiver
mechanism for names that legitimately do not exist yet (an implementation plan often names a symbol before it is
written). I would scope it to *target/backend keys only* — those are data, never aspirational.
