# DECISIONS — Spec 13, runtime & middle layer (slice S2)

Append-only. Each entry: date, decision, rationale, alternatives rejected.

## 2026-12-05 — spec number is 13

**Decision.** The S2 slice (S2.1–S2.4) is specified as **Spec 13**, not 04.

**Rationale.** The ladder's `04`–`11` are the planned Wave-1 layers and `00-core/DECISIONS.md` #18
reserves `12` for the TRT-LLM serving adapter. `tools/check_spec_index.py` enforces unique ids across
the live and roadmap tables, so the slice takes the next free id, `13`. This indexes the spec without
renumbering the roadmap or editing the `04`/`06` references elsewhere.

**Alternatives rejected.** `04` (collides with the grammar-decoding roadmap row and the "Specs 04/06"
quality-suite reference); `12` (reserved for TRT-LLM); a non-numeric id such as `S2` (breaks the
numeric ladder convention the index checker is written against).

---

## 2026-12-05 — architecture authored by `gemini-4-neon`, then verified

**Decision.** The architecture (§2–§9: the memory-economics-oracle framing, the four Mermaid diagrams,
the input/output/hyperparameter tables, the module contract) was authored by `gemini-4-neon` (AI Studio
transport, `GEMINI_API_KEY`) from the ticket, the sibling S2 tickets, and the framework contract. The
model's numbers were then verified by hand against the repository formula before landing.

**Rationale.** The owner asked for `gemini-4-neon` to write the architecture. Its worked path reproduces
exactly against `ModelArchSpec.kv_bytes_per_token = 2*L*H_kv*d_head*(kv_bits/8)`:

| Quantity | Model output | Hand check | Verdict |
|---|---|---|---|
| `kv_bytes_per_token` (L32, Hkv8, d128, fp16) | `131 072 B` | `2*32*8*128*2 = 131 072` | ✅ |
| `bytes_per_block` (block 16) | `2 097 152 B` | `131 072*16` | ✅ |
| VRAM KV budget (24 GB, 16 GB weights, 0.9) | `5.6 GB → 2670 blocks` | `0.9*24-16 = 5.6` | ✅ |
| `max_concurrent_sequences` (4 k ctx) | `10` | `floor(2670/256)` | ✅ |
| `prefill_saved_ms` (256 blocks @ 40 k tok/s) | `102.40 ms` | `256*0.4` | ✅ |
| RAM `transfer_ms` (25 GB/s) | `21.47 ms` | `256*0.002097152/25*1000` | ✅ |
| NVMe `transfer_ms` (3.5 GB/s) | `153.39 ms` | `256*0.002097152/3.5*1000` | ✅ |

**Alternatives rejected.** Landing the model output verbatim (it used `_count`/`_elements` field
suffixes that conflict with the repo's unit-in-name rule and drifted from the ticket's symbol names);
re-deriving the architecture without the model (the owner asked for it, and the diagrams are the
deliverable).

---

## 2026-12-05 — review triage

| # | Finding (from the authored architecture, re-read against the repo) | Verdict | Rationale / action |
|---|---|---|---|
| 1 | Model named fields `num_layers_count`, `head_dim_elements`, `blocks_per_gpu` returns a tuple | **ACCEPT (adjusted)** | Kept the ticket's names (`num_layers`, `num_kv_heads`, `head_dim`, `block_size`, `kv_bits`) and the `_bytes`/`_gb`/`_blocks` unit suffixes; `blocks_per_gpu` returns `(int, FeasibilityReason)` so the rejection reason travels with the number |
| 2 | Model used `usable_vram_fraction = 0.9` as a local default | **ACCEPT (adjusted)** | Reused from `simulate/roofline.VRAM_USABLE_FRACTION`; the spec forbids a second copy (§10, open question 3) |
| 3 | Model's `kv_footprint_gb` defaulted to block-aligned | **ACCEPT** | Kept, with an explicit `paged_block_aligned: bool = True` argument — the ticket's `kv_footprint_gb(seq_len, batch)` is the aligned case |
| 4 | Model proposed `break_even_gbps` | **ACCEPT** | Added to the output contract: it is the single number that tells an operator how fast a tier must be, and it makes the flip testable by changing one input |
| 5 | Model's `safety_margin` default `1.0` in the signature, `1.15` in the tables | **ACCEPT (resolved)** | Signature default `1.0` (pure arithmetic); `1.15` is the *modelled* planning default the caller passes. Documented in §7(c) |
| 6 | Model implied the oracle owns the block manager / eviction | **REJECT** | Out of scope per the ticket ("this is the arithmetic the planner prices, not a runtime"). §3 states no allocation/eviction is implemented; the state diagram is the *priced* lifecycle |
| 7 | Model's sequence diagram labelled a phone NPU and a rack in one run | **ACCEPT (clarified)** | Kept as the two-endpoints illustration but stated explicitly that no vendor branch exists — same equations, different tier inputs |
| 8 | Model added a `vram_transfer_gbps` hyperparameter | **DEFER** | VRAM read bandwidth is already `ISATarget.mem_bandwidth_gbs`; a separate field risks drift. Recorded as a hyperparameter for clarity only, sourced from the target |
| 9 | Model proposed a `provenance` field on `TierBreakEven` | **ACCEPT** | Matches the repo's trust lattice; every oracle output carries its provenance so a modelled tier verdict cannot enter a measured frontier |
| 10 | Model's gate list was prose, not a table | **ACCEPT (reformatted)** | Rewritten as the four `G-kv-*` gates in §11, matching the house gate-table style the index checker parses |

**Open, carried into §14:** tier-bandwidth home (S2.2 `DataNode`/`WanLink` vs the target), `block_size`
as workload knob vs target default, and whether `simulate/roofline` imports `usable_vram_fraction` from
the oracle. All three are resolved by the S2.1 landing commit, not by this spec.

---

## 2026-12-05 — delegation aim added (owner scope), 5th gate

**Decision.** Spec §2a now states the module's purpose as the owner framed it: decide how much of a
request a small specialised model on the edge can finish, and how much must escalate to a server
reasoning model for the extended thinking trace. The cross-model handoff is expressed as one more
`tier_break_even` — the edge device is a tier, the WAN is the link, reuse is legal only when the KV
geometry and `kv_bits` match. A `handoff_break_even()` function and a fifth gate (`G-kv-handoff`) were
added, and the index gate count moved `4 gates` → `5 gates`.

**Rationale.** This is the product decision the module exists to serve. Framing it as a tier move reuses
the exact S2.1 arithmetic instead of inventing a second cost model, and the `kv_bits`/geometry guard
encodes the repository invariant that a reused block must have been produced under the same settings.

**Alternatives rejected.** A separate "cascade spec" (the handoff is the same break-even; a second
module would duplicate the arithmetic and split provenance); raw cross-architecture KV transfer as the
default (illegal for different `num_layers`/`num_kv_heads`/`head_dim`, so the default is recompute with
reuse as the legal exception).

---

## 2026-12-05 — references added, papers mapped to parameters/benchmarks/algorithms

**Decision.** Added [`REFERENCES.md`](REFERENCES.md): 27 papers found with the `alphaxiv` skill, each
mapped to the ticket it justifies (S2.1 #3, S2.2 #4, S2.3 #5), the parameter it fixes, the benchmark
shape to simulate, and the algorithm to implement. Spec §15 links it; tickets #3/#4/#5 carry the
per-ticket tables.

**Rationale.** The owner asked for the papers that justify the design selection and for the correct
parameters, benchmarks, and algorithms. Anchoring each default to a primary source (PagedAttention
`block_size` 8–16; StreamingLLM sinks; TTKV differential K/V; AceSpec cascade; ML-Triton layout
encoding; Hexagon-MLIR fusion) removes the "why 16?" and "why this tier?" questions from review.

**Provenance.** Every quoted figure is `vendor_claim` and never enters a `measured` frontier — the
same rule `tools/check_provenance_honesty.py` enforces. Papers set defaults, choose benchmark shapes,
and sanity-band our own measurements; they are not evidence.

**Alternatives rejected.** Putting the papers only in ticket comments (they belong with the spec, which
is the durable artifact); asserting a paper's number as if measured (violates the one non-negotiable
rule).

---

## 2026-12-05 — hardware-agnostic integration research (seam map)

**Decision.** Added [`docs/research/hardware-agnostic-integration.md`](../../docs/research/hardware-agnostic-integration.md):
the vendor library map and the eight-seam integration pattern. Spec §16 links it; ticket #5 (S2.3) carries
the seam table.

**Rationale.** Wrapping vendors is an N×M explosion; wrapping the **seams** the ecosystem has already
converged on collapses it. The eight seams — graph/IR (StableHLO+PJRT), kernel/DSL (Triton/Gluon, HF
`kernels`), attention backend, KV transfer/offload (LMCache/KVBM/HiCache), serving (OpenAI-compatible),
transport (NIXL/RDMA/EFA), routing (EPP), verification — each have a portable contract, so a new vendor
is one `SeamAdapter`, not an edit to `simulate/`.

**Gaps found in `targets/gpu_adapters.py` / `backends.py`:** Modular MAX/Mojo (now source-available),
concrete KV-tier connectors (LMCache/KVBM/HiCache), NIXL as a first-class transport, TensorRT-LLM
(reserved Spec 12), HF `kernels` hub, Triton **Gluon**, Pallas/XLA/IREE/Helion, EPP routing, and an Intel
path — via OpenVINO/llama.cpp-SYCL, because **IPEX-LLM was archived 2026-01-28**. JetStream was archived
2026-02-01 (TPU serving is `tpu-inference` now).

**Alternatives rejected.** One adapter per vendor per layer (N×M, drifts); building on IPEX-LLM (archived);
treating NIXL as a sub-detail of one comm adapter (it is the transport contract).

**Provenance.** The map cites repos and vendor docs only; every figure is `vendor_claim`.

---

## 2026-12-05 — S2.1 implemented (ticket #3 → status:test)

**Decision.** Landed `runtime/kv_cache.py` (pure arithmetic), `runtime/integrations.py` (optional
LMCache / Dynamo KVBM / NIXL config translators), and `runtime/__init__.py` exports; added the
`kv-offload` extra to `pyproject.toml`; moved `simulate/roofline.py`'s `VRAM_USABLE_FRACTION` to import
from the oracle so there is one source of truth.

**Rationale.** The ticket's subtasks and acceptance criteria are met with independent hand-arithmetic
tests (no value asserted from the code under test). 25 tests across unit / integration / e2e; the e2e
test asserts the oracle and the roofline reject the same configuration.

**Alternatives rejected.** Putting the vendor config in `kv_cache.py` (keeps the core pure and the
integrations optional); a second `0.9` literal in the oracle (drift — Spec 13 §14 Q3); a mandatory
`lmcache`/`nixl` dependency (violates the graceful-degradation rule).

**Evidence.** `pytest -q` green; `ruff` clean; `check_provenance_honesty` + `check_spec_index` pass.

---

## 2026-12-05 — integrative hybrid edge→cloud→Modal test

**Decision.** Added `tests/test_hybrid_edge_cloud_e2e.py` (phone MLX + Apple laptop MLX + Modal across
L4/A100/H100/B200) and a new `apple/a18-pro` target; generated `docs/research/hybrid-edge-cloud-kv-specs.md`.

**Rationale.** The owner asked to test the actual configuration end to end. The test is offline and
deterministic (no Modal spend); a single live probe is budget-guarded to < $2 via `estimated_cost_usd`.

**Key findings (asserted).** Host RAM always pays to spill, but **NVMe's verdict flips with the
generation**: worth spilling on Ada/Ampere (slow prefill) and not on Hopper/Blackwell (fast prefill).
Cross-architecture escalation (0.5B phone → 70B) is `incompatible_kv_geometry`; same-model edge/cloud
reuse flips on WAN bandwidth.

**Alternatives rejected.** A live-everything test (breaches the $2 budget, non-deterministic);
hard-coding the phone as a Qualcomm NPU (the owner's setup is MLX/Metal on Apple silicon).

---

## 2026-12-05 — real probe-driven end-to-end test (measurements, not literals)

**Decision.** Added `tools/probe_host.py` (Apple M4 + connected iPhone), extended
`tools/probe_nvidia_modal.py` with measured device-memory and host-RAM bandwidth, and added
`tests/test_real_probe_e2e.py`, which probes the live configuration and computes the KV values from the
measurements (the `ISATarget` is rebuilt with the measured capacity/bandwidth via `dataclasses.replace`).

**Rationale.** The earlier hybrid test used modelled tier parameters; the owner asked for a real test
that pings the configuration. The probes measured: Apple M4 92.5 GB/s unified / 2.02 GB/s NVMe / 0.74
usable; L4 233.6 GB/s (0.78× datasheet); A100-40GB 1373.9 GB/s (0.88× datasheet, `fp8_native=false`).

**Budget.** ~$0.07 per full run; gated by `PARETO_PROBE_TESTS=1` and guarded < $2.

**Alternatives rejected.** Reading a cached probe JSON (the owner rejected cached/modelled values);
probing the iPhone's bandwidth from the host (not possible — its memory stays `vendor_claim`).

---

## 2026-12-06 — independent review triage (`gemini-4-hydrogen`, high reasoning) and the §9 amendment

**Decision.** Triaged the independent review of the S2.1 landing (PR #27) and amended Spec 13 §9 so the
code and the spec agree:

1. `handoff_break_even` now returns a dedicated **`HandoffBreakEven`** instead of reusing
   `TierBreakEven`. The handoff prices a *whole prefix*, not one block, so its latencies are
   prefix-level (`transfer_ms`, `server_prefill_saved_ms`) and it carries no misleading
   `tier_capacity_gb=0.0` / `tier_capacity_blocks=0` placeholders. `worth_handoff` replaces
   `worth_spilling` on that type.
2. `KVPlan` and `plan_kv` carry a **`provenance`** field/argument, forwarded to every tier verdict, so a
   caller with measured inputs can label them instead of being forced to `modelled`.
3. §9's `FeasibilityReason` literal now includes `incompatible_kv_geometry` (it was in the code but
   missing from the spec).
4. §9's export sentence now lists `HandoffBreakEven`, `KVPlan`, and `plan_kv`, and states that the
   optional integration translators are re-exported (config surfaces only — still no I/O).

**Rationale.** The gating review was run by `gemini-4-hydrogen` (`thinkingLevel: high`, 2026-12-06) — a
*different* model from the architecture author (`gemini-4-neon`) — against the spec text, the decision
log, ticket #3, and the full code diff. It confirmed the arithmetic and four of the five gates, and
independently reproduced all seven hand-arithmetic anchors. It failed `G-kv-units` and raised the
findings below. Every finding is triaged; the code and the spec now match.

**Findings triage (11 findings + 1 non-issue):**

| # | Finding | Verdict | Action |
|---|---|---|---|
| 1 | `test_real_probe_e2e.py::test_host_probe_returns_real_measured_values` runs unconditionally and asserts `chip == "Apple M4"`, so `pytest -q` fails on Linux CI (`ubuntu-latest`) | **ACCEPT** | Gate with `skipif(not (PROBE_TESTS and ON_APPLE_SILICON))` — opt-in, per CONTRIBUTING's live-test rule; assert `chip.startswith("Apple M")` |
| 2 | `tools/probe_nvidia_modal.py` computes `vram_gb` with `1024**3` (GiB), violating §10 SI-GB | **ACCEPT** | Divide by `1e9`; drop the reverse conversion in the test |
| 3 | `handoff_break_even` returns prefix-level ms in `*_per_block` fields and a `0.0` capacity placeholder | **ACCEPT** | New `HandoffBreakEven`; §9 amended (this entry) |
| 4 | `handoff_break_even` omits the `safety_margin >= 1.0` guard that `tier_break_even` has | **ACCEPT** | Add the guard |
| 5 | `plan_kv`/`KVPlan` carry no `provenance` | **ACCEPT** | Add the field/argument and forward it |
| 6 | `blocks_per_gpu` / `tier_break_even` / `max_concurrent_sequences` do not reject impossible inputs | **ACCEPT** | Validate `vram_capacity_gb > 0`, `weights_gb >= 0`, `tier_capacity_gb >= 0`, `seq_len >= 0` |
| 7 | `test_hybrid_edge_cloud_e2e.py` re-declares `0.9`/`0.90` | **ACCEPT** | Import `USABLE_VRAM_FRACTION` |
| 8 | `tools/probe_host.py` silently falls back to `or 0` / `or 1` | **ACCEPT** | Report `None` for `ram_gb`, `usable_fraction_measured`, `memory_size_gb`, and `gpu_working_set_gb` when unreadable |
| 9 | `integrations.py:lmcache_env` does not validate `l1_size_gb` | **ACCEPT** | Raise on `l1_size_gb <= 0` |
| 10 | `test_real_probe_e2e.py` uses the magic number `DRAFT.params_b * 1.0`; `test_hybrid_edge_cloud_e2e.py::test_laptop_draft_fits_but_is_tighter_than_the_phone_budget` asserts only `>= 1` with no hand calc | **ACCEPT** | Reuse `w_draft` from the quant format; add the hand calc (`4768` blocks / `119` sequences) |
| 11 | `runtime/__init__.py` exports integration symbols beyond §9 | **ACCEPT** | Document the re-exports in §9 |
| 12 | `ruff` "cannot be verified from the diff" | **REJECT** | Not a code finding; `ruff check src tests tools` was run and is clean |

**Second pass (`gemini-4-hydrogen`, high reasoning, same day).** A re-review of the fixed revision found
the remaining drift below; all of it is fixed here:

- **§9 name drift.** The spec's §9 contract used `FeasibilityReason` while the code exports
  `KVFeasibilityReason`; §9 now uses `KVFeasibilityReason` throughout.
- **§9 missing contract.** `KVPlan` and `plan_kv` were only named in prose; both are now in §9's
  Python block, with the `provenance` field/argument.
- **§9 export list.** §9 now lists every symbol `runtime/__init__.py` exports (`KVFeasibilityReason`,
  `Provenance`, `USABLE_VRAM_FRACTION`, `NixlTransport`, and the `*_AVAILABLE` flags included).
- **§2a formula typo.** `server_prefill_saved_ms` was written `block_size / server_prefill_tok_s * 1000`;
  corrected to `prefix_tokens / server_prefill_tok_s * 1000` (whole-prefix semantics).
- **`kv_footprint_gb` edge case.** A negative `seq_len` with `paged_block_aligned=False` returned a
  negative float; it now raises `ValueError`.
- **Host probe gated opt-in.** `test_host_probe_returns_real_measured_values` now runs only with
  `PARETO_PROBE_TESTS=1` on Apple Silicon, so a default `pytest -q` never writes the 1 GiB NVMe probe
  file or requires `mlx`.
- **Laptop hand calc.** `test_laptop_draft_fits_but_is_tighter_than_the_phone_budget` now asserts the
  exact `4768` blocks / `119` sequences and that it is tighter than the phone's `762`.

**Evidence after the fixes.** `uv run pytest` → 302 passed, 17 skipped (the host probe is now opt-in); `ruff` clean;
`check_provenance_honesty` and `check_spec_index` pass. New tests cover the `HandoffBreakEven` contract,
the `safety_margin` guard, `plan_kv` provenance, and the input validation.

**Alternatives rejected.** Reusing `TierBreakEven` for the handoff and merely renaming fields (it still
carries block-shaped capacity fields that do not apply to a WAN hop); leaving `plan_kv` provenance as an
owner-side convention (the repository rule is "measured or labelled", so it must be a parameter).

## 2026-12-07 — S2.3 seam landed (steps 1–7): a published standard, distribution-based detection, verification instead of assertion

**Decision.** The lowering seam is three modules with one contract: `standards/stage_intent.py` (the
published `paretoplanner.stage-intent` v1.0.0 vocabulary), `standards/kernel_backends.py` (vendor stage APIs
and their hardware envelopes) and `targets/dsl_lowering.py` (`LoweringRegistry` → `LoweredPlan`), consumed by
`simulate/efficiencies.py`, which nothing in `simulate/` may bypass.

**The standard is published, not internal.** Five stages (`prefill`, `decode`, `preprocess`, `postprocess`,
`etl`) with a checked-in machine-readable artifact (`stage-intent.v1.json`) that a contract test compares
against the code. Additive-only: a sixth stage is a v1.x addition, never a rename.

**Rationale.** No installed library names all five stages. vLLM and FlashAttention cover prefill/decode,
Qualcomm AI Hub Workbench covers preprocess/postprocess, and ETL belongs to the data plane. The alternative
was a private enum with five adapter tables and no way for a vendor to meet us halfway; a published artifact
lets a plugin author read the vocabulary without depending on our package.

**Backends are identified by distribution, not import name.** `flash-attn` and `flash-attn-4` both import as
`flash_attn`; `importlib.metadata` answers which wheels are installed, `find_spec` answers whether a
submodule exists, and hardware gating follows the compute-capability envelope (FA-4 refuses below sm_100
before any import). An installed wheel that does not expose the symbol still cannot report
`technique_verified`.

**Verification, not assertion.** A plugin reports `technique_verified=True` only after the package imports
and the symbol binds to a real callable; otherwise the plan says unverified and names it in `notes`.
`supports()` is total — a missing wheel returns `False` rather than raising — so absence falls through to
`BackendEfficiencyPlugin` instead of failing a plan. A kernel DSL that prices no stage (Triton) is
`probe_only`. `resolve()` raises `LoweringMissError` with the reason and the candidate list; there is no
default efficiency.

**Precedence is `calibrated` > plugin > backend basis.** A plugin may only *name* the technique whose bound it
reports; only `simulate/calibrate.py` (≥3 real rows) moves the dial. A miss now propagates instead of
silently becoming the backend default.

**Evidence.** 409 passed, 24 skipped; `ruff` clean; G-honesty and spec-index pass. Byte-identity after the
refactor proven against `origin/main` (`43e04ccb0a6bcccd`, `fc18d020305d73cf`). Live validation:
FlashAttention-3 on Modal H100 (sm_90, capability `[9,0]`, `flash_attn` 2.8.3.post2, dense prefill, varlen,
paged decode and `bert_padding` unpad/pad round-trip exact) and FlashInfer 0.7.3 on a Qovery L4 pod
(capability `[8,9]`, `BatchPrefillWithPagedKVCacheWrapper` bound); FlashAttention-4 correctly refused on sm_89.

**Alternatives rejected.** *An internal `Stage` enum with vendor adapters* (unpublishable, and every vendor
adds a table). *Detecting packages by import name* (silently mis-attributes FA-4 to an FA-2 install).
*Trusting a configured backend string as proof of execution* (this is exactly the FA-3/Ampere confusion fixed
in `5e3db7e`). *Letting a plugin raise on missing hardware* (turns a clean fall-through into a failed plan).
*Defaulting a missed stage to the backend basis inside the plugin* (hides the miss from calibration).

**Still open in this ticket.** Step 6 `DataNode.etl_lowered_plan()` waits on a `StageIntent.ETL` plugin and is
deferred behind #31 (data-plane timing tier); the ETF path should land with the measurement that prices it.

## 2026-12-07 — S2.3 step 6: the ETL stage is priced from the data plane, through real framework adapters

**Decision.** `StageIntent.ETL` gets a real implementation: a `DataNode` declares its corpora as
`pipelines:` (`PipelineSpec` — source kind, sink kind, format, transform, write disposition), an adapter
registry executes them against an installed framework (`dlt`, Dagster, `google-cloud-bigquery`, or DuckDB as
the no-framework baseline), the run is measured (`EtlRun`: rows, bytes, wall, CPU, CPU-busy fraction), and
`DataNode.etl_lowered_plan()` prices the stage from that measurement. `etl_feeds_the_accelerator()` converts
the accelerator's token rate into the row rate the corpus implies and returns
`etl_bound | balanced | accelerator_bound`.

**Why the ISA registry is not used for ETL.** `LoweringRegistry.resolve` validates `(ISATarget,
RuntimeBackend)` before consulting plugins, which is the right question for a kernel and the wrong one for
data movement: no GPU capability answers "how fast can this host ingest a corpus". The ETL plugin therefore
registers in its own `DATA_PLANE_REGISTRY` and returns the same `LoweredPlan` type, so `simulate/` and the
dossiers consume one shape while the ISA registry keeps a truthful candidate list (it now lists *nothing*
for ETL rather than naming a plugin that would refuse it).

**Why a published declaration instead of a hard-coded loader.** "Adaptable to any data configuration the
model or the fine-tuned kernel needs" is a declaration problem. With `pipelines:` in the environment YAML,
re-pointing a corpus from Parquet to a warehouse, or swapping the benchmark set for a calibration set, is an
edit to data — not to Python. The declaration is validated at load (impossible sink/format pairs, `merge`
without a primary key, duplicate destination tables), so a configuration that cannot mean anything fails
before a run is paid for.

**Why engagement precedes measurement.** A pipeline that "succeeds" while loading nothing has produced no
data-plane number. `EtlNotEngaged` names `no_rows_loaded`, `no_bytes_loaded`, `missing_columns` or
`zero_elapsed`; only a run that moved data becomes `EtlRun(provenance="measured")`. This is the same rule the
KV seam and Spec 14 use, applied to the third stage family.

**Measured, not assumed** (`docs/results/dlt-dataplane-throughput.md`, 2026-12-07, Apple silicon 10 vCPU):
`dlt` → DuckDB 12 888 rows/s at 50 k rows; `dlt` → Parquet 55 426 rows/s; the raw DuckDB baseline
1 196 647 rows/s; `cpu_busy ≈ 0.10`. Two consequences were designed in rather than discovered later: the plan
compares **rows against rows** (the loader's `file_size` is compressed, so comparing it to a declared raw
MB/s would understate every run), and `eff_flops` is the *measured* CPU busy fraction, because raising
`vcpu_count` alone does not move a single-threaded extract path.

**Rejected alternatives.** *Price ETL from the node declaration alone* (that is what the `modelled` label is
for, and it is now explicit rather than silent). *`dlt` only* (Dagster owns scheduling/lineage and BigQuery
owns the warehouse path; the seam is a protocol, so all three fit). *`Client.query(...).result()`* (documented
unbounded wait when a `jobs.getQueryResults` response is lost — `query_and_wait` is used instead). *Probe
BigQuery by constructing a client* (credential resolution can reach the metadata server: a network call
disguised as a health check). *Write our own loader for the "no framework" case* (DuckDB already is that
baseline, and the tests assert the two agree on rows).

**Evidence.** 471 passed, 25 skipped; `ruff` clean; `check_spec_index` (15 gates) and
`check_provenance_honesty` pass. New suites: `tests/dataplane/{test_dataplane_spec,test_dataplane_contract,
test_dataplane_dlt,test_dataplane_dagster_bigquery,test_dataplane_declaration,test_dataplane_lowering}.py`.

## 2026-12-07 — data-plane review triage (`gemini-4-hydrogen`, flex tier): 4 blockers, 4 majors, 1 minor — all fixed

Review of the S2.3 step 6 change found nine defects. Each is listed with the defect, then what changed.
The two most serious were both *honesty* defects rather than crashes: numbers that looked measured but were
not.

- **BLOCKER — the lake count followed a hard-coded `*.parquet` glob.** `dlt` gzips `jsonl`/`csv`
  (`…jsonl.gz`), so those formats reported zero rows and a successful load was refused as
  `no_rows_loaded`. Now the glob follows `file_format` and matches both bare and gzipped names, reading with
  `read_parquet` / `read_json_auto` / `read_csv_auto`.
- **BLOCKER — the reported destination was dlt's *staging* file.** `job.file_path` pointed at a
  `_dlt_pipeline_state…jsonl.gz` bookkeeping file. The record now reports the declared DuckDB path or lake
  root, and lake bytes are the files that run actually wrote.
- **BLOCKER — counts included data from earlier runs.** Destination cardinality was reported as
  `rows_loaded`, so an `append` run's `rows_per_s` inherited everything already loaded. Counts are now
  restricted to this run's load ids (`_dlt_load_id` in DuckDB, load-id file prefixes in the lake), with a
  regression test that a second run of 7 rows after 100 reports 7.
- **BLOCKER — `eff_flops=1.0` from an unread CPU clock, on a plan labelled `measured`.** Now raises
  `unmeasurable_cpu_time`; the caller prices from the declaration (`modelled`) instead. A measured plan
  always means the CPU fraction was observed.
- **MAJOR — `supports()` claimed more than the adapters execute.** `DltAdapter` listed `sql_database` while
  `_source()` raised for it; `DagsterAdapter` claimed sources its fallback loader cannot read; both claimed
  `transform_sql` support while only the DuckDB baseline implements the `transformed` contract; BigQuery
  silently mapped `merge` to append and the DuckDB baseline ignored the disposition. Now `supports()`
  declares exactly what runs — `sql_database` and `transform_sql` are refused, `merge` is `dlt`-only,
  Dagster delegates to its nested loader, and the baseline implements `append` for real.
- **MAJOR — the filesystem source hardcoded a CSV reader.** The shipped example declares
  `*.parquet`, which would have been parsed as CSV. The reader is now chosen by suffix, and an unreadable
  suffix makes `supports()` false rather than failing mid-run.
- **MAJOR — a mis-typed `quant` was silently dropped**, pricing a measured run as unmeasured. Now raises
  `invalid_run`.
- **MAJOR — the merge test asserted `>= 1`.** It now asserts the exact per-run count, the surviving table
  cardinality and that the replaced value is present; `append`, transform refusal, parquet sources and
  disposition handling gained their own tests.
- **MINOR — `vcpu_count <= 0` divided by zero** instead of pricing. Now `invalid_vcpu_count`.

**Evidence after the fixes.** 488 passed, 25 skipped; `ruff` clean; `check_spec_index` (15 gates) and
`check_provenance_honesty` pass. The throughput table in `docs/results/dlt-dataplane-throughput.md` was
re-measured after the counting fix (the numbers moved by under 5 %, which is the useful confirmation that
the single-run figures were never wrong — only the multi-run ones were).

## 2026-12-07 — S2.4 validated against an engine, on two hardware profiles

The tier arithmetic is now checked against the thing it claims to model. Recorded run:
`docs/results/s2.4-two-profile-validation.md`.

**Profile A — cluster (GKE L4 + CPU node + S24).** vLLM 0.34.0 serving Qwen2.5-7B-AWQ reported
`num_gpu_blocks=14848`, `block_size=16`, `kv_cache_max_concurrency=58.0`, `kv_cache_size_tokens=237568`,
`gpu_memory_utilization=0.9`. Our oracle, fed the engine-implied non-KV footprint (7.977 GB), predicts
**14 822 blocks (−0.18 %)** and reproduces **58** sequences-per-4096 exactly.

**The finding worth keeping is about the input, not the arithmetic.** With a naive AWQ weight estimate
(4.2 GB) the same code over-predicts by **27.7 %** — it would have promised ~4 100 blocks the engine does
not have. The engine's own numbers imply 7.977 GB of non-KV memory, i.e. weights **plus CUDA graphs,
activations and allocator slack**, which no weight-count term can see. Planning rule adopted:
`weights_gb = params_b × bytes_per_weight × 1.9 (±10 %)` until a calibration run replaces the 1.9, and
`weights_gb` stays an explicit labelled parameter. A test now asserts the naive estimate *keeps* failing,
so nobody "fixes" the tolerance instead of the input.

**Measured server-side, not inferred from a client timer.** `/metrics` gave prefill **2 519 tok/s**
(`kv_computed_tokens_sum / prefill_time_sum`), decode **52.8 tok/s** (18.9 ms ITL), server TTFT **110 ms**
against a client TTFT of **371.7 ms**. So **262 ms — 71 % of every user-visible TTFT on this path — is the
WAN and gateway, not the model.** Prefix caching was provably engaged: 17 712 hits / 26 412 queries (67.1 %).

**Tier verdicts on the real CPU node** (measured 0.172 GB/s overlay read, 25 GB/s host RAM assumed):
host-ram spilling beats re-prefill by **172×**; NVMe by only **1.19×** — it passes, but a 17 % slower disk
or a `safety_margin` of 1.2 (6.40 ms > 6.351 ms saved) flips it. Both bounds are pinned, because a marginal
verdict that is only ever asserted as "true" is not tested.

**The edge→cloud handoff is refused for two independent reasons.** Phone SLM (Llama-3.2-1B, 16 L/8 KV/64 d)
→ 7B server: `incompatible_kv_geometry`, so re-prefill is mandatory; and even if geometry permitted it, the
0.0671 GB payload takes **34.7 s** on the measured 1.93 MB/s link against **813 ms** of re-prefill — the
link is **43× below break-even**. On a consumer WAN the answer is "send tokens, not KV", decided on measured
inputs rather than a paper bandwidth.

**Profile B — serverless (Modal H100 + S25/S26).** Measured H100 80 GB HBM3, `[9,0]`, 2 923 GB/s DRAM and
**10.6 GB/s host-RAM** (so host spilling is 0.087 ms/block, still 73× inside break-even). Edge tiers are
priced with **zero** tiers on purpose: a phone has one unified memory pool and no separately-costed host or
NVMe link, so a spill verdict there would be fiction. Concurrency on 12 GB unified: Llama-3.2-1B **61** @
4096, Qwen3-1.7B **16** @ 4096.

**A product-relevant coverage gap, recorded rather than papered over.** No published LLM runtime covers the
**Snapdragon 8 Gen 3 (S24)**: `qai-hub-models perf` returns nothing for seven LLM recipes, and
Llama-3.2-1B's `supported_chipsets` omits sm8650 (it starts at 8 Elite / sm8750). The S24 hardware is
capable (Hexagon v75, fp16, weight sharing) — the runtime family does not target it. Any plan that assumed
"S24 for the edge SLM" needs an S25-class handset or a rented-device GGUF measurement. Substituting S25
numbers and calling them S24 would have hidden exactly this.

**Alternatives rejected.** *Trust the oracle because its hand-arithmetic unit tests pass* (they only prove
internal consistency — the engine disagrees by 28 % on the input). *Loosen the block tolerance to the naive
number* (that is fitting the model to the wrong input). *Use client TTFT as the prefill rate* (it is 3.4×
the truth on this path because the WAN dominates). *Price a phone's NVMe tier* (no measured link, no
separate tier: a fabricated verdict). *Report S25 results as S24 results* (see above).

**Gates.** `G-kv-engine` added (11 → 16 gates in Spec 13): concurrency exact, blocks within 2 %, and the
naive-estimate over-prediction asserted. A live re-check runs behind the new `vllm-endpoint` gate and
passed against the running cluster.

## 2026-12-07 — the SLM tier is measured by us on LFM2, and the phone gap is recorded, not filled with vendor numbers

**Decision.** The edge/SLM tier is measured with **Liquid AI LFM2** checkpoints loaded and timed by this
repository's own scripts, on hardware we control. No vendor-published per-device figure appears in the
results document, and `vendor_claim` no longer appears in it at all.

**Measured (2026-12-07), batch 1:**

| Model | Where | dtype | prefill tok/s | decode tok/s | memory |
|---|---|---|---|---|---|
| LFM2-350M | Modal L4 | fp16 | 11 169 | **45.5** | 754 MB |
| LFM2-1.2B | Modal L4 | fp16 | 10 871 | **44.3** | 2 384 MB |
| LFM2-350M | Apple-silicon host | fp32 | 642 | **5.2** | 2 409 MB RSS |

**Two findings, both from the measurements rather than from a model of them.** First, a **3.4× larger model
in the same family decodes at the same rate** on the same GPU (44.3 vs 45.5 tok/s) — at batch 1 this regime
is launch- and dependency-bound, so an edge candidate does not have to be the smallest model in the family.
Memory, by contrast, scales with the weights (3.2× peak for 3.4× params), which is what actually constrains
the phone. Second, the **same checkpoint on the same-family CPU is 8.7× slower in decode and 17× slower in
prefill** (5.2 vs 45.5), which is the accelerator tier's entire rationale, quantified on our own hardware.

**Why no phone number.** Three concrete blockers, recorded in the results document: Device Run (rented
physical phone) is allowlist-only — the API lists a physical Galaxy S24 but exposes no session creation;
QAI Hub's ONNX→QNN converter rejected our LFM2 graph at three successive gates (`--truncate_64bit_io`
mandatory for int64 ids, opset-17 `Unsqueeze` axes must be rank-1, then `Input model … does not have a
producer`), four compile jobs spent; and a self-contained fp32 graph is 1.33 GB, which this link uploads at
~1.5 MB/s (57 MB in 37 minutes), so each attempt costs most of an hour before the compiler starts.

**Alternatives rejected.** *Keep the vendor per-device table and label it* (the owner's requirement is our
own measurement; a vendor number is not evidence of anything we can reproduce). *Report the S25 numbers as
S24* (they are different SoCs, and the S24 has no LLM runtime coverage at all). *Report a decode number from
a graph we could not get a compiler to accept* (that is a guess with a device name attached). *Skip the
phone entirely* (the gap is now a documented, actionable list: DDP allowlisting, a `qnn_dlc` export recipe,
or a locally attached Android device).

## 2026-12-08 — correction: the 0.18 % block agreement was circular, and one doc claimed it as validation

**Decision.** The S2.4 results document and the cross-check tests now label the "oracle predicts 14 822 blocks,
0.18 % from the engine" result for what it is: a **consistency check**, not agreement with reality.

**Why.** The input was back-solved. To price 14 822 blocks the test needs a non-KV footprint, and it took that
footprint from the engine's own numbers (`21.6 GB usable − 13.623 GB of KV = 7.977 GB`). Feeding a value
derived from the engine's block count into the formula and recovering the engine's block count is
`f(f⁻¹(y)) == y`: it cannot fail, and it says nothing about whether the model of memory is right. The
retrospective review of the eleven unreviewed commits caught this, and it was the third of four blockers found
in that review of the tests alone.

**What is actually established, and stays.** With a *naive* AWQ weight estimate (4.2 GB) the oracle
over-predicts by **27.7 %**, and the engine's own reserve is **7.977 GB** — derived, not measured. The
arithmetic inverts exactly; the footprint is the unknown. That is why `weights_gb` is a declared, labelled
parameter, and why the planning rule is a calibration factor (`× 1.9 ± 10 %`) rather than a model.

**What would make it a real validation.** vLLM's startup memory profile (weights / non-torch / KV split) is
printed at boot and was not captured. Capturing it on the next live run gives an independent `weights_gb`, at
which point the comparison becomes evidence rather than algebra.

**Alternatives rejected.** *Keep the 0.18 % claim with a caveat buried in §8* (the table is what people read).
*Delete the comparison entirely* (the inversion property is still worth pinning — it catches an arithmetic
regression in `blocks_per_gpu`). *Loosen the tolerance so the naive estimate passes* (fitting the model to the
wrong input is the failure mode this repository exists to prevent).

## 2026-12-17 — S3.2 `scope="data_etl"` and `DltPipelineAdapter` step-by-step measurement

**Decision.** Add `"data_etl"` to `paretoplanner.evidence.Scope`, exclude non-`serving_e2e` records from
`planner.core.compute_frontier()`, and implement `DltPipelineAdapter` + `MockDataAdapter` behind
`DataPipelinePort` (`pipeline/data_adapters.py`), delegating directly to `dlt.Pipeline.extract()`,
`.normalize()`, and `.load()` (`ExtractInfo`, `NormalizeInfo`, `LoadInfo`) with millisecond boundary
conversion and bare-install `DataPipelineExtraError("missing_extra", extra="data")`.

**Why.** `dlt` ingestion and chunking belong to Amdahl's host-side wall time (`layer="L1"`,
`scope="data_etl"`), never to a `serving_e2e` Pareto frontier. Calling `dlt`'s three step methods
preserves per-phase timings (`extract_ms`, `normalize_ms`, `load_ms`) and `NormalizerBypass` telemetry
while keeping `[data]` strictly optional.

**Alternatives rejected.** *Pool `data_etl` records into `compute_frontier()`* (an ETL job's MB/s and
CPU cost are not serving tokens/s or TTFT). *Wrap only `dlt.pipeline.run()`* (loses per-phase
`extract`/`normalize`/`load` breakdown required by `DataPipelinePort`).
