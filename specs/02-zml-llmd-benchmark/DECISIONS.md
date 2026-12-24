# DECISIONS — Spec 02 (zml-llmd-benchmark)

Append-only. Each entry: date, decision, rationale, alternatives rejected.

## 2026-12-02 — Gemini-4-neon review triage

**Artifact:** `docs/reviews/gemini-review-02-zml-llmd-benchmark-2026-12-02.md`
Model: `gemini-4-neon` (AI Studio). **21 findings: 8 BLOCKER, 10 MAJOR, 3 MINOR.**

**GLM-5.4 review — waived, with reason.** Z.ai returned `401 token expired or
incorrect` for the originally supplied key (a 64-char value whose halves were
identical), then `1113 Insufficient balance or no resource package` for the
replacement key in `.env` on every paid model (`glm-5.4`, `glm-4.6`).
`glm-4.5-flash` responded on the free tier but is not the requested reviewer.
Per this spec's own §12 offline-fallback clause, the review gate is satisfied by
Gemini-4-neon *plus* `docs/REVIEW_CHECKLIST.md`, and the waiver is recorded here
rather than silently dropped. Re-run `tools/glm_review.py` once the account is
funded; the tool and its documented endpoint are in place.

| # | Sev | Persona | Verdict | Rationale / action |
|---|---|---|---|---|
| 1 | BLOCKER | Tech Lead | **ACCEPT** | S3's gate demands a live 3-vendor hetjob on a cluster whose configuration §10 Q6 admits is unknown. Split: **S3a offline** (containerised `slurmctld`+`slurmd` with mock GRES/`Links`, verifying hetjob rendering, `job_ref`, `sacct` parsing — runs in CI) and **S3b live** (whatever real partition exists, with `--gpus-per-node=2` so TP=2 is actually exercised). Also accepted: 18 MI355X is not 8-GPU-chassis-aligned and 1 GPU/node forces TP=1, so the live gate must request multi-GPU nodes. |
| 2 | BLOCKER | Tech Lead | **ACCEPT** | `docker run --gpus=all` inside a Slurm step is wrong three ways: root `dockerd` is banned on HPC nodes, `--gpus=all` bypasses Slurm's `CUDA_VISIBLE_DEVICES` grant (breaking §4.8 identity), and `--shm-size=256GB` exceeds host RAM on 64–128 GB nodes. Fix: bind only granted devices, `--shm-size` default `min(64GB, 50% host RAM)`, and add Apptainer/Enroot/Pyxis as the Slurm-safe runtime. |
| 3 | BLOCKER | Design Critic | **ACCEPT — real bug** | §0 writes `backend.key`, §14's script checks `n.get("backend") == "llmd"` on a flat dict. Against the nested shape the assertion never fires and prints "clean" vacuously. Fix: typed `BackendRef(key, vendor)` with a model validator enforcing `key=="llmd" ⇒ vendor=="zml"`, plus a recursive assertion forbidding `\bllm-d\b` anywhere in a measured record. |
| 4 | BLOCKER | Design Critic | **ACCEPT** | Every load-bearing invariant (TP⇒`link_policy`, MIG⇒`util_pct is None`, None⇒`missing_reason`, measured⇒digest) is prose or a post-hoc script, not a type. Fix: discriminated sub-models on `EvidenceRecord` — `TopologySpec`, `SharingSpec`, `AllocationMeta`, `SoftwareProvenance`, and `OptionalMetric(value, missing_reason)` enforcing XOR at parse time. This is the same lesson as Gemini review #3/#4 on the core plan: invariants belong in the type system. |
| 5 | BLOCKER | Structural Validator | **ACCEPT** | Genuine self-contradiction: §1.4 says Metal has no `zml-native` path; §3.1 marks it ✅. Fix: `zml-native` is **not** Metal-capable (no bazel platform flag exists); the edge row becomes `mlx` + `llmd` only, and `(metal, zml-native)` is an explicit `infeasible` cell. |
| 6 | BLOCKER | Structural Validator | **ACCEPT** | `job_ref="<het_job_id>+<offset>"` yields three *distinct* strings, so "three records sharing one `job_ref`" is unsatisfiable. Fix: add `het_job_id` and `het_job_offset` to `config`; the gate requires one shared `het_job_id` with offsets `{0,1,2}`. |
| 7 | BLOCKER | Numerics | **ACCEPT** | `tok_s_per_gpu` conflates prompt and completion tokens, omits units, drops `ep_degree`/`dp_degree`, and is undefined for per-request vs aggregate wall. Fix: split `decode_tok_s_per_gpu` and `prefill_tok_s_per_gpu`, `total_gpus = tp*ep*dp`, seconds only, and tighten the sanity band from `10×` to `[0.5×, 2.0×]` so a 2× TP bug cannot hide. |
| 8 | BLOCKER | Numerics | **ACCEPT** | A single unstratified efficiency across mixed ISA and mixed compute/bandwidth regimes is physically meaningless, and `R²` alone is inflated by wide x-range leverage. Fix: explicit per-regime roofline equations, stratification by `(isa, engine, regime)`, ≥10 points per stratum (S2 must generate them), gate on `R² ≥ 0.9` **and** `MAPE ≤ 15%`. |
| 9 | MAJOR | Tech Lead | **ACCEPT** | No `HF_HOME` mount, so every container start re-downloads ~54 GB and pollutes `cold_start_ms`; unquantised 27B OOMs on 24–48 GB targets. Fix: read-only cache mount, pre-stage weights *before* the cold-start clock, per-VRAM-tier model matrix (8B BF16 / 27B FP8 or Q4). |
| 10 | MAJOR | Tech Lead | **ACCEPT** | Bare `srun` defaults to `--het-group=0`, idling 66 of 90 nodes; and hardcoded `gpu:h100` violates §4.3's own `slurmd -G` rule. Fix: explicit `--het-group=0,1,2` and GRES strings loaded from a per-cluster profile. |
| 11 | MAJOR | Tech Lead | **ACCEPT** | W1 scope is not solo-executable: 2 new planes, 4 platforms, 8 hardware targets, 4 workloads, 12 gates. Fix: **Spec 02 splits** — 02 (base: `llmd`+`vllm`, text `{rag, code}`, Metal + one CUDA node), 02b (`BazelExecutionPlane`), 02c (`SlurmExecutionPlane`, Intel/AMD). |
| 12 | MAJOR | Design Critic | **ACCEPT** | The "v5 rule" claim that adding ZML touches only `backends.py`, one `ServingPort` and one `ExecutionPlane` is falsified by this very spec, which changes the schema, client, importer, gates, calibrator and plotter. Fix: delete the false invariance claim and enumerate the actual core-contract extensions. |
| 13 | MAJOR | Design Critic | **ACCEPT** | `LlmdServingAdapter.launch()` hardcoding `docker run` fuses L2 with L3 and cannot run on Metal (no Docker GPU passthrough) or Slurm (needs `srun`+Apptainer). Fix: `ServingPort.launch()` returns a runtime-agnostic `LaunchSpec`; spawning belongs to `ExecutionPlane`. |
| 14 | MAJOR | Structural | **ACCEPT** | A post-hoc `scontrol show node` cannot prove a GPU was not drained *during* the run. Fix: snapshot `nvidia-smi -L`/`rocm-smi --showuniqueid` plus `scontrol show node -d` **before and after** the loop, embed both, and reject on either. |
| 15 | MAJOR | Structural | **ACCEPT** | Three broken cross-links: `ocr`/`voice` have no vision/audio engine in scope; `Qwen3.6-27B` is `infeasible` on `zml-native` so S5 has no shared model; `sglang` appears in S5 with no adapter. Fix: W1 workloads = text `{rag, code}`; add a canonical model matrix naming a `zml-native ∩ llmd ∩ vllm` model (`Llama-3.1-8B-Instruct`); drop `sglang` from S5. |
| 16 | MAJOR | Structural | **ACCEPT** | `G-offline` cannot pass while depending on live `slurmd -G` and account `MaxJobs`. Fix: a serialised `ClusterInventory` YAML consumed by both live discovery and offline validation; forbid `--exclusive` + `enforce-links` unless the inventory proves an all-to-all clique. |
| 17 | MAJOR | Numerics | **ACCEPT** | `argmax agreement ≥ 0.99` over autoregressive decoding is ill-posed — one BF16 tie flip cascades and collapses sequence agreement. `1e-2` logit L∞ is also tighter than BF16 ULP at \|logit\|=16. Fix: teacher-forced top-1 agreement over ≥1000 positions (via `zml-native`/logprobs), separate from prefix-match length; BF16 logit gate as `rtol=1e-2, atol=0.1` or KL ≤ 1e-3; distinct perplexity/KL gate for quantised runs. |
| 18 | MAJOR | Numerics | **ACCEPT** | Tier 3 projects `$/1M` with no cost equation at all. Fix: add the Cost Model subsection — `$/node-hr = CapEx/(years·8760·U) + kW·PUE·$/kWh + OpEx`, `$/1M_out = ($/node-hr / 3600) / decode_tok_s_per_node × 1e6` — and tag replica-scaling efficiency as an uncalibrated assumption. |
| 19 | MINOR | Design Critic | **ACCEPT** | `links_verified=true` is decorative: setting it when `--gres-flags=enforce-links` was requested is circular. Fix: replace with `LinkVerification(method, observed_topology, all_pairs_linked)` populated by probing granted devices (`nvidia-smi topo -m`, `rocm-smi --showtopo`). |
| 20 | MINOR | Structural | **ACCEPT** | `BazelExecutionPlane` has no transfer protocol, and `compile_ms` conflates Bazel build cache with ZML AOT time. Fix: specify the TAR transfer/exec, split `bazel_build_ms` (cold/warm) from `aot_compile_ms`, and `compile_ms=None` with `missing_reason="prebuilt_image"` for `llmd`. |
| 21 | MINOR | Numerics | **ACCEPT** | Missing validity controls: `--seqlen` mismatch across engines, unsalted prompts vs prefix cache, no warmup, no minimum N for p99, coordinated omission. Fix: pin `max_model_len` per workload, salt prompts or match cache flags, warmup + `N ≥ 500` for p95/p99, open-loop Poisson mode. |

### Consequence for delivery order

Findings 1 and 11 both say the same thing: the spec as written is three specs.
Adopted split, which is also the owner's stated preference ("first build the
base, then extend for testing other features"):

| Spec | Scope | Depends on |
|---|---|---|
| **02** (base) | `LlmdServingAdapter` + `LaunchSpec`, measurement client, `LocalExecutionPlane`, Metal + one CUDA node, text `{rag, code}` | core schema 0.3 |
| **02b** | `BazelExecutionPlane`, `zml-native`, attention-backend axis | 02 |
| **02c** | `SlurmExecutionPlane`, `ClusterInventory`, hetjobs, TP/links, AMD/Intel | 02, 02b |

## Review register

| # | Date | Reviewer | Scope | Findings | Disposition | Human sign-off |
|---|---|---|---|---|---|---|
| R1 | 2026-12-02 | `gemini-4-neon` | first full spec review | 21 (GLM-5.4 waived) | triaged above | ☐ |
| R2 | 2026-12-09 | `gemini-4-neon`, flex, medium | the nine inline `TODO` notes: class, verdict, replacement text, gate | 9 (one per TODO) | applied — every TODO became prose, a task or a stated boundary; two premises refuted (all S1..Sn unbuilt; no HIP shim needed) | ☐ |

**Why a TODO audit is a review, not an edit.** Neo evaluated each note against the verified state of the code
(`infra/` and `serving/` hold only `__init__.py`; `zml-native` is not registered) and against the specs that now
own the vocabulary. Two notes asserted things that were false; one asserted a need that should be refused.

## 2026-12-24 — S3.4 `LaunchSpec` Contract (Ticket `#10`, Finding #13 Implementation)

Implements Finding #13 above (`ServingPort.launch()` returns a runtime-agnostic `LaunchSpec`; spawning
belongs to `ExecutionPlane`):

- `LaunchSpec` lives in `src/paretoplanner/ports/__init__.py` (re-exported from `paretoplanner.serving`) as a
  frozen Pydantic `BaseModel` (`extra="forbid"`) with fields `engine`, `image`, `argv`, `env`, `ports`,
  `gpu_request`, `volumes`, and optional L0 `target_key`.
- Contains **zero** process/subprocess/container-spawning logic; L3 `ExecutionPlane` implementations
  (`LocalExecutionPlane`, `ModalExecutionPlane`, and future `SlurmExecutionPlane`/`K8sExecutionPlane`) consume
  `LaunchSpec` to render or execute it on their respective infrastructure.
