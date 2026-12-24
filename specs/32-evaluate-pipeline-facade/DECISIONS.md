# Decisions — Spec 32 (`evaluate_pipeline()` Facade & SME Profiles)

Append-only log of specification review decisions for `#9` (`[S3.3]`).

---

## 2026-12-23 — S3.3 Pre-Implementation Spec Review (Ticket `#9`)

| # | Decision | Rationale |
|---|---|---|
| 1 | **Dedicated Spec 32 folder (`specs/32-evaluate-pipeline-facade/`)** | Separates the L2 end-to-end facade contract and the 5 grounded SME reference profiles from the L1 runtime middle layer (Spec 13) and the MLIR IR dialect (Spec 16), satisfying `check_spec_before_code.py` and `check_spec_index.py`. |
| 2 | **5 grounded SME YAML profiles under `examples/sme-profiles/`** | Every profile is anchored to published foundational-lab and empirical engineering literature (`llm-d`/AWS, NVIDIA Dynamo NIXL, Anthropic Contextual Retrieval & Prompt Caching, Mistral 3/4 + vLLM, Pareto Atlas `arXiv:2609.17863`, MIST `arXiv:2504.09775`, DualPath `arXiv:2602.21548`, ScalableRAG `arXiv:2607.25135`) and uses only verified targets in `paretoplanner.targets.TARGETS`. |
| 3 | **`render_targets` backed by `ClusterPort` in `AdapterRegistry` + CLI `--render-targets`** | Satisfies both `#9`'s `render_targets=("k8s", "terraform")` signature and AC 3 ("The facade adds no behaviour the CLI cannot reproduce") without pulling live K8s/Terraform execution out of Roadmap Spec 08. Bare-install-safe `K8sClusterRenderer` (RFC-1123 sanitized YAML) and `TerraformClusterRenderer` (JSON-escaped HCL) live in `src/paretoplanner/ports/__init__.py` and are registered in `default_registry()`. |
| 4 | **Data-plane hook (`data_adapter` / `data_source` / `data_context`) routed through `ExecutionPlane`** | Enables Permutation (a) (`dlt→RAG→90-GPU rack`) to execute real `DltPipelineAdapter` ingestion into the injected `EvidenceStore` and automatically populate `data_etl_amdahl` while excluding `scope="data_etl"` from `serving_e2e` frontiers. |
| 5 | **Frozen `PipelineResult` with explicit `recommendation=None` gate** | When `allow_modelled=False` and no feasible measured records exist, `PipelineResult.recommendation` is `None` and `recommendation_reason` names the refusal and modelled count — enforcing `G-honesty` identically to `paretoplanner plan`. |

---

## 2026-12-24 — Independent Review Triage (`google-vertex/gemini-4-hydrogen`, medium thinking)

| # | Severity | Finding | Disposition & Verification |
|---|---|---|---|
| 1 | **BLOCKER** | `build_plan_dossier` received `PlannerConstraints` as positional `workload_name`, silently dropping `constraints` | **FIXED** (`src/paretoplanner/planner/facade.py`): pass `resolved_workload.name` and `constraints=req.constraints or PlannerConstraints()`; asserted in `test_constraints_filter_out_points_exceeding_slo`. |
| 2 | **MAJOR** | `run_plan()` used `workload_path` while `evaluate_pipeline()` used `resolved_workload.name`, breaking CLI parity on `dossier["workload"]` and manifests | **FIXED** (`src/paretoplanner/planner/cmd_plan.py`): `run_plan()` uses `loaded_workload.name` when `isinstance(loaded_workload, WorkloadSpec)`; exact equality asserted in `test_cli_plan_reproduces_facade_render_targets`. |
| 3 | **MAJOR** | Passing `request` + keyword args silently discarded keyword overrides | **FIXED** (`src/paretoplanner/planner/facade.py`): sentinel `_UNSET` raises `ValueError` on mixed invocation; asserted in `test_request_plus_kwargs_raises_value_error`. |
| 4 | **MAJOR** | `SPEC.md §4.1` and `DECISIONS.md` #3 out of sync with hardened typed `PipelineResult` and standalone `ClusterPort` renderers | **FIXED** (`SPEC.md §4.1` and `DECISIONS.md` #3 updated). |
| 5 | **MAJOR** | `docs/sme-pareto-live-benchmark.md` missing `modelled` labels on Section 1 roofline/KV table, unattributed composite quality scores, and single-pair vs YAML fleet distinction | **FIXED** (`docs/sme-pareto-live-benchmark.md`): explicit `modelled` provenance on Section 1 & assumed quality anchors, plus explicit single-pair vs multi-node YAML fleet note. |
| 6 | **MAJOR** | Missing tests for `PlannerConstraints`, duplicate-ID `measured > modelled`, `request + kwargs`, missing `data_source`, defective `pipeline_ir`, `layer` filtering, and exact CLI manifest equality | **FIXED** (`tests/pipeline/test_evaluate_pipeline.py`). |
| 7 | **MINOR** | `K8sClusterRenderer` RFC-1123 sanitization and `TerraformClusterRenderer` HCL escaping | **FIXED** (`src/paretoplanner/ports/__init__.py`): `_rfc1123_label()` + `json.dumps()` HCL literals; tested in `test_cluster_renderers_sanitize_k8s_names_and_escape_hcl`. |
| 8 | **MINOR** | `render_targets` accepted bare `str` and `layer` filter scope undocumented | **FIXED** (`src/paretoplanner/planner/facade.py`): bare `str`/`bytes` raises `TypeError`; `layer` docstring clarified to match `paretoplanner plan --layer`. |
| 9 | **MINOR** | `PipelineResult.recommendation_reason` docstring inaccuracy | **FIXED** (`src/paretoplanner/planner/facade.py`). |
| 10 | **MINOR** | Unknown `--render-targets` on CLI raised raw `KeyError` | **FIXED** (`src/paretoplanner/planner/cmd_plan.py`): catches `KeyError` and raises `CliError("unknown_render_target", ..., exit_code=ExitCode.USAGE)`; tested in `test_cli_unknown_render_target_returns_usage_error`. |
| 11 | **MINOR** | Optional path fields (`environment`, `evidence_store`, `plot_dir`) allowed whitespace-only strings | **FIXED** (`src/paretoplanner/planner/facade.py`): `@field_validator` rejects blank strings. |
| 12 | **NIT** | Section 5 `Pipeline IR` (`None` ms) vs Section 3 (`Host Share %`) explanation | **FIXED** (`docs/sme-pareto-live-benchmark.md`). |
| 13 | **NIT** | Local untracked PNGs and unstaged `tools/probe_modal.py` | **NOTED**: untouched local developer files remain excluded from commits on this branch. |
