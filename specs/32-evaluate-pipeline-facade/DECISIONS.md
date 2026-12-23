# Decisions — Spec 32 (`evaluate_pipeline()` Facade & SME Profiles)

Append-only log of specification review decisions for `#9` (`[S3.3]`).

---

## 2026-12-23 — S3.3 Pre-Implementation Spec Review (Ticket `#9`)

| # | Decision | Rationale |
|---|---|---|
| 1 | **Dedicated Spec 32 folder (`specs/32-evaluate-pipeline-facade/`)** | Separates the L2 end-to-end facade contract and the 5 grounded SME reference profiles from the L1 runtime middle layer (Spec 13) and the MLIR IR dialect (Spec 16), satisfying `check_spec_before_code.py` and `check_spec_index.py`. |
| 2 | **5 grounded SME YAML profiles under `examples/sme-profiles/`** | Every profile is anchored to published foundational-lab and empirical engineering literature (`llm-d`/AWS, NVIDIA Dynamo NIXL, Anthropic Contextual Retrieval & Prompt Caching, Mistral 3/4 + vLLM, Pareto Atlas `arXiv:2609.17863`, MIST `arXiv:2504.09775`, DualPath `arXiv:2602.21548`, ScalableRAG `arXiv:2607.25135`) and uses only verified targets in `paretoplanner.targets.TARGETS`. |
| 3 | **`render_targets` backed by `ClusterPort` in `AdapterRegistry` + CLI `--render-targets`** | Satisfies both `#9`'s `render_targets=("k8s", "terraform")` signature and AC 3 ("The facade adds no behaviour the CLI cannot reproduce") without pulling live K8s/Terraform execution out of Roadmap Spec 08. Thin `k8s` and `terraform` `ClusterPort` adapters delegate to existing `deploy/k8s_wrapper.py` and `deploy/opentofu.py`. |
| 4 | **Data-plane hook (`data_adapter` / `data_source` / `data_context`) routed through `ExecutionPlane`** | Enables Permutation (a) (`dlt→RAG→90-GPU rack`) to execute real `DltPipelineAdapter` ingestion into the injected `EvidenceStore` and automatically populate `data_etl_amdahl` while excluding `scope="data_etl"` from `serving_e2e` frontiers. |
| 5 | **Frozen `PipelineResult` with explicit `recommendation=None` gate** | When `allow_modelled=False` and no feasible measured records exist, `PipelineResult.recommendation` is `None` and `recommendation_reason` names the refusal and modelled count — enforcing `G-honesty` identically to `paretoplanner plan`. |
