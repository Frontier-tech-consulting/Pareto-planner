# Spec 32 — `evaluate_pipeline()` End-to-End Facade & Heterogeneous SME Reference Profiles

- **Layer:** L2 (Planner & Pipeline Facade)
- **Wave:** W1
- **Status:** IN PROGRESS
- **Delivering ticket:** `#9` (`[S3.3] evaluate_pipeline() end-to-end facade`)
- **Depends on:** Spec 00 (`ports`, `evidence`), Spec 13 (`runtime`, `environments`, `data_adapters`), Spec 16 (`pipeline` MLIR IR & dossier)

---

## 1. Problem & Outcome

Wiring workload validation, environment simulation, host-CPU `dlt` ETL measurement, evidence
merging, MLIR pipeline IR verification, Pareto frontier computation, SVG/Markdown rendering, and
cluster manifest export currently requires calling four separate modules (`environments`,
`simulate`, `pipeline`, `planner`). A team evaluating ParetoPlanner will not stitch a dozen calls
together to get one decision dossier.

This specification defines:
1. **The single synchronous facade** `paretoplanner.pipeline.evaluate_pipeline(...)` with typed
   `PipelineRequest` input, frozen `PipelineResult` output, injected ports (`ExecutionPlane`,
   `AdapterRegistry`, `EvidenceStore`, `DataPipelinePort`), and strict CLI parity with
   `paretoplanner plan`.
2. **Five grounded Small-and-Medium Enterprise (SME) reference profiles** under
   `examples/sme-profiles/`, derived from published foundational-lab and production engineering
   architectures rather than synthetic toy configs.

---

## 2. Real-World Architectural Grounding (Foundational Labs & SME Production)

Modern production LLM inference is no longer a single monolithic GPU server. Published production
architectures and empirical studies establish five structural laws that `evaluate_pipeline()` and
its reference profiles must capture:

| Theme | Verified Primary Sources | Quantitative Architectural Finding |
|---|---|---|
| **Prefill / Decode (PD) disaggregation & KV transfer** | AWS + `llm-d` ([AWS ML Blog](https://aws.amazon.com/blogs/machine-learning/introducing-disaggregated-inference-on-aws-powered-by-llm-d), [`llm-d` P/D Docs](https://llm-d.ai/docs/architecture/disaggregation/pd-disaggregation)), NVIDIA Dynamo NIXL ([NVIDIA Technical Blog](https://developer.nvidia.com/blog/nvidia-dynamo-accelerates-llm-d-community-initiatives-for-advancing-large-scale-distributed-inference)) | Prefill is compute-bound (FLOPS); decode is memory-bandwidth-bound (HBM). Separating `role=prefill` and `role=decode` pools with RDMA/NIXL KV transfer prevents long prompts from stalling decode ITL and lets each pool scale independently. |
| **Shared KV / Prompt Caching & Contextual RAG** | Anthropic ([Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval), [Prompt Caching](https://claude.com/resources/articles/prompt-caching)), ScalableRAG (`arXiv:2607.25135`) | Contextual Embeddings + BM25 + Reranking cuts top-20 retrieval failures by **67%**. Caching shared prefixes reduces 100k-token TTFT by **79%** (`11.5s → 2.4s`) and input cost by **90%**, shifting the bottleneck to ingestion (`dlt`/corpus prep) and prefix-cache hit rate. |
| **Frontier MoE + Edge Dense Cascades** | Mistral AI + vLLM + Red Hat AI ([NVIDIA Mistral 3 Blog](https://developer.nvidia.com/blog/nvidia-accelerated-mistral-3-open-models-deliver-efficiency-accuracy-at-any-scale), [vLLM Mistral Large 4 Blog](https://vllm.ai/blog/2026-10-29-mistral-large-4), [Red Hat AI Day-0 Guide](https://developers.redhat.com/articles/2025/12/02/run-mistral-large-3-ministral-3-vllm-red-hat-ai)) | Organizations pair frontier FP8/NVFP4 cloud models (`Mistral Large 3/4` with cross-layer KV sharing + speculative decoding) on H200/Blackwell/MI355X with small dense edge models (`Ministral 3` 3B/8B/14B in Q4/FP8/W8A8) on laptops, NPUs, and air-gapped on-prem nodes. |
| **Optimized Mid-Tier vs. Unoptimized SOTA** | *The Inference Engineering Pareto Atlas* (`arXiv:2609.17863`), Modal L40S Field Guide ([Koduru](https://medium.com/@samanthkoduru96/a-field-guide-to-llm-inference-optimization-e2a20fcfd42e)) | Across 54 measured `vLLM` configs on L4/A100/H100 (`Qwen2.5-7B`, GSM8K), **FP8 weights** preserve **99.4% quality** at `0.61–0.65×` latency; **A100 beats H100 on cost** (`$0.106/1M tokens`), while **H100 wins tight-latency SLOs**. On L40S, **93% prefix-cache hit rate cuts p50 TTFT 3.7×** (`281 ms → 76 ms`). |
| **Multi-Stage Heterogeneous & Storage Amdahl Ceilings** | MIST (`arXiv:2504.09775`), DualPath (`arXiv:2602.21548`) | Heterogeneous multi-vendor PD splits (e.g., AMD MI350X/MI355X prefill + NVIDIA decode) yield **22–49% higher tokens/$** than homogeneous clusters, while host/storage I/O during RAG and multi-turn KV loading caps end-to-end GPU speedup (Amdahl's Law). |

---

## 3. Five Realistic SME Reference Profiles (`examples/sme-profiles/`)

Each profile represents a real SME operating archetype with a validated YAML declaration that
`paretoplanner simulate`, `paretoplanner plan`, and `evaluate_pipeline()` execute directly:

| # | Profile YAML | SME Archetype & Business | Cloud & Edge Hardware | Optimization & KV / Data-Plane Strategy |
|---|---|---|---|---|
| 1 | `examples/sme-profiles/sme-01-sota-disaggregated-edge-cloud.yaml` | **Frontier AI-Native SME** (50-person B2B Legal & Financial Document Copilot) | **Cloud:** `nvidia/blackwell-b200` + `nvidia/hopper-h100-sxm` (RDMA-200G PD split)<br>**Edge:** 80× `qualcomm/snapdragon-8gen3-adreno-750` (`qai-hub`, `w8/int8`) | Latest-gen NVIDIA GPUs & Snapdragon 8 Gen 3 NPUs; `llm-d`/NIXL-style RDMA KV transfer, FP8 weights, `dlt` Parquet contextual-RAG ingestion; targets tight `< 250 ms` TTFT SLOs. |
| 2 | `examples/sme-profiles/sme-02-cost-optimized-midtier-fp8.yaml` | **Cost-Optimized Growth SaaS SME** (35-person Customer Support & Text-to-SQL Platform) | **Cloud:** `nvidia/ada-l4` (FP8) + `nvidia/ampere-a100-40gb` (FP16)<br>**Edge:** 120× `qualcomm/snapdragon-8gen2-adreno-740` (`qai-hub`, `w8/int8`) | Non-SOTA commodity GPUs + previous-gen Snapdragon handsets, aggressively tuned with FP8 quantization, 93% prefix caching, and `dlt` Parquet normalizer bypass — beats unoptimized SOTA hardware on USD/1M tokens. |
| 3 | `examples/sme-profiles/sme-03-sovereign-eu-regulated-hybrid.yaml` | **Sovereign Regulated EU SME** (120-person Clinical / FinTech Compliance Assistant) | **Cloud (On-Prem Rack):** `nvidia/hopper-h100-sxm` + `nvidia/ampere-a100-40gb` (sovereign CapEx)<br>**Edge:** 60× `qualcomm/snapdragon-8gen3-adreno-750` + 40× `qualcomm/snapdragon-8gen2-adreno-740` (`qai-hub`, `w8/int8`) | Air-gapped European sovereign CapEx rack (Mistral/Red Hat AI vLLM pattern); PII redaction and first-draft generation stay local on enterprise Snapdragon devices; `dlt` DuckDB local corpus with zero external API egress. |
| 4 | `examples/sme-profiles/sme-04-offline-edge-first-field-ops.yaml` | **Offline-First Field Operations SME** (25-person Industrial Inspection & Logistics) | **Edge Only:** 40× `qualcomm/snapdragon-8gen3-adreno-750` + 60× `qualcomm/snapdragon-8gen2-adreno-740` (`qai-hub`, `w8/int8`) | Zero cloud OpEx marginal cost; on-device QNN HTP (`w8/int8`) KV cache for field technicians working offline with intermittent sync. |
| 5 | `examples/sme-profiles/sme-05-agentic-multiturn-kv-tiered-rack.yaml` | **High-Throughput Agentic Coding SME** (80-person Automated PR & Codebase Agent) | **Heterogeneous NVIDIA Rack:** 8× `nvidia/blackwell-b200` (prefill) + 16× `nvidia/hopper-h100-sxm` (decode) + 16× `nvidia/ada-l4` (reranker/classifier), `rdma-200g` | Directly mirrors MIST (`arXiv:2504.09775`), DualPath (`arXiv:2602.21548`), and NVIDIA Dynamo NIXL: compute-dense B200 prefill for long-context whale prompts + H100 HBM decode + L4 reranking pool. |

---

## 4. `evaluate_pipeline()` Facade Contract (`src/paretoplanner/pipeline/facade.py`)

### 4.1 Typed Request & Response

```python
EvidenceLayer = Literal["L0", "L1", "L2", "L3", "L4", "X1"]

class FrontierPointSummary(BaseModel):
    record_id: str
    provenance: EvidenceStatus
    bound: str | None = None
    quality: float
    cost_usd_per_1m: float
    latency_p95_ms: float
    config: dict[str, Any] = Field(default_factory=dict)

class PipelineRequest(BaseModel):
    workload: str | Path | WorkloadSpec
    environment: str | Path | Environment | None = None
    evidence_store: str | Path | None = None
    layer: EvidenceLayer | None = None
    constraints: PlannerConstraints | None = None
    allow_modelled: bool = False
    plot_dir: str | Path | None = None
    render_targets: tuple[str, ...] = ()
    amdahl: dict[str, Any] | None = None
    data_source: Any | None = None
    data_context: DataPipelineContext | None = None
    pipeline_ir: tuple[PipelineStageIR, ...] | None = None
```

```python
class PipelineResult(BaseModel):
    workload: str
    environment: str | None = None
    records_considered: int
    provenance_counts: dict[str, int]
    records_excluded: dict[str, str]
    recommendation: FrontierPointSummary | None = None
    recommendation_reason: str | None = None
    measured_frontier: tuple[FrontierPointSummary, ...] = ()
    modelled_frontier: tuple[FrontierPointSummary, ...] = ()
    data_etl_amdahl: DataEtlAmdahlSummary | None = None
    pipeline_ir: PipelineIRDossier | None = None
    pipeline_latency_breakdown: HostVsAcceleratorBreakdown | None = None
    amdahl_ceiling: dict[str, Any] | None = None
    plot_paths: dict[str, str]                     # e.g. {"frontier_svg": ..., "memo_md": ...}
    rendered_targets: dict[str, dict[str, str]]    # {target_name: {filename: content}}
    dossier: dict[str, Any]                        # Exact cmd_plan.build_document() JSON projection
```

`evaluate_pipeline(...)` accepts either a `PipelineRequest` instance or the ergonomic keyword
arguments from `#9`:

```python
result = evaluate_pipeline(
    workload="examples/quickscale-rag.yaml",
    environment="examples/sme-profiles/sme-01-sota-disaggregated-edge-cloud.yaml",
    evidence_store="evidence.jsonl",
    allow_modelled=True,
    plot_dir="out/plots",
    render_targets=("k8s", "terraform"),
)
```

### 4.2 Dependency Injection & Purity Rules
- **Injected ports:** `execution_plane: ExecutionPlane | None = None` (defaults to
  `LocalExecutionPlane()`), `registry: AdapterRegistry | None = None` (defaults to
  `default_registry()`), `store: EvidenceStore | None = None`, and
  `data_adapter: DataPipelinePort | None = None`.
- **No vendor/ISA branches (`check_no_vendor_branches.py`):** `facade.py` lives under
  `src/paretoplanner/pipeline/` and contains zero vendor or ISA conditionals. All hardware and
  cluster details come from YAML inputs and injected adapters.
- **Provenance honesty (`G-honesty`):**
  - Stored `measured` records always beat `modelled` simulations on duplicate record IDs via
    `merge_records()`.
  - `scope="data_etl"` records are excluded from `measured_frontier` and `modelled_frontier` and
    aggregated into `data_etl_amdahl`.
  - When `allow_modelled=False` and no feasible `measured` rows exist, `result.recommendation` is
    `None` and `result.recommendation_reason` names the refusal and modelled count — never a guess.
- **CLI parity:** Every capability exposed by `evaluate_pipeline()` (including `--render-targets`
  for `k8s` / `terraform` via `ClusterPort` adapters in `default_registry()`) is reachable from
  `paretoplanner plan`.

---

## 5. Acceptance Gates

| Gate | Requirement | Test / Verification | Status |
|---|---|---|---|
| `G-facade-contract` | `PipelineRequest` / `PipelineResult` typed Pydantic models in and out; keyword + request invocation | `tests/pipeline/test_evaluate_pipeline.py` | ✅ |
| `G-facade-di` | `ExecutionPlane`, `AdapterRegistry`, `EvidenceStore`, and `DataPipelinePort` are all injectable and invoked | `tests/pipeline/test_evaluate_pipeline.py` | ✅ |
| `G-facade-provenance-gate` | `allow_modelled=False` with no measured rows returns `recommendation=None` with named reason; measured beats modelled on merge | `tests/pipeline/test_evaluate_pipeline.py` | ✅ |
| `G-facade-permutations` | All 3 ticket `#9` permutations (`dlt→RAG→90-GPU rack`, `S24 edge→L4 cloud`, `M4 Max MLX offline`) return both partitions and Amdahl table | `tests/pipeline/test_evaluate_pipeline.py` | ✅ |
| `G-facade-sme-profiles` | All 5 SME YAML profiles under `examples/sme-profiles/` validate cleanly and evaluate end-to-end through `evaluate_pipeline()` | `tests/pipeline/test_sme_profiles.py` | ✅ |
| `G-facade-cli-parity` | `paretoplanner plan --render-targets` reproduces `evaluate_pipeline(render_targets=...)` with zero hidden facade-only behaviour | `tests/pipeline/test_evaluate_pipeline.py` | ✅ |
| `G-facade-boundaries` | `check_no_vendor_branches.py`, `check_provenance_honesty.py`, `check_spec_index.py`, `ruff`, and `pytest -q` all green | CI static + pytest gates | ✅ |

---

## 6. Explicitly Out of Scope

- Async execution, distributed job queues, or a dynamic plugin marketplace (ticket `#9`: one
  synchronous call, injected ports).
- Live Kubernetes cluster mutation or `terraform apply` execution (`render_targets` emits
  deterministic manifests only; live cluster execution remains under Roadmap Spec 08).
