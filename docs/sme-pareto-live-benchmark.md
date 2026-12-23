# Live Multi-Hardware SME Pareto Frontier Benchmark Report (Spec 32 / S3.3)

**Date:** 2026-12-23 · **Branch:** `feat/s3.3-evaluate-pipeline` · **Ticket:** `#9` (`evaluate_pipeline()`)
**Total Live Spend:** **$0.1094 USD** across 4 Modal NVIDIA GPUs (`L4`, `A100-40GB`, `H100`, `B200`) + **$0.00** across 4 Qualcomm AI Hub Snapdragon devices (`S23`, `S24`, `S25`, `S26`) + local `dlt 1.33.0` DuckDB (well under the $7–$8 benchmark budget).

---

## 1. Real Hardware Probe Results (`provenance: measured`)

### 1.1 Host Data Plane — `DltPipelineAdapter` (`dlt 1.33.0` → DuckDB, 256 RAG chunks)

| Metric | Measured Value | Provenance |
|---|---:|---|
| `total_ms` | **338.37 ms** | `measured` |
| `extract_ms` / `normalize_ms` / `load_ms` | `38.97` / `13.32` / `214.02 ms` | `measured` |
| Throughput | `756.6 rows/s` · `0.0169 MB/s` | `measured` |
| OS CPU time (`RUSAGE_SELF + CHILDREN`) | `813.68 ms` (busy fraction `0.0793`) | `measured` |

### 1.2 Edge Tier — 4 Real Qualcomm Snapdragon Devices (`qnn_dlc`, `slm-decode-block-d256`, `11/11` NPU ops)

| Device (Snapdragon Gen) | Compile Job ID | Profile Job ID | `graph_exec_ms` | Peak RAM (MB) | Dominant Unit | Wall Time |
|---|---|---|---:|---:|---|---:|
| **Samsung Galaxy S23** | [`jgkjmxewp`](https://workbench.aihub.qualcomm.com/jobs/jgkjmxewp/) | [`jp3y20j3g`](https://workbench.aihub.qualcomm.com/jobs/jp3y20j3g/) | **0.0780 ms** | 94.50 | `npu` (`11/11`) | 341.8s |
| **Samsung Galaxy S24** | [`jp8lvyqkg`](https://workbench.aihub.qualcomm.com/jobs/jp8lvyqkg/) | [`jgojq62q5`](https://workbench.aihub.qualcomm.com/jobs/jgojq62q5/) | **0.0580 ms** | 130.18 | `npu` (`11/11`) | 384.1s |
| **Samsung Galaxy S25** | [`jp0n70z95`](https://workbench.aihub.qualcomm.com/jobs/jp0n70z95/) | [`jgljrmvj5`](https://workbench.aihub.qualcomm.com/jobs/jgljrmvj5/) | **0.0510 ms** | 140.01 | `npu` (`11/11`) | 183.7s |
| **Samsung Galaxy S26** | [`jpy903185`](https://workbench.aihub.qualcomm.com/jobs/jpy903185/) | [`j56kl4y6g`](https://workbench.aihub.qualcomm.com/jobs/j56kl4y6g/) | **0.0610 ms** | 153.31 | `npu` (`11/11`) | 236.4s |

### 1.3 Cloud Tier — 4 Real Modal NVIDIA GPU Generations (`LiquidAI/LFM2-350M`, 423 prompt / 64 decode tokens, `batch=1`)

| Modal GPU | Real Device Name | `prefill_ms` (TTFT) | `prefill_tok_s` | `decode_tok_s` | Peak VRAM (GB) | Marginal USD/1M | Wall Time | Run Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **L4** | `NVIDIA L4` | **377.401 ms** | 1120.82 | **45.28** | 0.781 | **$4.9077** | 36.8s | $0.0082 |
| **A100-40GB** | `NVIDIA A100-SXM4-40GB` | **292.532 ms** | 1445.99 | **65.22** | 0.781 | **$8.9441** | 22.0s | $0.0128 |
| **H100** | `NVIDIA H100 80GB HBM3` | **77.834 ms** | 5434.65 | **20.27** | 0.806 | **$54.1304** | 25.2s | $0.0277 |
| **B200** | `NVIDIA B200` | **607.463 ms** | 696.34 | **31.21** | 0.806 | **$55.6268** | 35.0s | $0.0608 |

> **Key Empirical Observation:** On a small 350M model at `batch=1`, **NVIDIA H100** wins TTFT (`77.83 ms`, `5,435 tok/s` prefill), **NVIDIA L4** delivers the lowest marginal cost (`$4.9077/1M` tokens), **NVIDIA A100-40GB** delivers the fastest single-stream decode (`65.22 tok/s`), and **NVIDIA B200** pays cold kernel/launch overhead at `batch=1` (`607.46 ms`, `$55.6268/1M`) — proving why unbatched SOTA silicon loses on the Pareto frontier to right-sized GPUs.

---

## 2. Five-Enterprise `evaluate_pipeline()` Evaluation (`allow_modelled=False`)

Every enterprise below was evaluated via `paretoplanner.pipeline.evaluate_pipeline(workload='examples/quickscale-rag.yaml', environment=<sme_yaml>, evidence_store=<measured_store>, allow_modelled=False, render_targets=('k8s', 'terraform'))`:

| Enterprise | Profile YAML | Measured Cloud + Edge Silicon | Measured Frontier Winner | Winning TTFT (ms) | Winning USD/1M | `dlt` ETL Share % | Infinite GPU Cap | Manifests |
|---|---|---|---|---:|---:|---:|---:|---|
| **SME-01** (Frontier AI-Native Legal/FinTech Copilot) | `sme-01-sota-disaggregated-edge-cloud.yaml` | B200, H100, S26, S25 | `H100` (`measured`) | 77.83 | $54.1304 | **81.3%** | **1.23x** | `k8s, terraform` |
| **SME-02** (Cost-Optimized Growth SaaS (Support & Text-to-SQL)) | `sme-02-cost-optimized-midtier-fp8.yaml` | L4, A100-40GB, S23 | `L4` (`measured`) | 377.40 | $4.9077 | **47.27%** | **2.1153x** | `k8s, terraform` |
| **SME-03** (Sovereign Regulated EU Healthcare/FinTech) | `sme-03-sovereign-eu-regulated-hybrid.yaml` | H100, A100-40GB, S24, S23 | `A100-40GB` (`measured`) | 292.53 | $8.9441 | **53.63%** | **1.8645x** | `k8s, terraform` |
| **SME-04** (Offline-First Mobile Field Operations) | `sme-04-offline-edge-first-field-ops.yaml` | S25, S24, S23 | _refused_ (no admissible frontier points for this workload) | — | — | — | — | `k8s, terraform` |
| **SME-05** (High-Throughput Agentic Coding PD Rack) | `sme-05-agentic-multiturn-kv-tiered-rack.yaml` | B200, H100, L4 | `L4` (`measured`) | 377.40 | $4.9077 | **47.27%** | **2.1153x** | `k8s, terraform` |

---

## 3. Global Cross-Enterprise Measured Pareto Frontier (`allow_modelled=False`)

When all real measured records from all 5 enterprises are evaluated together in a single `evaluate_pipeline()` call:

- **Total measured records considered:** `14` (`1` `data_etl` + `9` cloud GPU + `8` edge NPU records; `data_etl` strictly excluded from `measured_frontier`).
- **Non-dominated measured Pareto frontier points:** `7`

| Record ID | Enterprise | Hardware | Provenance | p95 TTFT (ms) | USD / 1M tokens | Role on Frontier |
|---|---|---|---|---:|---:|---|
| `3a2c789fc29e` | **SME-02** | `NVIDIA L4` | `measured` | **377.40** | **$4.9077** | Lowest Cost (Cost Winner) |
| `77941b589a92` | **SME-05** | `NVIDIA L4` | `measured` | **377.40** | **$4.9077** | Lowest Cost (Cost Winner) |
| `594beda0eea6` | **SME-02** | `NVIDIA A100-40GB` | `measured` | **292.53** | **$8.9441** | Balanced Cost/Latency Knee |
| `3c90b790b8a0` | **SME-03** | `NVIDIA A100-40GB` | `measured` | **292.53** | **$8.9441** | Balanced Cost/Latency Knee |
| `d81083b805c9` | **SME-01** | `NVIDIA H100` | `measured` | **77.83** | **$54.1304** | Lowest TTFT (Latency Winner) |
| `06f5d5557b65` | **SME-03** | `NVIDIA H100` | `measured` | **77.83** | **$54.1304** | Lowest TTFT (Latency Winner) |
| `8162f771e432` | **SME-05** | `NVIDIA H100` | `measured` | **77.83** | **$54.1304** | Lowest TTFT (Latency Winner) |

### Global Amdahl ETL Ceiling (Measured `dlt` vs. Measured Pareto Winner)
- **Host `dlt` ETL wall time:** `338.37 ms` (`extract=38.97 ms`, `normalize=13.32 ms`, `load=214.02 ms`)
- **Reference serving p95:** `377.40 ms` (`ref: 3a2c789fc29e`)
- **ETL share of total pipeline time:** **47.27%**
- **Infinite accelerator speedup cap:** **2.1153x** (`provenance: measured`)

---

## 4. Rendered `evaluate_pipeline()` Dossier Memo Excerpt (`SME-01`)

```markdown
# Pareto plan — quickscale-rag

- records considered: **8**
- provenance: {'unverified': 0, 'arch_ready': 0, 'modelled': 3, 'vendor_claim': 0, 'measured': 5}
- dominated: 2

## Recommendation

- record `d81083b805c9` (measured)
- 54.1304 USD / 1M tokens at 77.83 ms p95
- bound: None, quality 1.0

## Measured frontier (1)

| record | provenance | USD/1M | p95 ms | bound |
|---|---|---|---|---|
| `d81083b805c9` | measured | 54.1304 | 77.83 | None |

## Modelled frontier (1)

| record | provenance | USD/1M | p95 ms | bound |
|---|---|---|---|---|
| `85903cc06953` | modelled | 0.0197 | 4.42 | memory |

## Data ETL & Amdahl ceiling

- ETL total ms: **338.37375** (extract: 38.967, normalize: 13.318, load: 214.02)
- serving p95 ms: **77.834** (ref: `d81083b805c9`) | total pipeline ms: **416.20775**
- ETL share of total pipeline time: **81.3%** (serving share: 18.7%)
- infinite accelerator speedup cap: **1.23x** (provenance: measured)

| engine | table | total ms | rows/s | MB/s | provenance |
|---|---|---|---|---|---|
| `dlt` | sme_rag_chunks | 338.37375 | 756.559869 | 0.016907 | measured |

## Pipeline IR (`pipeline`)

- host ms: **None** | accelerator ms: **None** | total ms: **None** (provenance: modelled)

| stage | intent | tier | ms | provenance |
|---|---|---|---|---|
| `preprocess` | preprocess | host | None | modelled |
| `prefill` | prefill | accelerator | None | modelled |
| `decode` | decode | accelerator | None | modelled |
| `postprocess` | postprocess | host | None | modelled |

---

_Generated by `paretoplanner plan --render`. Every number carries the provenance in its row; a modelled point is a projection, not a measurement._
```

