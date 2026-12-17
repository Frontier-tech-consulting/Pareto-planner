# ParetoPlanner

<p align="center">
  <strong>Measured Quality × Cost × Latency co-design for AI inference — from edge NPUs and Apple Silicon to heterogeneous multi-GPU racks.</strong>
</p>

<p align="center">
  <a href="https://github.com/Frontier-tech-consulting/Pareto-planner/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Frontier-tech-consulting/Pareto-planner/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/Frontier-tech-consulting/Pareto-planner/releases"><img alt="Latest release" src="https://img.shields.io/github/v/release/Frontier-tech-consulting/Pareto-planner?sort=semver"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue">
  <img alt="Status" src="https://img.shields.io/badge/v0.1.0-in%20progress-orange">
</p>

ParetoPlanner models, simulates, verifies, and optimizes end-to-end inference pipelines across
heterogeneous silicon (`CUDA`, `ROCm`, `Metal`, `OneAPI`, `NPU`, `AVX`/`NEON`). It turns workload
specs and real hardware measurements into **3D non-dominated Pareto frontiers**, **Amdahl bottleneck
ceilings**, and **deployable configuration diffs**.

> **Design Rule 1 — Measured or labelled.**
> Every number in a ParetoPlanner dossier is either `measured` by a real hardware probe, cited as a
> `vendor_claim`, or explicitly tagged `modelled` / `arch_ready`. Nothing unmeasured enters a
> measured frontier. `tools/check_provenance_honesty.py` enforces this in CI.

---

## Provenance tags

Every `EvidenceRecord` carries exactly one of these, and the tag survives every transformation:

| Tag | Meaning | May enter the measured frontier? |
|---|---|---|
| `measured` | Produced by a harness in a real run on the named silicon | ✅ yes |
| `vendor_claim` | Vendor datasheet / published table, with a cited source | ❌ no (modelled frontier only) |
| `modelled` | Projected by the roofline simulator from datasheet physics | ❌ no (separate partition) |
| `arch_ready` | Announced architecture, no silicon touched | ❌ no |
| `unverified` | Legacy row with unknown origin (fail-closed migration default) | ❌ no |

Trust composes as a lattice: a record's `effective_input_trust` is the **weakest** of
`(record provenance, device status)`. A measured kernel run on an A100 still reports the A100
datasheet fields as `vendor_claim` — both statements are true and neither is inflated into the other.

---

## Verified silicon benchmarks

These are real runs, reproducible from the tools in this repository. They are the evidence base the
README quotes; nothing here is estimated.

| Layer | Hardware / runtime | Result | Probe |
|---|---|---|---|
| **L0 · kernel** | NVIDIA A100-40GB · Triton Mamba-3 scan | `2.92×` isolated scan speedup, `~1.28×` whole-model, `1.06×` Amdahl ceiling | `examples/ohlala-kernel-example/` |
| **L2 · serving** | NVIDIA L4 `sm_89` · Modal · `torch.compile(reduce-overhead)` | `1.803 ms` → `0.289 ms` (**`6.23×`**), `max_abs_err = 0.0039` | `tools/probe_l4_fused_modal.py` |
| **L4 · edge NPU** | Samsung Galaxy S24 · Snapdragon 8 Gen 3 · QNN DLC | `0.211 ms`/step, **75/75 ops on NPU (0 % CPU fallback)**, `200.7 MB` peak RAM | `tools/` QAI Hub runner (job `jgdyw1dkg`) |
| **Edge → cloud** | 70 % S24 NPU + 30 % fused L4 @ 35 ms WAN | `10.73 ms` blended, **70 % cloud cost reduction** | `paretoplanner.edge.edge_to_cloud_strategy` |
| **Cloud API** | Fireworks serverless · `nemotron-lightning-3p5-30b-a3b` | `373.9 ms` TTFT @ `$0.05` in / `$0.20` out per 1M tokens | `tools/probe_fireworks.py` |

The L4 hardware claim is additionally verified against the real card: a live Modal probe confirms
`compute_capability = (8, 9)` and native FP8 execution, which is what `resolve()` predicted.

---

## Install

The core package needs only `pydantic` and `pyyaml`. Every hardware SDK is an optional extra, and a
bare install degrades explicitly (`QAI_HUB_AVAILABLE = False`, empty `QNN_COMPUTE_UNITS`) instead of
failing at import time — enforced by the `wheel` CI job.

```bash
# core only
pip install paretoplanner

# with the edge SDKs (LiteRT-LM + Qualcomm AI Hub Workbench)
pip install "paretoplanner[edge]"

# local development
uv sync --extra dev --extra edge
```

| Extra | Adds | Use when |
|---|---|---|
| `dev` | `pytest`, `pytest-cov`, `ruff` | local development, CI |
| `edge` | `litert-lm-api`, `qai-hub` | LiteRT-LM sessions and Qualcomm Workbench profiling |
| `plot` | `matplotlib` | SVG/PNG Pareto charts |
| `modal` | `modal` | serverless GPU benchmarks |
| `probe-cloud` | `requests` | the Fireworks serverless cloud-API probe |
| `probe-nvidia` / `probe-amd` / `probe-intel` / `probe-apple` / `probe-vulkan` | the matching device SDK | live ISA probes on that platform |
| `cpu-torch` | `torch` (CPU) | running the reference kernels in tests |
| `mlir` | `xdsl` | real MLIR dialect (`xdsl.ir.Dialect`, `IRDLOperation`, `TypeAttribute`), verification, and MLIR textual printing |

---

## Quickstart

```bash
git clone https://github.com/Frontier-tech-consulting/Pareto-planner.git
cd Pareto-planner
uv sync --extra dev
uv run pytest -q                 # offline suite, no GPU, no network
uv run ruff check src tests tools
```

Project a workload onto a heterogeneous rack and get a labelled frontier:

```bash
uv run paretoplanner plan \
  --workload examples/quickscale-rag.yaml \
  --evidence evidence.jsonl \
  --out dossiers/quickscale-rag.json
```

Import real kernel measurements as L0 evidence first when you have them:

```bash
uv run paretoplanner import-ohlala \
  --source examples/ohlala-kernel-example/results \
  --out evidence.jsonl
```

### Library use

```python
from paretoplanner.environments import load_environment
from paretoplanner.simulate import simulate
from paretoplanner.workload import WorkloadSpec

workload = WorkloadSpec.from_yaml("examples/quickscale-rag.yaml")
rack = load_environment("examples/rack-quickscale-90gpu.yaml")

records = simulate(workload, rack)          # every record is provenance="modelled"
for r in records:
    print(r.device.name, r.metrics.ttft_p95_ms, r.config["bound"], r.config["uncertainty_pct"])
```

Reruns are byte-identical (`deterministic_id` + `created_at = 0.0`), so a dossier can be diffed in
review like any other artifact.

---

## Architecture

```
WorkloadSpec (YAML / DAG) + Environment (Edge | Rack | Hybrid)
        │
        ├──▶ simulate/    batch-correct roofline, quant physics, calibration, P/D partition
        ├──▶ targets/     15 ISA presets, 13 backends, 7-tier GPU programming adapters
        ├──▶ edge/        LiteRT-LM session runner + Qualcomm AI Hub Workbench runner
        ├──▶ gates/       parity, argmax, grammar, quality fail-fast chains
        └──▶ evidence/    schema 0.2/0.3, trust lattice, RuntimeStack, L0 importer
                 │
                 ▼
          planner/core  ──▶  3D Pareto frontier (Quality × Cost × Latency) + Amdahl ceiling
```

| Package | Contract |
|---|---|
| `workload` | `WorkloadSpec`, DAG stages, `ModelArchSpec` (params, layers, heads, kv_bits) |
| `pipeline` | Typed end-to-end inference DAG IR (`PipelineStageIR`, `PortKind`, `FederationSpec`), MLIR `pipeline` dialect (`xdsl`), `torch.export` alignment — see [Developer Guide](docs/pipeline-ir-dialect.md) and [Spec 16](specs/16-pipeline-ir/SPEC.md) |
| `targets` | `ISATarget` presets, `RuntimeBackend` matrix, `QuantId`, 7-tier `GpuAdapterSpec` taxonomy |
| `environments` | `EdgeEnvironment`, `RackEnvironment`, derived IT power, >25 % power-drift guard |
| `evidence` | `EvidenceRecord`, trust lattice, `RuntimeStack`, L0 importer, append-only JSONL store |
| `gates` | parity / argmax / grammar / quality gates with a fail-fast chain |
| `ports` | `ServingPort`, `RuntimePort`, `KernelPort`, `ClusterPort`, `EdgePort`, `ExecutionPlane` |
| `simulate` | batch-correct roofline, quant physics, efficiency calibration, greedy P/D partition |
| `serving` | vLLM adapter with a strict flag map; SGLang/ZML/TRT-LLM on the roadmap |
| `edge` | capability probing, session runner, Qualcomm Workbench runner, edge→cloud strategy |
| `infra` | `LocalExecutionPlane`, `ModalExecutionPlane` |
| `planner` | 3D dominance, Amdahl ceiling, `recommend()`, config diff, CLI |

The physics the simulator enforces, each with a test:

- **Batch enters both** decode bytes and decode FLOPs, so throughput flips from memory-bound to
  compute-bound at the ridge point instead of growing without bound.
- **Prefill** includes `O(S²)` attention FLOPs and a weights-read floor, not just GEMMs.
- **VRAM feasibility**: `weights + batch · ctx · kv ≤ 0.9 · capacity`, or the point is `vram_oom`.
- **Queueing** is an explicit M/D/1 term that returns infeasible at `ρ ≥ 1`.
- **NVFP4 is 4.5 bits/weight** (group 16 microscaling), which caps its weight-read advantage over FP8
  at `1.78×` rather than the "~2×" a naive 4-bit reading implies.
- **Calibration** fits prefill and decode efficiencies separately, from measured `serving_e2e` rows
  only, and refuses with fewer than three points.

---

## Repository status — v0.1.0

| Slice | Scope | State |
|---|---|---|
| **S1** | Standalone repo staging, optional-SDK decoupling, self-contained fixtures, kernel example | 🟢 done |
| **S2** | ZML-style middle-layer IR, `runtime/` KV tiering math, hybrid edge→cloud→data environments | ⬜ planned |
| **S3** | Drop-in `pipeline/` facade, `dlt` data-pipeline adapter, `SglangServingAdapter` | ⬜ planned |
| **S4** | Provenance-partitioned dossier, SVG/PNG plots, K8s/KEDA + Terraform renderers | ⬜ planned |
| **S5** | IC7 guardrail skills, L0/ISA design review, full spec index | ⬜ planned |
| **S6** | GitHub Pages benchmark showcase, `v0.1.0` tag | ⬜ planned |

`specs/` holds the spec ladder; [`specs/README.md`](specs/README.md) is the index. Contribution rules,
including what it means for a spec to be done, live in [`CONTRIBUTING.md`](CONTRIBUTING.md).

### CI gates

| Job | What it proves |
|---|---|
| `static` | `ruff` clean; the ladder index matches the specs; every number is labelled, sourced, rerun-stable |
| `test` | Offline suite on Python 3.12 / 3.13 with `edge`, and 3.11 bare (graceful degradation) |
| `wheel` | The wheel installs with **no** extras and all optional integrations degrade cleanly |
| `compile` (opt-in) | Compile smoke across CUDA / ROCm / Qualcomm AI Hub; a skip is reported, never a pass |
| `release` (on tag) | Tag equals package version, gates pass, artifacts published |

See [`docs/ci.md`](docs/ci.md) for the spec-feature → check map and the merge-evidence format.

---

## Design rules

1. **Measured or labelled.** No fabricated benchmarks, no claimed silicon without a record.
2. **Gate before timing.** Parity and a quality signal precede any latency number.
3. **One pinned card per timing.** Correctness may float across hardware; timings never do.
4. **Weights never land in the workspace.** Hugging Face → remote volumes directly.
5. **Ports, not platforms.** One adapter per backend until a second forces the split.
6. **Skeletons with a working runtime** beat finished everything.

---

## Contributing

Read `specs/README.md` for the spec ladder and open
an issue before a large change so the design lands before the diff does. Conventional Commits
(`feat(scope):`, `fix(scope):`, `chore(scope):`) are required — the release workflow parses them.

## License

Apache-2.0 © Frontier-tech-consulting (Dhruv Malik)
