# Spec 02 — Building the Pareto-planner infrastructure agnostic to the end metal infrastructure based on the nature / infra setup.

**Layer:** L0–L3 (compile → runtime → serving → allocation) ·
**Wave:** W1
**Status:** IN PROGRESS (SPEC — no code written against this spec yet)

**References:**
1. `github.com/zml/zml` (Apache-2.0) · 
2. `zml.ai/posts/llmd/` · `zml.ai/llmd/` ·
`docs/learn/concepts.md` · `docs/tutorials/getting_started.md` · `docs/howtos/deploy_on_server.md` ·
`examples/llm/README.md` · `github.com/llm-d/llm-d` · `slurm.schedmd.com/heterogeneous_jobs.html` · `slurm.schedmd.com/gres.html`

**Architecture overview of the solution:** 
## 0. Disambiguation — resolved with evidence

Two projects are routinely abbreviated "llmd". Both READMEs were read; they are
different systems at different layers and must never share a label:

| | **`zml/zml` + `zmlai/llmd`** | **`llm-d/llm-d`** |
|---|---|---|
| Self-description | "Production inference stack… compiled directly to NVIDIA, AMD, INTEL, TPU, Trainium" | "High-performance **distributed** inference serving stack optimized for production deployments on **Kubernetes**" |
| Stack | Zig + MLIR + OpenXLA/PJRT + Bazel; AOT-compiles to one hermetic artifact | Go/K8s control plane **above** vLLM and SGLang |
| Layer | **L0–L2** (compiler → runtime → single-node server) | **L3** (router, global KV index, P/D disaggregation across pods) |
| Governance | zml.ai, ~4.4k★ | CNCF Sandbox; Red Hat, Google Cloud, IBM Research, CoreWeave, NVIDIA |
| Replaces | the *engine* | the *orchestration around* an engine |
| Here | ✅ backend under test | ❌ out of scope; candidate for Spec 08 |

**Hard rule:** every record with `backend.key="llmd"` carries `vendor="zml"`. No
record may be attributed to `llm-d/llm-d`. Enforced by `G-disambiguation` as a
recursive JSON-AST assertion (per Gemini review #20 — not `grep`).

---

## 1. How the Pareto-planner can implement its workflow ofllowing Zml architecture

### 1.0 Cross-ISA contract and profiler hooks

The ISA/backend vocabulary this section assumes is **Spec 15's** (`ISA`, `RuntimeBackend`, `QuantId`, kernel
identity by distribution in `targets/backends.py` and `standards/kernel_backends.py`); kernel authoring and the
per-kernel parity/IR gates are **Spec 01's**. This spec owns neither — it owns the *benchmark matrix* built on
top, which is why there is no base class here to define.

What is genuinely missing is profiling capture: no Nsight Compute or `rocprof` integration exists in this
repository. That is a task, not prose.

- [ ] Add Nsight Compute and `rocprof` capture hooks to the kernel profiler — gate: the profiler emits
  schema-valid JSON from mocked tool output, so CI runs without a GPU.

registers `RuntimeBackend{zml-native, llmd}`, one `ServingPort` adapter, a `SlurmExecutionPlane` (L3), and supplies the measured cross-ISA calibration set for `simulate/calibrate.py`.
---


### 1.1 Model lifecycle (`docs/learn/concepts.md`)

Eight phases, distinct types:

```
Model files / description huggingface/Pytorch etc. → Model struct (Tensor) → Executable (compiled) → Bufferized(Model) (Buffer) → call() → Slice (host).
```

Two upstream-stated consequences:

1. **Compilation and weight loading are both startup bottlenecks**, parallelised
   via Zig's `std.Io`.
2. **`Tensor` is compile-time; `Buffer` is runtime.** No JIT in the hot path —
   "latencies are flat and predictable."

⇒ `compile_ms`, `cold_start_ms`, `artifact_mb` are **first-class measured costs**.
`Metrics` has no field for them today; §5.1 closes that.

### 1.2 Two serving paths, different model support

Verified they differ; a single global matrix would produce false infeasibilities:

| Path | Supported (verified) | Notes |
|---|---|---|
| `//examples/llm` (`zml-native`) | **Llama 3.1, Qwen 3.5, LFM 2.5** (auto-detected from `model_type`) | `--seqlen` defaults to **2048** |
| `zmlai/llmd` | **Qwen 2/3/3.5/3.6** (dense+MoE), **Gemma 3/4** (dense+MoE), **LFM2.5**, **Mistral 3/Ministral**, **Llama 2/3** | **not** DeepSeek, Kimi, GLM, MiniMax, StepFun |

### 1.3 Attention backend is a first-class axis
### 1.3a ROCm portability — deliberately no HIP shim

Do **not** build a hand-written HIP capability layer. Two reasons, both checkable in this repository: ZML lowers
`stablehlo` to ROCm directly, and Spec 01's Triton kernels already cover CUDA and ROCm from one source. A second
portability layer would be a second place for the two to disagree.

ROCm appears here only as targets — `amd/cdna3-mi300x` and `amd/cdna4-mi355x`, both `vendor_claim` in
`targets/presets.py` and probed through `targets/probes.py` — resolved by Spec 15's `(isa, engine, attn, quant)`
matrix, where `attn=cute` is infeasible on ROCm.

Gate: the feasibility matrix must reject `(isa=rocm, attn=cute)` with a named reason rather than silently
downgrading, and accept `(isa=rocm, attn=stablehlo)`.

```
--backend=<stablehlo|cute|nki|metal>   # auto-selected if omitted
```

`cute` = CuTe flash attention on CUDA **compute capability ≥ 8.0**; `nki` = AWS
Neuron Kernel Interface; `metal` = Apple. No other engine in our matrix exposes
the attention kernel as a swept dimension.

⇒ Sweep axis **and** feasibility dimension: `(isa, engine, attn, quant)`.
Requesting `cute` on sm < 8.0 is **infeasible**, never a silent downgrade.

### 1.4 Platform matrix

| Target | `zml-native` flag | LLMD | Image |
|---|---|---|---|
| NVIDIA | `--@zml//platforms:cuda=true` | `zmlai/llmd:cuda` | 1.7 GB |
| AMD | `--@zml//platforms:rocm=true` | `zmlai/llmd:rocm` | 3.9 GB |
| Intel | `--@zml//platforms:oneapi=true` | `zmlai/llmd:oneapi` | 350 MB |
| Google TPU | `--@zml//platforms:tpu=true` | `zmlai/llmd:tpu` (`--privileged --net=host`) | 280 MB |
| AWS Trainium | `--@zml//platforms:neuron=true` | — no image | — |
| Apple Metal | ❌ none | `brew install zml/zml/llmd` | 140 MB |
| CPU | default; `:cpu=false` skips | — | — |

### 1.4a Edge targets are evaluated under Spec 14, not here

Cross-compiled edge artefacts (`@zml//platforms:linux_arm64`, `:macos_arm64`) and the edge backends already
registered in `targets/backends.py` (`litert-lm`, `llamacpp-*`, `mlx`, `onnxruntime`, `qai-hub`) do not go through
the Slurm L3 path at all — they are single-device or SSH-local runs, and their scenarios (S5/S6) and engagement
proofs live in **Spec 14**.

The boundary: this spec allocates a *cluster*; Spec 14 measures a *device*. A record from one must not be
compared against the other, which is why the `scope` field distinguishes them.

Cross-compile: `@zml//platforms:linux_amd64`, `:linux_arm64`, `:macos_arm64`.
Deploy = zstd TAR (`mtree_spec` + `tar`) → `scp` → unpack.


**Asymmetry:** `zml-native` reaches Trainium but not Metal; LLMD reaches Metal but
not Trainium. Complementary, not redundant — the justification for two backends.

---

### 1.5 Interoperable IR: torch.export IR and MLIR

This spec owns the **benchmark matrix**: which runtimes, serving paths, attention backends, allocation planes, and profiling hooks are measured.
Spec 16 owns the **interoperable pipeline IR**: the MLIR `pipeline` dialect, its operations, types, attributes, guaranteed Node-like metadata, and progressive lowering contract.
The dependency rows above name libraries the harness may launch; they do not define the dialect.

- PyTorch `torch.export` / `torch.compiler` is the reference graph IR peer for model-stage graphs: `ExportedProgram`, `Node`, `FakeTensor`, `SymInt`, `range_constraints`, and Pytree-able types.
- MLIR is the meta-IR standard: dialects namespace operations, attributes, and types; conversion targets and legalization define progressive lowering.
- Spec 16 borrows `StageIntent`, `StageBound`, and `Provenance`; this spec does not re-declare them.
- Spec 02 does not define `PortKind`, `Arbitration`, pipeline operation names, or federation semantics.
- Spec 16 does not define benchmark support matrices, serving-path model support, attention-backend axes, or profiler capture hooks.
- A benchmark row may reference a pipeline IR artifact; the artifact’s dialect contract remains Spec 16’s.
- A pipeline lowering may target a runtime in this matrix; target semantics stay at adapter boundaries, not in `simulate/` or `planner/`.
- Neither spec invents latency: declared numbers carry `Provenance`; `expected_ms is None` means “not recorded”.
- Neither spec re-declares the other’s vocabulary: benchmark rows stay here; dialect ops/types/attrs stay in Spec 16.

---

## 2. Core design decision: two backends, two measurement boundaries

| Backend key | Entry | Clock covers | Comparable to |
|---|---|---|---|
| `zml-native` | `bazel run //examples/llm --@zml//platforms:<x>=true -- …` | in-process `Executable.call` + weight load; **no HTTP, no batching** | ohlala kernel benches, raw runtime |
| `llmd` | `docker run … zmlai/llmd:<x>` → OpenAI HTTP stream | **request→first token**, **token→token**; HTTP, tokenisation, batch queue, prefix cache | vLLM / SGLang `serve` |

Never plotted on one axis without both boundaries stated. Conflating them
manufactures a "ZML is 2× faster" headline that is an artefact of skipping HTTP.

---

## 3. Vertical coverage: ISA × node × rack

```
for environment in {edge, single-node, rack}:
  for (target, engine, attn, quant) in feasible(env):
    for workload in {rag, ocr, voice, code}:
```

### 3.1 Tier 1 — Edge / single device (L4)

| Target | Engine | Today? |
|---|---|---|
| `apple/m3-max`, `m4-pro` | `llmd` (brew, Metal) | ✅ measurable locally |
| `apple/*` | `mlx`, `zml-native --backend=metal` | ✅ |
| `cpu/x86-avx512`, `cpu/arm-neon` | `zml-native` (CPU), `llamacpp-cpu` | ✅ |
| `qualcomm/hexagon-npu` | none | `arch_ready`, reason recorded |

### 3.2 Tier 2 — Single node, multi-GPU (L2)

| Target | Engine | Attn | Note |
|---|---|---|---|
| `nvidia/hopper-h100` ×2 | `llmd` cuda | — | check vs published 1317 tok/s |
| `nvidia/ada-l4`/`l40s` | `llmd`, `zml-native`, `vllm` | `stablehlo`/`cute` (sm 8.9 ✅) | decode-pool story |
| `nvidia/ampere-a100` | `llmd`, `zml-native`, `vllm` | `cute` (8.0 ✅) | ohlala L0 evidence lives here |
| `amd/cdna3-mi300x` | `llmd` rocm, `vllm` | `stablehlo` | published 858 tok/s; independent check |
| `intel/*` (B70) | `llmd` oneapi only | `stablehlo` | **the differentiator** |

### 3.3 Tier 3 — Rack / multi-node (L3)
### 3.4 Metrics boundary — prefill, decode, agentic; not training

Prefill is measured as TTFT, decode as TPOT and tok/s, and agentic workflows by completed trajectory — all three
are **Spec 14's** definitions, adopted here by reference. There is no InferenceX harness in this repository, so
"take the motivation from InferenceX" cannot mean "reuse its numbers".

Training is explicitly **out of scope**: `llmd` and `zml-native` are inference-only adapters, and mixing a
training throughput into a serving frontier would compare two different machines.

Gate: a benchmark record must carry `ttft_ms`, `tpot_ms`/`tok_per_s` and a `provenance`, and must not carry a
dollar-cost field — this spec measures the node, it does not price it.


| We measure | We must not claim |
|---|---|
| per-node tok/s, TTFT, TPOT, agentic workflow tasks and throughout |  a $ cost figure on the benchmark |

LLMD does **tensor/expert** parallelism only — no pipeline parallelism (upstream:
"more control… in the near future"), no cross-node router. So Tier 3 is
**per-node measured × count × a stated efficiency factor**, labelled `modelled`.

---

## 4. Heterogeneous cluster allocation — Slurm and alternatives
### 4.0 Is Slurm required? Yes for L3, no for single-node

**Decision.** Slurm is required for the L3 multi-node heterogeneous case and **not** required for single-node or
single-device runs:

- *required* — the target clusters are sovereign on-prem installs where Slurm is the scheduler and `hetjob` is
  the primitive that matches "prefill pool + decode pool". Kubernetes is deferred to Spec 08.
- *not required* — a single node runs containers directly (`infra/` will grow a local plane; today only the
  `LocalExecutionPlane` concept exists).

**What exists today: nothing.** `src/paretoplanner/infra/` contains only `__init__.py` — there is no
`SlurmExecutionPlane`. The minimal viable setup is one file and one gate:

- [ ] Implement a minimal `SlurmExecutionPlane` in `src/paretoplanner/infra/slurm.py`: render `sbatch` with
  `--gres=gpu:<type>:<n>` and a `hetjob` split for a prefill/decode pair — gate: unit test renders a deterministic
  script from a target preset, with no cluster access.
This section is the "how do we actually get these GPUs" layer. It is where the
vertical becomes executable, and it is where most benchmark plans quietly lie
about what hardware they had.

### 4.1 Why Slurm is the right first L3 target

The QuickScale-shaped client runs a **90-GPU sovereign cluster**, frequently
on-prem and frequently *mixed*. Slurm is the dominant scheduler in that world,
and — critically for us — it natively supports **heterogeneous jobs**, which is
exactly the ParetoPlanner thesis expressed in a scheduler.

### 4.2 Slurm heterogeneous jobs: the primitive that matches our problem

From `slurm.schedmd.com/heterogeneous_jobs.html` (Slurm ≥ 17.11):

Resource specs for each component are separated by `:`.

```bash
# prefill pool : decode pool — two physics, two node classes
sbatch --nodes=24 --gpus-per-node=1 --constraint=h100 --ntasks=24 : \
       --nodes=48 --gpus-per-node=1 --constraint=l4  --ntasks=48 : \
       --nodes=18 --gpus-per-node=1 --constraint=mi355x --ntasks=18 \
       prefill_decode_job.sh
```

Or in-script with `#SBATCH hetjob` separators:

```bash
#!/bin/bash
#SBATCH --nodes=24 --gres=gpu:h100:1 --constraint=h100
#SBATCH hetjob
#SBATCH --nodes=48 --gres=gpu:l4:1 --constraint=l4
#SBATCH hetjob
#SBATCH --nodes=18 --gres=gpu:mi355x:1 --constraint=amd
srun run.app
```

**Key facts we depend on:**

| Fact | Consequence for us |
|---|---|
| Every component gets its own `job_id`; a shared `het_job_id` (= first component's id) and `het_job_offset` (0,1,2…) | One benchmark record's `config["job_ref"]` = `"<het_job_id>+<offset>"`, so the three pools are provably one allocation |
| `squeue`/`sacct` render `123+0`, `123+1`… | Per-pool timing attribution without guesswork |
| `srun --het-group=0,1,2` launches steps per component | Prefill runs on component 0, decode on 1, AMD on 2 — one step ID |
| `SLURM_HET_SIZE`, `SLURM_JOB_ID_HET_GROUP_<n>`, `SLURM_JOB_NODELIST_HET_GROUP_<n>` | The harness reads these to know which pool it is in — no hardcoded node lists |
| Components are propagated options (`--job-name`, `--account`, `--qos`, `--export`, `--time`…) but `--ntasks`/`--mem` reset per component | The renderer must emit per-component resource options explicitly |
| **Each component counts as a job against resource limits** | A 3-component hetjob consumes 3 concurrent-job slots — a real account-planning constraint |
| **Only the backfill scheduler schedules hetjobs**; all components start together or defer | The `G-allocation` gate must measure *queue wait*, not assume instant start |

**Documented limitations we must respect (and record):**

- **Job arrays of heterogeneous jobs are not supported.**
- **Heterogeneous jobs cannot span clusters in a federation** — the whole job
  executes on the cluster from which it was submitted.
- Requesting multiple overlapping partitions can **starve your own job** (the
  first component may consume nodes the later components need).
- `srun --multi-prog` cannot span more than one component.
- `mpirun` does **not** support heterogeneous applications; only `srun` does.
  ⇒ Our harness uses `srun`, never `mpirun`, and says so.
- Sensitive to `SchedulerParameters=whole_hetjob` semantics for cancel/hold.

### 4.3 GRES: how "which GPU is it" becomes non-negotiable
### 4.3a Kubernetes vGPU schedulers are out of scope for this section

HAMi (`hami.dev`) is a Kubernetes vGPU **device plugin**, not a Slurm GRES/MPS mechanism, and no HAMi code exists
in this repository. Mentioning it here would imply a scheduling path this spec does not have.

Any K8s vGPU or `llm-d` routing evaluation belongs to **Spec 08**. Boundary check: no `hami` dependency or hook
may appear under `src/paretoplanner/infra/`.


From `slurm.schedmd.com/gres.html`:

```bash
GresTypes=gpu,mps,bandwidth
NodeName=tux[0-7] Gres=gpu:tesla:2,gpu:kepler:2,mps:400,bandwidth:lustre:no_consume:4G
```

`gres.conf` per node, with `AutoDetect`:

| `AutoDetect=` | Detects | Requires |
|---|---|---|
| `nvml` | NVIDIA (also MIG, NVLinks) | NVML installed |
| `nvidia` (24.11+) | NVIDIA | no NVML; **no MIG, no NVLink** |
| `rsmi` | AMD | ROCm SMI installed |
| `amd` (26.11+) | AMD via amdgpu sysfs | no ROCm SMI |
| `nrt` | AWS Neuron | — |
| `oneapi` | Intel | oneAPI libs |

**This table is the L0↔L3 contract.** `targets/isa.py`'s ISA enum must agree with
what the scheduler can advertise, or the planner models hardware the cluster
cannot select by. Mapping:

| Our `ISA` | Slurm `AutoDetect` | GPU type string (from `slurmd -G`) |
|---|---|---|
| `CUDA` | `nvml` / `nvidia` | `nvidia_a100-pcie-40gb`, `nvidia_h100-pcie-80gb`… |
| `ROCM` | `rsmi` / `amd` | `amd_instinct_mi355_oam`, or PCI id `0x744c` |
| `ONEAPI` | `oneapi` | Intel device name |
| `METAL` | **n/a** | Slurm does not manage Apple silicon — Edge tier is standalone |
| `CPU_X86`/`CPU_ARM` | n/a | plain `CPUs=` |

The AMD note is a real trap: with `AutoDetect=amd` the detected *type* is the
**board FRU product name**, which "can differ from the marketing name" — take it
from `slurmd -G`, never from a datasheet. Only SPX partitioning is supported.

Request forms (all `salloc`/`sbatch`/`srun`; **require `select/cons_tres`**):

```bash
--gres=gpu:type:count      # e.g. --gres=gpu:h100:2
--gpus-per-node=<type>:<n>
--gpus-per-task=<type>:<n>
--gres-flags=enforce-links|ignore-links|enforce-binding
```

### 4.4 Tensor-parallel placement must be NVLink-aware — `Links` and `ChunkSizes`

This is the detail that silently destroys TP benchmarks: a 2-way tensor-parallel
pair on **unlinked** GPUs produces a number that measures PCIe, not the kernel.

`Links` in `gres.conf` declares, per device, how many connections it has to every
other device of the same GRES name on the node; `AutoDetect` fills it in.

```bash
# two linked pairs: 0↔1 and 2↔3
NodeName=node0 Name=gpu File=/dev/nvidia0 Links=-1,1,0,0
NodeName=node0 Name=gpu File=/dev/nvidia1 Links=1,-1,0,0
NodeName=node0 Name=gpu File=/dev/nvidia2 Links=0,0,-1,1
NodeName=node0 Name=gpu File=/dev/nvidia3 Links=0,0,1,-1
```

Semantics that matter:

- By default `Links` is a **preference** — a job wants linked devices, uses a
  greedy approximation, and **still runs on whatever is available** when it can't
  get them. That default is fine for correctness runs and **wrong for timings**.
- `--gres-flags=enforce-links` makes it a **requirement**: every device the job
  gets on a node must be linked to every other. Nodes that can't supply a linked
  set are not used — the job waits rather than producing a bad number.
- `--gres-flags=ignore-links` is the explicit opposite; we use it only for a
  deliberately-labelled PCIe baseline.
- **A whole-node (`--exclusive`) allocation takes every device**, so
  `enforce-links` then demands *all* of them be linked — which can make a request
  unsatisfiable on a 4-GPU node with two linked pairs.

For fabric-topology-aware allocation, `ChunkSizes` hands out devices only in
aligned groups (each size a multiple of the previous):

```bash
NodeName=node1 Name=gpu File=/dev/nvidia[0-15] ChunkSizes=2,4,8,16
```

Rules that bite: a request must ask for **exactly** a configured chunk size or the
whole domain (3 is not rounded up from `1,2,4,8` — the node is simply not used);
a job that may span nodes must take the whole domain per node; `ChunkSizes` is
incompatible with `gres/shard` and `gres/mps` on the same node; and `Links` is
ignored on chunked devices (they are two descriptions of the same topology).

⇒ **Benchmark rule:** every TP>1 measurement declares
`config["link_policy"] ∈ {"enforce-links", "ignore-links", "unconstrained"}` and,
when `enforce-links` was used, `config["links_verified"]=true`. A TP number
without that field is not admissible evidence — it cannot be reproduced.

### 4.5 Node grouping — `topology/block`
### Detecting GPU sharing mode (whole / MPS / MIG)

Partitioning is the quiet way a benchmark compares two different machines: an MPS-partitioned run measured
against a whole-GPU run looks like a software win. Detection belongs in the probe layer, and the comparison must
fail closed.

- [ ] Extend `src/paretoplanner/targets/probes.py` to report the sharing mode (`whole` / `mps` / `mig`) and node
  topology metadata — gate: unit tests with a mocked MPS/MIG environment emit `sharing_mode`, and a comparison of
  two records with different modes fails rather than averages them.

`ChunkSizes` groups *devices within a node*. Grouping *nodes* is the
`topology/block` plugin's job (`BlockSizes` in `topology.conf`). For a rack
workload where a multi-node collective spans a leaf-spine, both are needed
together. Tier-3 records record `config["topology"]` naming the plugin config.

### 4.6 Sharing and partitioning — and why it changes the number

| Mechanism | What it gives | Benchmark consequence |
|---|---|---|
| `gres/mps` | CUDA MPS percentages; `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` set | Throughput is a *fraction*; never comparable to whole-GPU. Record the percentage. |
| `gres/shard` | Multiple jobs share one GPU; `SLURM_SHARDS_ON_NODE` | Default does **not** fence memory. `ConstrainDeviceMemory=yes` (kernel ≥6.14, cgroup v2, `task/cgroup` + `ConstrainDevices=yes`) adds a real per-shard dmem slice and sets `SLURM_SHARD_MEM_PER_GPU`. |
| MIG (`AutoDetect=nvml`) | Up to 7 isolated instances; type is a MIG-profile substring | **NVML reports no utilization for MIGs**, so Slurm provides no `gres/gpumem`/`gpuutil` for them. Our `util_pct` stays `None`. |
| Whole GPU | Exclusive | The only configuration whose `tok_s_per_gpu` we treat as comparable |

**Rule:** any record produced under MPS, shard, or MIG sets
`config["sharing"] = {"kind": "mps"|"shard"|"mig", "fraction": …}` and is
excluded from the comparable-TP set. Mixing them silently is how a cluster looks
"2× better" after a cache-config change.

### 4.7 Metrics that Slurm itself will give us

```bash
AccountingStorageTRES=gres/gpu
```

This automatically enables `gres/gpumem` and `gres/gpuutil`, available via
`sstat` (live) and `sacct` (after):

```bash
sacct -j 1277.0 --format=tresusageinave -p
# → gres/gpumem=36266M,gres/gpuutil=100
```

Caveats we must encode:

- Available for **NVIDIA via `nvml`** and **AMD via `rsmi`** only; **never for
  MIG** (NVML limitation).
- With `AutoDetect=rsmi`, `gres/gpuutil` is the **percentage of compute units
  occupied**, not a vendor "utilization"; with the default `ConstrainDevices=no`
  it reads *every* AMD GPU on the node, so one fully-busy GPU reports ≤ 25 % on a
  4-GPU node. That is not a bug, it is the definition — and it means AMD
  `util_pct` is only comparable under `ConstrainDevices=yes` + cgroup v2.
- Counter availability varies by ROCm release (missing before 6.1.1; wrong values
  possible from 6.1.1 before 6.3.0).

⇒ Slurm-derived `util_pct` is recorded with `config["util_source"]` naming
`{autoDetect, constrainDevices, cgroup_version}` so two numbers are never
compared across configurations.

### 4.8 GPU identity discipline — the subtle correctness bug

Slurm sets `CUDA_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` /
`GPU_DEVICE_ORDINAL` per step. **NVML numbers GPUs by PCI bus ID; device files
number them by Linux minor.** Upstream is explicit that the mapping is
"nondeterministic and system dependent, and could vary between boots."

⇒ The harness sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and records
`config["visible_devices"]` plus `SLURMD_NODENAME`. A benchmark that cannot name
which physical card it ran on is not reproducible, and ohlala's own rule ("one
pinned card per timing") depends on exactly this.

Per-GPU draining is the operational counterpart, and it lets a single bad card be
taken out without killing the node:

```bash
scontrol update TresName=gres/gpu NodeName=tux1 Uuid=GPU-abc123 Action=Drain Reason=ecc_errors
scontrol update TresName=gres/gpu:a100 NodeName=tux1 Index=ALL Action=Drain Reason=firmware_update
```

A node with any drained TRES is `DEGRADED` until resumed; `MaxDrainedTres` bounds
how much may be drained before the whole node is. **Our evidence importer must
read `DrainedTRES` and refuse to attribute a run to a card that was drained at
the time.**

### 4.9 The allocation model in `paretoplanner`

```
environments/rack-quickscale-90gpu.yaml
        │  (declarative: pools, counts, interconnect, sharing)
        ▼
L3 · allocation
   ├── SlurmExecutionPlane    → sbatch hetjob, srun --het-group, sacct
   ├── K8sExecutionPlane      → (Spec 08) KEDA + llm-d routing
   └── ManualExecutionPlane   → single box / Modal (existing)
        ▼
L2 · serving engines on the granted devices
```

`SlurmExecutionPlane` responsibilities:

1. **Render** a hetjob from an `Environment`: one component per pool, explicit
   `--gres`/`--gpus-per-node`, `--constraint`, `--gres-flags=enforce-links` when
   TP > 1, `--exclusive` only when the topology verification needs it.
2. **Wait** and record `queue_wait_ms` — the backfill-only scheduling of hetjobs
   makes this a real, reportable cost, not noise.
3. **Launch** the harness with `srun --het-group=<n>` per pool so each stage runs
   where it was placed, reading `SLURM_JOB_NODELIST_HET_GROUP_<n>` to discover
   its own nodes.
4. **Collect** after the run: `sacct -j <het_job_id> --format=...` for
   `gres/gpumem`, `gres/gpuutil`, `State`, `ExitCode`, `Elapsed`, plus
   `scontrol show node` for `DrainedTRES` and `Gres`.
5. **Emit** the `EvidenceRecord` with `config.job_ref="<het_job_id>+<offset>"`.

Because a hetjob component **counts as a job against resource limits**, the
renderer must check the account's concurrent-job limit before emitting three
components — a 3-pool hetjob against a 2-job limit fails at submit, and that
failure must be a clear *infeasible* record, not a stack trace.

### 4.10 Non-Slurm L3 paths, for honest comparison

| Path | When | Status |
|---|---|---|
| **Modal** | cloud, no scheduler; the existing two-plane pattern | already implemented |
| **Kubernetes + KEDA** | cloud/on-prem K8s; llm-d routing | Spec 08 |
| **Slurm hetjob** | on-prem HPC, sovereign cluster | **this spec** |
| **Bare metal / laptop** | Edge tier, Metal | Tier 1 |

All four land in the same `EvidenceRecord` with `config["allocation"]` naming the
plane. A `$/1M` from a Modal run and one from a reserved Slurm partition are **not
interchangeable** — the cost model differs (`cloud_opex` vs `sovereign_capex`),
and the dossier must show which is which.

---

## 5. Data contracts

### 5.1 New `Metrics` fields (schema 0.3, additive)

| Field | Meaning | Why |
|---|---|---|
| `compile_ms` | AOT compile wall-clock | ZML compiles ahead of time; cold cache dominates |
| `cold_start_ms` | spawn → first token | "fast cold start" is a headline claim |
| `artifact_mb` | binary / TAR / image size | hermetic artifact = deployment cost |
| `queue_wait_ms` | submit → running (L3) | hetjobs are backfill-only; wait is a real cost |

All optional ⇒ backward compatible with 0.2, no migration.

### 5.2 `config` additions that make a number reproducible

`attention_backend`, `tp_degree`, `link_policy`, `links_verified`,
`sharing{kind,fraction}`, `util_source{autoDetect,constrainDevices,cgroup_version}`,
`visible_devices`, `slurmd_nodename`, `job_ref`, `allocation`, `topology`.
A record missing these for a TP>1 or shared-GPU run is **not admissible evidence**.

### 5.3 We measure; we do not scrape their histogram

| Metric | Source | Rule |
|---|---|---|
| `ttft_*_ms` | client: `first_token − request_start` | boundary is **ours** |
| `itl_*_ms` | inter-token deltas from the stream | quantiles over raw samples, never averaged |
| `tok_s_per_gpu` | `tokens / wall / tp_degree` | `tp_degree` **must** be in `config`; 2-way TP ÷ 1 GPU overstates 2× |
| `util_pct` | `/metrics` or `sacct` | absent ⇒ `None`, with `util_source` recorded |

**Rule:** an unmeasurable metric is `None`. Filling a gap with a vendor number is
how a frontier starts lying.

### 5.4 Published figures are `vendor_claim`, permanently

`zml.ai` publishes TTFT/ITL percentiles (gemma-4-26B-A4B bs=16 on H100×2, B70×2,
MI300X, M3 Max; gemma-4-31B+DFlash on TPU v6e×4 and MI300X; Qwen3.6-27B on M3 Max
and MI300X). They enter as `provenance=vendor_claim` with the URL, and are
excluded from `measured_frontier` by schema 0.2 construction. Their only
legitimate use is a **sanity band**: a 10× gap means our harness is broken.

---

## 6. Libraries required to build the base (v5 §08 socle)
### Packaging boundary: monorepo for specs and adapters, containers for runtimes

**Decision.** Keep the specs and the lightweight Python adapters in this monorepo (one `pyproject.toml`, extras per
capability). **Do not** install the heavy L0/L2 runtimes (ZML + Bazel, vLLM, SGLang, LLMD) into the development
virtualenv: their CUDA/ROCm/Bazel requirements conflict with each other and with a laptop, and a benchmark harness
that cannot be reproduced is not a benchmark. Those live as pinned container digests that the harness launches.

The dependency table above must therefore distinguish **implemented** from **unbuilt** — today `zml-native`,
`infra/` and `serving/` are the latter.

- [ ] Tag every row of the dependency table as implemented or unbuilt against `targets/backends.py`, `infra/` and
  `serving/` — gate: a CI check fails if a row claims an adapter that the registry does not contain.
| Layer | Library | Role | Wave |
|---|---|---|---|
| **L0** | **Triton** | kernels, CUDA+ROCm one source | now (Spec 01) |
| **L0–L1** | **PyTorch** (`torch.export`, `torch.compiler`, `torch.fx`) | reference graph IR peer for model stages; `FakeTensor` / `SymInt` value metadata | now (Spec 16) |
| **L1** | **MLIR** | meta-IR dialect / conversion / legalization framework for `pipeline` and per-target dialects | now (Spec 16) |
| **L0** | **ZML** (Zig/MLIR/OpenXLA/bazel) | AOT cross-ISA backend under test | **this spec** |
| **L0** | Nsight Compute · `rocprof`/Omniperf · `zml-smi` · `bazel` profile | per-ISA profiling | Spec 01 / here |
| **L1** | llm-compressor / GPTQ / AWQ | quantisation + calibration | Spec 06 |
| **L1** | LMCache / HiCache pattern | KV tiering VRAM→RAM→NVMe | Spec 03 |
| **L1** | XGrammar / Outlines | grammar decoding | Spec 04 |
| **L2** | **vLLM**, **SGLang** | serving adapters | now / Spec 12 |
| **L2** | **ZML/LLMD** | cross-ISA serving adapter | **this spec** |
| **L2** | **llm-d** | K8s routing / KV-aware picking | Spec 08 |
| **L2** | TensorRT-LLM | build-time options, distinct schema | Spec 12 |
| **L3** | **Slurm** (`slurmctld`/`slurmd`, `select/cons_tres`, `topology/block`) | heterogeneous allocation | **this spec** |
| **L3** | Kubernetes, **KEDA**, Terraform | autoscaling + IaC | Spec 08 |
| **L4** | **MLX**, llama.cpp, ONNX Runtime, WebGPU | edge fallback | Spec 11 |
| **Harness** | **GuideLLM**, `vllm bench serve`, `inference-perf` | replay | here + Spec 12 |
| **Obs** | Prometheus, OpenTelemetry, `sacct`/`sstat` | metrics + spans | now |

**v5 rule:** layers are adapters behind one contract. Adding ZML or Slurm touches
`targets/backends.py`, one `ServingPort`, and one `ExecutionPlane` — never the
runner, cost model, gates, or plotter.

---

## 7. Implementation phases
### What is built today, and what S1..Sn actually are

**All S1..Sn tasks below are UNBUILT.** `src/paretoplanner/serving/` and `src/paretoplanner/infra/` contain only
`__init__.py`, and `zml-native` is absent from `targets/backends.py`. The previous note ("some tasks are already
done, verify") was wrong, and this line replaces it.

Each `S<n>` is therefore a ticket, not a checklist item, and the first one is the boundary test for the rest:

- [ ] **S1** Implement `LlmdServingAdapter` at `src/paretoplanner/serving/llmd.py` — render the `docker run` with a
  pinned digest, `--shm-size`, the per-ISA device flags, and `HF_TOKEN`; and register `zml-native` in
  `targets/backends.py` — gate: adapter unit tests pass against a mock transport, and a real `measured` record is
  only produced on a live run (the `vllm-endpoint`/`modal-*` gates).
**S1 — Harness skeleton, one backend, one ISA.**
`serving/llmd.py` (`LlmdServingAdapter`: `launch()` renders `docker run` with a
pinned **digest**, `--shm-size=256GB`, `--gpus=all` / `--device=/dev/kfd
--device=/dev/dri` for ROCm / `--device=/dev/dri` for oneAPI, `HF_TOKEN`
passthrough, `--model=hf://…`; `run()` drives the OpenAI stream; `shutdown()`).
`bench/client.py`: concurrent fan-out matching `traffic.concurrency`, streaming
per-token timing, quantiles over raw samples.
**Gate:** one local LLMD-cuda run emits one valid `measured` record.

**S2 — Cross-ISA × attention matrix.** `environments/` gains the ISA axis
(`--isa cuda,rocm,oneapi,metal` × `--engine` × `--attn stablehlo,cute` ×
`--quant`); images pinned by digest in `software.image`; `zml-native` via
`BazelExecutionPlane` cross-compiles to `linux_amd64` and emits
`compile_ms`/`artifact_mb`. `cute` on sm < 8.0 ⇒ infeasible with reason.
**Gate:** ≥1 `measured` per attempted `(isa, engine, attn)` + explicit
`infeasible` records.

**S3 — L3 allocation plane.** `SlurmExecutionPlane` renders hetjobs (§4.9),
records `queue_wait_ms`, collects `sacct`/`scontrol`, and refuses to emit a TP>1
record unless `link_policy` is declared and links verified.
**Gate:** one 3-component hetjob (H100/L4/MI355X) produces three records sharing
one `job_ref`, each with `allocation="slurm"` and `queue_wait_ms`.

**S4 — Calibration hand-off.** `simulate/calibrate.py` consumes LLMD records;
floor of **≥10 points** and **R² ≥ 0.9** before any efficiency override; else
`efficiency=None` + `efficiency_source="uncalibrated"`; report names the fitted
record ids.

**S5 — Comparative dossier.** Frontier over {`llmd`, `vllm`, `sglang`,
`zml-native`} on measured ISAs only, with a per-engine coverage table beside it.
**Gate:** ≥1 LLMD and ≥1 vLLM point in one frontier.

---

## 8. Acceptance gates

| Gate | Threshold |
|---|---|
| **G-parity** | Same model+prompt, greedy: argmax agreement ≥ 0.99 vs HF reference, same dtype. Different text is wrong, not fast. |
| **G-measured** | Every number traces to a `measured` record with pinned digest / bazel commit, `tp_degree`, `attention_backend`, harness version. Zero vendor numbers in the measured partition. |
| **G-coldstart** | `compile_ms`, `cold_start_ms`, `artifact_mb` populated for ≥1 run per (ISA, engine), or `None` **with a reason**. |
| **G-support-matrix** | Unsupported model (DeepSeek on LLMD, Qwen3.6 on `zml-native`) ⇒ `infeasible` naming the reason. Never silent substitution. |
| **G-attn-feasibility** | `cute` on sm < 8.0 ⇒ infeasible with reason; no silent downgrade. |
| **G-allocation** | Every L3 record carries `job_ref`, `allocation`, `queue_wait_ms`, `visible_devices`, `slurmd_nodename`. A hetjob record set shares one `het_job_id`. |
| **G-topology** | TP>1 ⇒ `link_policy` declared; `enforce-links` runs assert `links_verified`. A TP number without both is inadmissible. |
| **G-sharing** | MPS/shard/MIG runs set `config.sharing` and are excluded from the comparable set; MIG `util_pct` is `None` (NVML limitation). |
| **G-drained** | Importer reads `DrainedTRES`; a run attributed to a card drained at run time is rejected. |
| **G-calibration** | ≥10 points **and** R² ≥ 0.9 before any override; else `uncalibrated`. |
| **G-disambiguation** | `backend.key="llmd"` ⇒ `vendor="zml"`; nothing attributable to `llm-d/llm-d`. Recursive JSON-AST assertion. |
| **G-offline** | The whole matrix validates with no network and no GPU; only execution needs hardware. |

---

## 9. Honesty boundary

1. **No measured rack-scale number.** LLMD: tensor/expert parallelism only, no
   pipeline parallelism, no cross-node router. Tier 3 = per-node × count × stated
   efficiency factor, labelled `modelled`.
2. **No "ZML is faster" headline.** Likely truthful outcome: loses to vLLM on
   CUDA, is the *only* option on oneAPI/TPU. A **coverage** win. The dossier must
   be able to say both.
3. **No TPU/Trainium measurement in v1.** TPU needs `--privileged --net=host`;
   Trainium has no LLMD image. Both `arch_ready`, reason recorded.
4. **No DFlash generalisation.** Gemma 4 series only; "up to 10×" stays a vendor
   claim until measured on our workload.
5. **No alpha-hiding.** LLMD is upstream-labelled alpha; the label goes in
   `software.versions`.
6. **No cross-claiming llm-d results.** Its 3×/70%/13.9× figures belong to L3 and
   are never attributed to ZML.
7. **No shared-GPU numbers in the comparable set.** MPS/shard/MIG are recorded and
   excluded, not quietly averaged in.

---

## 10. Open questions (resolve by measurement, not assumption)

1. Does LLMD expose per-request batching internals? If not, `queueing()` cannot be
   validated and LLMD points stay **measured-only, unmodelled**.
2. Is `zml-smi` usable in a container without `--privileged`? Decides whether
   `dram_pct` exists for containers or only Metal/bare metal.
3. Does the ROCm image need host ROCm, or is it self-contained as claimed (3.9 GB)?
4. Pin `MODULE.bazel.lock` alongside `MODULE.bazel`? Lean **yes**.
5. Does `--backend=cute` shift numerics past the 1e-2 parity gate? Measure it.
6. Which `select/cons_tres` + `topology/block` configuration will the pilot cluster
   actually run? Determines whether `ChunkSizes` is available or `Links` alone.

---

## 11. Monid for third-party evidence

```bash
monid generate_session_id
monid discover -q "GPU specifications price"
monid discover -q "inference benchmark leaderboard"
```

Bounded strictly: fills `targets/presets.py` gaps (Rubin/Qualcomm specs, street
price) and third-party sanity bands, all as `vendor_claim`, all excluded from the
measured partition. Every Monid value records `-p`/`-e`, run id, and cost in
`source`. **Monid never populates a `measured` record.**

---

## 12. Review gates

### 12.1 `G-review-01` — Gemini-4-neon

```bash
.venv/bin/python tools/gemini_review.py \
  --plan specs/02-zml-llmd-benchmark/SPEC.md \
  --context docs/reviews/zml-upstream-notes.md --out docs/reviews/
```

### 12.2 `G-review-02` — GLM-5.4 (Loop Transformer)

`docs.z.ai` — `POST https://api.z.ai/api/paas/v4/chat/completions`,
model `glm-5.4`, `Authorization: Bearer $ZAI_API_KEY`,
`temperature: 1`, `top_p: 0.95`, `reasoning_effort: max`,
`thinking: {type: "enabled", clear_thinking: false}`; 1M ctx / 128K out.
GLM-5.4's Loop Transformer (28 shared layers × 2 iterations, gated progressive
updates, hybrid KV cache) makes it a credible judge of whether our L0/L2
measurement boundaries isolate what we claim.

Four personas: **Kernel/Compiler** (boundaries, `cute` vs `stablehlo` fairness),
**Numerics** (`tok_s_per_gpu`, `--seqlen=2048`), **Structural** (is the
infeasibility matrix complete across model × engine × ISA × attn × quant ×
*tp_degree* × *sharing*), **Tech Lead** (solo-executable? cheapest falsification?).

Deliverable: `tools/glm_review.py` — probe → call → markdown + findings.json.
Set `ZAI_API_KEY` in the environment; never commit the literal. **Rotate any key
that has appeared in a transcript.**

**Gate:** artifact exists; every finding triaged into
`specs/02-zml-llmd-benchmark/DECISIONS.md`; accepted changes edited in before S1.
**Offline fallback:** `docs/REVIEW_CHECKLIST.md`, waiver recorded in §12 and §13.

---

## 13. Execution order

1. **R1** — write this spec
2. **R2** — `tools/glm_review.py`; run `G-review-02`; triage
3. **R3** — run `G-review-01`; triage
4. **R4** — fold accepted changes into the spec
5. **S1** — harness + `llmd` adapter + client; one measured CUDA record
6. **S2** — cross-ISA × attention matrix; infeasible records
7. **S3** — `SlurmExecutionPlane`; one 3-pool hetjob producing three records
8. **S4** — calibration at the review floor
9. **S5** — comparative dossier

Both reviews precede S1. If either is unavailable, the offline checklist runs and
the waiver is logged — never silently skipped.

---

## 14. Verification commands

```bash
cd paretoplanner

# R2 / R3 — reviews
export ZAI_API_KEY=...    # rotate first if it appeared in a transcript
.venv/bin/python tools/glm_review.py --plan specs/02-zml-llmd-benchmark/SPEC.md \
  --out docs/reviews/ --model glm-5.4
.venv/bin/python tools/gemini_review.py \
  --plan specs/02-zml-llmd-benchmark/SPEC.md --out docs/reviews/

# Tier 1 — Metal, on this machine
llmd --model=hf://Qwen/Qwen3.6-27B &
paretoplanner bench --workload examples/quickscale-rag.yaml \
  --backend llmd --isa metal --base-url http://localhost:8000 \
  --out evidence/llmd-metal.jsonl

# Tier 2 — CUDA reference
docker run -p 8000:8000 --shm-size=256GB --gpus=all -e HF_TOKEN \
  zmlai/llmd:cuda --model=hf://Qwen/Qwen3.6-27B &

# the comparison that matters
vllm serve Qwen/Qwen3.6-27B --port 8001 &

# Tier 3 — three-pool heterogeneous allocation
sbatch --job-name=pp-het \
  --nodes=24 --gres=gpu:h100:1   --constraint=h100 : \
  --nodes=48 --gres=gpu:l4:1     --constraint=l4   : \
  --nodes=18 --gres=gpu:mi355x:1 --constraint=amd  \
  bench_hetjob.sh

squeue --jobs=$(sacct -X --starttime=now-1h --format=JobIDRaw,JobName%20 -n \
  | awk '$2=="pp-het"{print $1}' | head -1)
sacct -j <het_job_id> --format=JobID,State,Elapsed,AllocTRES,TRESUsageInAve%80

# verify TP placement was NVLink-enforced before trusting a TP number
.venv/bin/python - <<'PY'
import json, pathlib, glob
for f in glob.glob("evidence/llmd-*.jsonl"):
    for line in pathlib.Path(f).read_text().splitlines():
        r = json.loads(line)
        tp = r.get("config", {}).get("tp_degree", 1)
        if tp > 1:
            assert r["config"].get("link_policy"), f"TP>{1} without link_policy: {r['id']}"
            if r["config"]["link_policy"] == "enforce-links":
                assert r["config"].get("links_verified"), f"unverified links: {r['id']}"
print("TP topology declarations complete")
PY

# G-disambiguation as a JSON-AST assertion
.venv/bin/python - <<'PY'
import json, pathlib
d = json.loads(pathlib.Path("out/dossier-zml.json").read_text())
def walk(n):
    if isinstance(n, dict):
        if n.get("backend") == "llmd":
            assert n.get("vendor") == "zml", f"llmd without vendor=zml: {n}"
        for v in n.values(): walk(v)
    elif isinstance(n, list):
        for v in n: walk(v)
walk(d); print("disambiguation clean")
PY
```

---

## 15. Lineage

Extends the approved plan `~/.commandcode/plans/zml-llmd-benchmark-integration.md`,
incorporating the owner's review note: **add Slurm / large-scale heterogeneous GPU
cluster allocation** (§4), and the verified upstream facts on heterogeneous jobs,
GRES/`AutoDetect`, `Links`/`ChunkSizes` topology, MPS/shard/MIG sharing, TRES
accounting, and GPU identity numbering.
