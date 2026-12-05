# ohlala kernel example — how L0 evidence enters ParetoPlanner

This directory is the **entire** integration surface between a Triton kernel repository and
ParetoPlanner. There is no `pip install` of the kernel package, no shared venv, and no import in
either direction: the kernel repo writes JSONL, and the planner validates and ingests it.

```
ohlala-v1-model/                      this repo
  kernels/*.py                          src/paretoplanner/evidence/l0_import.py
  infra/app.py::emit_evidence   ──▶     examples/ohlala-kernel-example/emit_l0.py   ──▶  evidence.jsonl
  docs/results/l0_evidence.jsonl        (validates + applies the G-evidence gate)
        ▲
        └── results/ in this directory holds the measured artifacts those rows cite
```

## What is in `results/`

| File | What it is | Provenance |
|---|---|---|
| `mamba3-mimo-benchmark.md` | The measured A100-40GB results: kernel-isolated `2.92×` at S=512, whole-model median `~1.28×`, the `block_l` sweep, and the negative result that the chunked rewrite did not move the end-to-end number | `measured` — every row names its device and its run |
| `egm-loop-spec01.md` | The per-iteration log of proposed → gated → accepted/rejected kernel changes | process record, not a measurement |

Both are cited, not regenerated. Nothing in this directory is a projection.

## Run it

All commands run from the **repo root**.

```bash
# 1. Import rows a kernel run already produced (path into the kernel repo)
python examples/ohlala-kernel-example/emit_l0.py \
  --jsonl ../ohlala-v1-model/docs/results/l0_evidence.jsonl \
  --out evidence.jsonl

# 2. Or point at a results directory and let it find l0_evidence.jsonl
python examples/ohlala-kernel-example/emit_l0.py \
  --results examples/ohlala-kernel-example/results/

# 3. Validate only (no store written). With no arguments at all it looks in its
#    own results/ directory first.
python examples/ohlala-kernel-example/emit_l0.py
```

No `l0_evidence.jsonl` ships in `results/` — the file exists only after a kernel run
produces it. Until then commands 2 and 3 exit `2` with the upstream command and write
nothing; that is the intended contract, not a broken example.

Output is a JSON summary — imported count, kernel kinds, and the gate verdict:

```json
{"input": "...", "imported": 2, "kernels": ["flash_attn", "rmsnorm"],
 "gate": "G-evidence", "gate_passed": true, "store": "evidence.jsonl"}
```

Exit codes: `0` gate passed · `1` gate failed (detail names the missing control) · `2` no
input file · `3` the input could not be ingested (schema or parity error). `--out` is
written **only** when the gate passes.

**Exit 2 is the honest path, not an error to work around.** If `l0_evidence.jsonl` is absent this
script prints the upstream command and stops. It never synthesises a row. A benchmark that was not run
is not evidence, and a placeholder carrying `provenance="measured"` would be worse than no record.

## The row contract

Each line must satisfy `paretoplanner.evidence.l0_import.L0EvidenceRow`:

| Field | Requirement | Why |
|---|---|---|
| `scope` | `"kernel_l0"` | keeps kernel rows out of serving frontiers |
| `provenance` | `"measured"` | the only admissible value for L0 |
| `device` | not `arch_ready` | no silicon, no measurement |
| `metrics` | discriminated `rmsnorm` \| `flash_attn` | a GB/s row and a TFLOP/s row are not interchangeable |
| `controls` | all four typed controls | `ir_spill_count`, `ncu_metrics_verified`, `torch_twice_self_consistency`, `interpret_micro_smoke` |
| `verdict` | `gate="pass"` | parity precedes timing; failing rows are refused unless `--skip-failed` |
| `key` | unique `(kernel, config_winner, shape)` | a duplicate is a rerun, not a second data point |

`G-evidence` then checks the assembled set: at least one record; `scope="kernel_l0"` and
`provenance="measured"` on every row; a passing verdict; no serving cost; a quality block; a
discriminated metrics kind; typed controls present **and** `ir_spill_count == 0`; and unique
`(kernel, config_winner, shape)` keys. It does not require one record per kernel — a single
`rmsnorm` row passes.

## The Python API

The CLI is a thin wrapper over two functions in `paretoplanner.evidence`; import them
directly when you already have records in memory:

```python
from paretoplanner.evidence import EvidenceStore, import_l0_jsonl, validate_l0_evidence_gate

# Ingest into a scratch store first. A row can be schema-valid and still fail the
# G-evidence gate (a non-zero ir_spill_count, a duplicate key), and import_l0_jsonl
# appends as it validates — so the destination is only written once the gate passes.
scratch = EvidenceStore("l0_scratch.jsonl")
records = import_l0_jsonl("l0_evidence.jsonl", scratch)  # schema + parity, fail-closed
gate = validate_l0_evidence_gate(records)                # the G-evidence gate
assert gate.passed, gate.detail

store = EvidenceStore("evidence.jsonl")
for record in records:
    store.append(record)
```

`l0_row_to_record(row)` converts a single validated `L0EvidenceRow` into an `EvidenceRecord`
when you are not reading a JSONL file at all.

## The loop that produces the rows

This is the EGM loop `results/egm-loop-spec01.md` records, one iteration per line:

```
propose  →  parity (fp16 + bf16, vs torch reference)  →  IR/PTX audit (spill count)
         →  ncu (DRAM roofline %, occupancy, stalls)   →  bench (p50 / p20 / p80, pinned card)
         →  record (only parity-passing shapes become rows)
         →  Amdahl (what share of the forward did this kernel actually own?)
```

Two disciplines make the numbers usable, and both are visible in `results/`:

1. **The ceiling is part of the result.** The Mamba-3 scan is `2.92×` isolated but `~1.28×`
   end-to-end, because the scan is ~11 % of the forward. A row that reports only the isolated speedup
   invites exactly the wrong purchase.
2. **Negative results ship.** The chunked rewrite is correct, faster in isolation, and did not move
   the end-to-end number. `block_l` sweeps show why: the curve is flat from 28 waves to 3.6, so
   occupancy was not the binding constraint. That is in `results/` because it is the most useful row
   in the file.

## What this example does not do

- **It does not run kernels.** No GPU, no network, no Modal. Live GPU gates are opt-in
  (`PARETO_GPU_TESTS=1`) and live in `tests/test_gpu_benchmarks.py`.
- **It does not claim the remaining Spec 01 work is finished.** The `weight_offset` fp32-promotion fix
  and `flash_attn` forward are tracked in `specs/01-triton-kernel-optimizer/`, gated on real hardware.
  Rows appear here only after those gates pass.
- **It does not extend the metrics schema.** `rmsnorm` and `flash_attn` are the only L0 kinds; a new
  kernel kind is a schema change with its own review, not something an example invents.
