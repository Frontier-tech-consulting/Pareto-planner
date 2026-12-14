# Steering — what is installed, and what is deliberately optional

## Core (always required)

`pydantic>=2.9`, `pyyaml`, Python 3.11–3.15. The planner is pure arithmetic plus data: it must import and run with
**nothing else**.

## Optional extras, each of which must degrade cleanly

| Extra | Packages | What breaks without it |
|---|---|---|
| `data` | dlt, dagster, google-cloud-bigquery, duckdb, db-dtypes, pyarrow | the ETL adapters report `available() == False`; the node still prices `etl` from its declaration, labelled `modelled` |
| `edge` | litert-lm-api, qai-hub | edge probing reports `not-installed`; the QNN/DLC seam still probes artefacts |
| `qnn` | onnx | `prepare_onnx_for_qnn` refuses with `missing_onnx` |
| `kernel-cuda` / `kernel-cuda-fa4` / `kernel-triton` | flashinfer-python, flash-attn, flash-attn-4, triton, einops | the kernel plugins' `supports()` returns `False` and resolution falls through to `BackendEfficiencyPlugin` |
| `deploy` | qovery, kubernetes | renderers report `*_AVAILABLE = False` |
| `modal` | modal | `LocalExecutionPlane` still runs; Modal probes refuse by name |

**Rule for an agent:** never make an optional package a hard dependency of `planner/` or `simulate/`. The test is
`uv run python -c "import paretoplanner.planner"` in a bare venv, which CI runs as the "Wheel builds and imports
standalone" job.

## Framework boundaries an agent must not cross

- **Kernel authoring** lives in `kernel-engineering/ohlala-v1-model/` (Spec 01), not here.
- **Engine internals** (batching, paged attention, routing) are the engines'; Spec 02/14 benchmark them.
- **Vocabulary** (ISA, backends, kernel identity) is Spec 15's; `targets/` and `standards/` implement it.
