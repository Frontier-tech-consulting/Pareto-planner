"""M4 tests: vLLM adapter real code paths, execution planes, end-to-end sweep
to evidence to frontier — no mocks of the code under test."""

from __future__ import annotations

import pytest

from paretoplanner.evidence import (
    CloudOpexCost,
    Cost,
    DeviceInfo,
    EvidenceRecord,
    EvidenceStore,
    Metrics,
    Quality,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.infra import JobSpec, LocalExecutionPlane, ModalExecutionPlane, plane_for
from paretoplanner.planner import compute_frontier, recommend
from paretoplanner.serving import (
    ConfigError,
    VllmServingAdapter,
    cost_from_bench,
    parse_bench_json,
    sweep_grid,
)
from paretoplanner.workload import WorkloadSpec

# --- serve_command: the real argv mapping ------------------------------------


def test_serve_command_full_mapping():
    adapter = VllmServingAdapter()
    spec = adapter.launch(
        {
            "model": "Qwen/Qwen2.5-7B",
            "max_num_seqs": 64,
            "gpu_memory_utilization": 0.92,
            "enable_prefix_caching": True,
            "enforce_eager": False,
            "kv_cache_dtype": "fp8",
            "block_size": 16,
        }
    )
    argv = list(spec.argv)
    # Positional model first; every mapped key present exactly once with its
    # value; bool False emits nothing; ordering is deterministic (map order).
    assert argv[:3] == ["vllm", "serve", "Qwen/Qwen2.5-7B"]
    assert argv.count("--max-num-seqs") == 1
    # Pair flags with values by walking: bare bool flags carry no value.
    flag_values: dict[str, str | None] = {}
    tokens = argv[3:]
    i = 0
    while i < len(tokens):
        flag = tokens[i]
        if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            flag_values[flag] = tokens[i + 1]
            i += 2
        else:
            flag_values[flag] = None  # bare bool flag
            i += 1
    assert flag_values == {
        "--max-num-seqs": "64",
        "--gpu-memory-utilization": "0.92",
        "--kv-cache-dtype": "fp8",
        "--block-size": "16",
        "--enable-prefix-caching": None,
    }
    assert "--enforce-eager" not in argv
    # Deterministic across calls:
    assert spec == adapter.launch(
        {
            "model": "Qwen/Qwen2.5-7B",
            "max_num_seqs": 64,
            "gpu_memory_utilization": 0.92,
            "enable_prefix_caching": True,
            "enforce_eager": False,
            "kv_cache_dtype": "fp8",
            "block_size": 16,
        }
    )


def test_serve_command_rejects_unknown_keys():
    with pytest.raises(ConfigError, match="unknown vLLM config keys"):
        VllmServingAdapter.serve_command({"max_num_seqs": 8, "totally_made_up": 1})


def test_serve_command_rejects_bad_types():
    with pytest.raises(ConfigError, match="not coercible"):
        VllmServingAdapter.serve_command({"max_num_seqs": "sixty-four"})


def test_serve_command_bool_flag_type_checked():
    with pytest.raises(ConfigError, match="must be a bool"):
        VllmServingAdapter.serve_command({"enable_prefix_caching": "yes"})


# --- sweep grid ---------------------------------------------------------------


def test_sweep_grid_full_cross_product_and_validity():
    cells = sweep_grid({"model": "Qwen/Qwen2.5-0.5B"})
    assert len(cells) == 2 * 3 * 2 * 2  # 24 cells
    ids = {cell.id for cell in cells}
    assert len(ids) == 24  # unique
    # Every cell must produce a valid serve command — the grid never emits
    # configs the adapter would reject.
    for cell in cells:
        argv = VllmServingAdapter.serve_command(cell.config)
        assert argv[0] == "vllm"
        assert "--gpu-memory-utilization" in argv


# --- bench parsing + pricing on realistic vLLM bench output -------------------


BENCH_JSON = {
    "median_ttft_ms": 210.4,
    "p95_ttft_ms": 512.7,
    "median_itl_ms": 18.2,
    "p95_itl_ms": 41.9,
    "output_throughput": 950.3,
}


def test_parse_bench_json_realistic_shape():
    metrics = parse_bench_json(BENCH_JSON)
    assert metrics.ttft_p50_ms == 210.4
    assert metrics.ttft_p95_ms == 512.7
    assert metrics.itl_p95_ms == 41.9
    assert metrics.tok_s_per_gpu == 950.3


def test_parse_bench_json_missing_fields_stay_none():
    metrics = parse_bench_json({"median_ttft_ms": 100.0})
    assert metrics.ttft_p50_ms == 100.0
    assert metrics.ttft_p95_ms is None
    assert metrics.tok_s_per_gpu is None


def test_cost_from_bench_real_throughput():
    cost = cost_from_bench(BENCH_JSON, 1.1, price_table_version="modal-2026-11")
    assert isinstance(cost, CloudOpexCost)
    assert cost.usd_per_1m_tokens == pytest.approx(1.1 / (950.3 * 3600) * 1e6, rel=1e-4)
    assert cost.price_table_version == "modal-2026-11"


def test_cost_from_bench_refuses_no_throughput():
    with pytest.raises(ValueError, match="cannot price honestly"):
        cost_from_bench({"median_ttft_ms": 1.0}, 1.1, price_table_version="x")


# --- execution planes ---------------------------------------------------------


def test_local_plane_runs_callable_and_normalizes():
    from pathlib import Path

    plane = LocalExecutionPlane()
    # JSON-native values round-trip unchanged:
    result = plane.execute(lambda: {"answer": 42, "when": "now"})
    assert result == {"answer": 42, "when": "now"}
    # Non-JSON types are coerced via default=str rather than crashing:
    result = plane.execute(lambda: {"artifact": Path("/tmp/x")})
    assert result == {"artifact": "/tmp/x"}


def test_local_plane_rejects_job_spec():
    plane = LocalExecutionPlane()
    with pytest.raises(TypeError):
        plane.execute(JobSpec(app_path="app.py", function_name="f"))


def test_modal_plane_lazy_import_error_is_actionable():
    pytest.importorskip("shutil", reason="stdlib")
    import shutil

    if shutil.which("modal") is not None:
        pytest.skip("modal installed; the lazily-guarded path is not exercised here")
    plane = ModalExecutionPlane("app.py", "sweep")
    with pytest.raises(RuntimeError, match="modal client not installed"):
        plane.execute(JobSpec(app_path="app.py", function_name="sweep"))


def test_modal_plane_rejects_in_process_callables():
    plane = ModalExecutionPlane("app.py", "sweep")
    with pytest.raises(TypeError, match="declared entrypoints"):
        plane.execute(lambda: {})


def test_plane_for_factory():
    assert plane_for("local").name == "local"
    modal_plane = plane_for(
        "modal", app_path="infra/app.py", function_name="sweep", gpu="A100-40GB"
    )
    assert isinstance(modal_plane, ModalExecutionPlane)
    assert modal_plane.gpu == "A100-40GB"
    with pytest.raises(ValueError, match="unknown execution plane"):
        plane_for("slurm")


# --- end-to-end: sweep -> records -> frontier (real code under test) ----------


def test_sweep_to_frontier_end_to_end(tmp_path):
    """The Phase-0 pipeline with the real adapter and real planner: sweep cells
    -> priced records -> 3D frontier -> recommendation honoring constraints."""
    workload = WorkloadSpec.single_model(
        "sweep",
        "Qwen/Qwen2.5-0.5B",
        constraints={"ttft_p95_ms_max": 500, "quality_score_min": 0.6},
    )
    adapter = VllmServingAdapter()
    cells = sweep_grid(workload.stages[0].config)

    store = EvidenceStore(tmp_path / "evidence.jsonl")
    # Synthetic but physically-plausible bench results per cell: more seqs ->
    # higher throughput and TTFT; prefix caching -> better TTFT. The point is
    # exercising the REAL pipeline (adapter -> record -> planner), not claiming
    # GPU numbers; device is cpu/mock so `measured` stays false.
    for i, cell in enumerate(cells):
        seqs = cell.config["max_num_seqs"]
        cached = cell.config["enable_prefix_caching"]
        tok_s = 400.0 + 30.0 * seqs
        ttft = 900.0 - 8.0 * seqs - (150.0 if cached else 0.0)
        cost_block = cost_from_bench({"output_throughput": tok_s}, 1.1, price_table_version="test")
        store.append(
            EvidenceRecord(
                spec_ref="specs/test-sweep",
                layer="L2",
                provenance="modelled",
                source="test-sweep:synthetic",
                device=DeviceInfo(vendor="cpu", name="mock-sweep"),
                software=SoftwareInfo(versions={"vllm": "0.32"}),
                workload=WorkloadFingerprint(profile="single", model="Qwen/Qwen2.5-0.5B"),
                config=cell.config,
                metrics=Metrics(
                    ttft_p50_ms=ttft * 0.6,
                    ttft_p95_ms=ttft,
                    itl_p50_ms=1000.0 / tok_s,
                    tok_s_per_gpu=tok_s,
                ),
                quality=Quality(eval_suite="mock-suite", score=0.75 + 0.001 * i),
                cost=Cost(model="cloud_opex", cloud_opex=cost_block),
                verdict=Verdict(gate="pass"),
            )
        )

    records = store.load_all()
    frontier, dominated = compute_frontier(records)
    assert 0 < len(frontier) < len(records)  # a real frontier, not everything
    assert len(dominated) > 0
    assert all(p.provenance == "modelled" for p in frontier)

    # The sweep emits modelled rows, so a recommendation needs the explicit
    # opt-in. Default-off is the point: a modelled pick must never happen by
    # accident.
    assert recommend(frontier) is None
    chosen = recommend(frontier, allow_modelled=True)
    assert chosen is not None
    # Quality-per-dollar maximization: chosen config must be on the frontier
    assert any(p.record_id == chosen.record_id for p in frontier)

    # The adapter can regenerate the exact LaunchSpec for the chosen point:
    spec = adapter.launch(chosen.config)
    assert "--max-num-seqs" in spec.argv
