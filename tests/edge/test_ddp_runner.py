"""Unit tests for the Google Cloud DDP edge runner (Spec 03 / Spec 13 §2a fallback)."""

from __future__ import annotations

import json
from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from paretoplanner.edge import (
    CommandOutput,
    DdpDeviceSpec,
    DdpEdgeConfig,
    DdpError,
    EdgeRuntime,
    build_ddp_submit_command,
    estimated_ddp_cost_usd,
    parse_ddp_benchmark_output,
    run_ddp_edge_bench,
)
from paretoplanner.evidence import EvidenceStatus, EvidenceStore
from paretoplanner.evidence.stack import DeviceKind, NumericsSpec

pytestmark = pytest.mark.unit


class _FakeRunner:
    """In-memory CommandRunner for deterministic offline DDP tests (SOLID DIP)."""

    def __init__(self, output: CommandOutput) -> None:
        self.output = output
        self.calls: list[tuple[tuple[str, ...], int]] = []

    def run(self, argv: Sequence[str], *, timeout_s: int) -> CommandOutput:
        self.calls.append((tuple(argv), timeout_s))
        return self.output


def _config(**overrides) -> DdpEdgeConfig:
    base = {
        "project_id": "ultimate3dreconstructionstack",
        "gcs_bucket_uri": "gs://pareto-ddp-results",
        "artifact_path": "/tmp/llama-bench-arm64",
        "timeout_s": 600,
        "max_budget_usd": 2.00,
    }
    base.update(overrides)
    return DdpEdgeConfig(**base)


def test_ddp_config_validates_bucket_runtime_and_device_kind():
    with pytest.raises(ValidationError, match="gs://"):
        _config(gcs_bucket_uri="http://not-gcs")
    with pytest.raises(ValidationError, match="qai_hub_runner"):
        _config(runtime=EdgeRuntime.QAI_HUB)
    with pytest.raises(ValidationError, match="litert_backend"):
        _config(runtime=EdgeRuntime.LITERT_LM, litert_backend=None)
    with pytest.raises(ValidationError, match="is_exact_target"):
        DdpDeviceSpec(device_kind=DeviceKind.PROXY, is_exact_target=True)


def test_ddp_cost_guard_and_command_builder():
    # 600s = 10 min * $0.085/min = $0.85 < $2.00 ceiling.
    assert estimated_ddp_cost_usd(600) == pytest.approx(0.85)
    with pytest.raises(ValueError):
        estimated_ddp_cost_usd(0)

    cfg = _config(test_apk_path="/tmp/test.apk")
    cmd = build_ddp_submit_command(cfg, account="dev@example.com")
    assert cmd[:5] == ("gcloud", "alpha", "device-run", "sessions", "submit")
    assert "--device=model=e1q,version=34" in cmd
    assert "--apps=/tmp/llama-bench-arm64,/tmp/test.apk" in cmd
    assert "--account=dev@example.com" in cmd


def test_parse_ddp_output_converts_units_and_enforces_p95_sample_floor():
    # n_samples=12 < MIN_SAMPLES_FOR_P95 (40) -> p95 quantiles suppressed cleanly to None.
    small = parse_ddp_benchmark_output(
        json.dumps(
            {
                "ttft_p50_us": 42_500,
                "ttft_p95_us": 88_000,
                "itl_p50_us": 18_200,
                "itl_p95_us": 31_000,
                "decode_tok_s": 54.9,
                "peak_ram_bytes": 1_048_576 * 850,
                "n_samples": 12,
                "kv_len_start": 256,
            }
        )
    )
    assert small.ttft_p50_ms == pytest.approx(42.5)
    assert small.itl_p50_ms == pytest.approx(18.2)
    assert small.ttft_p95_ms is None
    assert small.itl_p95_ms is None
    assert small.peak_ram_mb == pytest.approx(850.0)

    # n_samples=50 >= 40 -> p95 tails preserved.
    large = parse_ddp_benchmark_output(
        json.dumps(
            {
                "ttft_p50_ms": 40.0,
                "ttft_p95_ms": 62.0,
                "itl_p50_ms": 17.5,
                "itl_p95_ms": 23.0,
                "n_samples": 50,
            }
        )
    )
    assert large.ttft_p95_ms == pytest.approx(62.0)
    assert large.itl_p95_ms == pytest.approx(23.0)

    with pytest.raises(DdpError, match="ddp_parse_error"):
        parse_ddp_benchmark_output("not json at all")


def test_run_ddp_edge_bench_records_measured_evidence_and_fails_closed(tmp_path):
    store = EvidenceStore(tmp_path / "ddp-evidence.jsonl")
    payload = {
        "session_id": "sess-s24-001",
        "metrics": {
            "ttft_p50_ms": 38.4,
            "itl_p50_ms": 15.6,
            "itl_p95_ms": 19.2,
            "prefill_tok_s": 6400.0,
            "decode_tok_s": 64.1,
            "peak_ram_mb": 920.0,
            "n_samples": 45,
            "kv_len_start": 256,
        },
    }
    runner = _FakeRunner(CommandOutput(returncode=0, stdout=json.dumps(payload), stderr=""))
    cfg = _config(
        runtime=EdgeRuntime.LITERT_LM,
        litert_backend="npu",
        numerics=NumericsSpec(weight_dtype="w4", activation_dtype="int16"),
    )
    res = run_ddp_edge_bench(cfg, runner=runner, store=store)

    assert res.session_id == "sess-s24-001"
    assert res.record.provenance is EvidenceStatus.MEASURED
    assert res.record.layer == "L4"
    assert res.record.metrics.itl_p95_ms == pytest.approx(19.2)
    assert res.record.runtime_stack is not None
    assert res.record.runtime_stack.litert_backend == "npu"
    assert len(store.load_all()) == 1

    # Budget guard rejects over-cap timeouts before running gcloud.
    with pytest.raises(DdpError, match="ddp_budget_exceeded"):
        run_ddp_edge_bench(_config(timeout_s=3600, max_budget_usd=2.00), runner=runner)

    # SERVICE_DISABLED maps cleanly to ddp_api_disabled.
    disabled = _FakeRunner(
        CommandOutput(
            returncode=1,
            stdout="",
            stderr="ERROR: reason: SERVICE_DISABLED devicerun.googleapis.com",
        )
    )
    with pytest.raises(DdpError, match="ddp_api_disabled"):
        run_ddp_edge_bench(cfg, runner=disabled)
