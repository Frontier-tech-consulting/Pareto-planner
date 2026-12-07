"""Tests for Spec 03 S6 — LiteRT-LM session runner & G-session acceptance gate.

Uses the real ``litert_lm.Backend`` and ``litert_lm.BenchmarkInfo`` types from
the installed ``litert-lm-api`` package with an injectable fake engine so the
full pipeline — timing selection, unit guards, ``RuntimeStack`` provenance,
``EnvironmentState``, Layer 2 ``TARGET_EXECUTED`` verification, and
``EvidenceStore`` round-tripping — runs offline in milliseconds without a 2.5 GB
``.litertlm`` download.
"""

from __future__ import annotations

import os
import resource
from pathlib import Path
from typing import Any

import pytest

# These tests use the real SDK types (not mocks), so they need the [edge] extra.
# A bare `pip install paretoplanner` must still collect the suite cleanly, hence
# importorskip rather than a bare import: absent SDK means skip, not ImportError.
litert_lm = pytest.importorskip("litert_lm", reason="requires the [edge] extra (litert-lm-api)")

from paretoplanner.edge import (  # noqa: E402 - after importorskip by design
    EdgeRuntime,
    FailureReason,
    LiteRTSessionConfig,
    ProbeLayer,
    capture_environment_state,
    run_litert_session,
    verify_target_backend,
)
from paretoplanner.edge.session import _process_peak_rss_mb  # noqa: E402
from paretoplanner.evidence import EvidenceStatus, EvidenceStore  # noqa: E402
from paretoplanner.evidence.metrics import MIN_SAMPLES_FOR_P95  # noqa: E402
from paretoplanner.evidence.stack import ActivationDtype, NumericsSpec  # noqa: E402


class _FakeConversation:
    def __init__(
        self,
        *,
        reply_text: str = "Roofline bounds throughput by memory bandwidth or peak FLOPs.",
        benchmark_info: Any = None,
        stream_chunks: list[str] | None = None,
        fail_benchmark_info: bool = False,
        fail_send: Exception | None = None,
    ) -> None:
        self._reply_text = reply_text
        self._benchmark_info = benchmark_info
        self._stream_chunks = stream_chunks or ["Roofline ", "bounds ", "throughput."]
        self._fail_benchmark_info = fail_benchmark_info
        self._fail_send = fail_send

    def __enter__(self) -> _FakeConversation:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def send_message(self, message: Any, **kwargs: Any) -> dict[str, Any]:
        if self._fail_send is not None:
            raise self._fail_send
        return {"role": "assistant", "content": self._reply_text}

    def send_message_async(self, message: Any, **kwargs: Any):
        if self._fail_send is not None:
            raise self._fail_send
        for chunk in self._stream_chunks:
            yield {"role": "assistant", "content": chunk}

    def get_benchmark_info(self) -> Any:
        if self._fail_benchmark_info:
            raise RuntimeError("benchmark info disabled")
        return self._benchmark_info


class _FakeEngine:
    def __init__(
        self,
        *,
        benchmark_info: Any = None,
        stream_chunks: list[str] | None = None,
        fail_benchmark_info: bool = False,
        fail_init: Exception | None = None,
        fail_send: Exception | None = None,
        seen_kwargs: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        if seen_kwargs is not None:
            seen_kwargs.append(kwargs)
        if fail_init is not None:
            raise fail_init
        self._benchmark_info = benchmark_info
        self._stream_chunks = stream_chunks
        self._fail_benchmark_info = fail_benchmark_info
        self._fail_send = fail_send
        self.conversations_created = 0

    def __enter__(self) -> _FakeEngine:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def create_conversation(self, **kwargs: Any) -> _FakeConversation:
        self.conversations_created += 1
        return _FakeConversation(
            benchmark_info=self._benchmark_info,
            stream_chunks=self._stream_chunks,
            fail_benchmark_info=self._fail_benchmark_info,
            fail_send=self._fail_send,
        )


def _write_fake_model(tmp_path: Path, size_bytes: int = 2 * 1024 * 1024) -> Path:
    model = tmp_path / "gemma-4-e2b.litertlm"
    model.write_bytes(b"\x00" * size_bytes)
    return model


def test_g_session_emits_measured_l4_record_with_benchmark_info(tmp_path: Path):
    """Acceptance gate G-session: real SDK types -> validated measured L4 record."""
    model = _write_fake_model(tmp_path, size_bytes=2 * 1024 * 1024)
    store = EvidenceStore(tmp_path / "evidence.jsonl")
    seen: list[dict[str, Any]] = []

    info = litert_lm.BenchmarkInfo(
        init_time_in_second=1.25,
        time_to_first_token_in_second=0.42,
        last_prefill_token_count=32,
        last_prefill_tokens_per_second=180.5,
        last_decode_token_count=64,
        last_decode_tokens_per_second=41.2,
    )

    cfg = LiteRTSessionConfig(
        model_path=model,
        backend=litert_lm.Backend.CPU(thread_count=4),
        max_output_tokens=64,
        warmup_runs=1,
        measured_runs=1,
        numerics=NumericsSpec(weight_dtype="w4", activation_dtype=ActivationDtype.FP16),
    )

    result = run_litert_session(
        cfg,
        store=store,
        engine_factory=lambda **kw: _FakeEngine(benchmark_info=info, seen_kwargs=seen, **kw),
    )

    rec = result.record
    assert result.timing_source == "benchmark_info"
    assert result.probe.layer is ProbeLayer.TARGET_EXECUTED
    assert result.probe.available is True

    # Provenance & L4 identity
    assert rec.layer == "L4"
    assert rec.scope == "serving_e2e"
    assert rec.provenance is EvidenceStatus.MEASURED
    assert rec.is_frontier_eligible is True
    assert rec.runtime_stack is not None
    assert rec.runtime_stack.runtime is EdgeRuntime.LITERT_LM
    assert rec.runtime_stack.litert_backend == "cpu"
    assert rec.runtime_stack.backend_config == {"thread_count": 4}
    assert rec.runtime_stack.is_exact_target is True

    # Native C++ BenchmarkInfo timings mapped without inventing quantiles
    assert rec.metrics.ttft_p50_ms == pytest.approx(420.0)
    assert rec.metrics.prefill_tok_s_per_gpu == pytest.approx(180.5)
    assert rec.metrics.tok_s_per_gpu == pytest.approx(41.2)
    assert rec.metrics.n_samples == 64
    assert rec.metrics.itl_p50_ms is None
    assert rec.metrics.itl_p95_ms is None

    # Startup and memory costs kept strictly separate
    assert rec.metrics.first_load_ms is not None and rec.metrics.first_load_ms >= 0
    assert rec.metrics.warm_load_ms is not None and rec.metrics.warm_load_ms >= 0
    assert rec.metrics.cold_start_ms == pytest.approx(
        rec.metrics.first_load_ms + rec.metrics.ttft_p50_ms
    )
    assert rec.metrics.artifact_size_mb == pytest.approx(2.0)
    assert rec.metrics.peak_ram_mb is not None and rec.metrics.peak_ram_mb > 0

    # Engine was asked for enable_benchmark=True
    assert seen[0]["enable_benchmark"] is True

    # EnvironmentState and probe layer recorded in config
    assert rec.config["probe_layer"] == "target_executed"
    assert rec.config["timing_source"] == "benchmark_info"
    assert rec.config["environment_state"]["os_name"] == result.environment.os_name

    # Round-trips through EvidenceStore JSONL
    reloaded = store.load_all()
    assert len(reloaded) == 1
    assert reloaded[0].id == rec.id
    assert reloaded[0].runtime_stack is not None
    assert reloaded[0].runtime_stack.identity == rec.runtime_stack.identity


def test_streaming_clocks_fallback_enforces_p95_sample_floor(tmp_path: Path):
    """Below MIN_SAMPLES_FOR_P95 -> no p95; at/above -> p95 emitted."""
    model = _write_fake_model(tmp_path, size_bytes=1024)

    short_cfg = LiteRTSessionConfig(
        model_path=model,
        backend=litert_lm.Backend.CPU(thread_count=2),
        warmup_runs=0,
        measured_runs=1,
        prefer_benchmark_info=True,
        kv_len_start=128,
    )
    short_res = run_litert_session(
        short_cfg,
        engine_factory=lambda **kw: _FakeEngine(
            fail_benchmark_info=True,
            stream_chunks=["a", "b", "c", "d", "e"],  # 4 decode deltas < 40
            **kw,
        ),
    )
    assert short_res.timing_source == "streaming_clocks"
    assert short_res.record.metrics.n_samples == 4
    assert short_res.record.metrics.itl_p50_ms is not None
    assert short_res.record.metrics.itl_p95_ms is None
    assert short_res.record.metrics.kv_len_start == 128

    long_chunks = ["t"] * (MIN_SAMPLES_FOR_P95 + 1)  # 40 decode deltas
    long_res = run_litert_session(
        short_cfg,
        engine_factory=lambda **kw: _FakeEngine(
            fail_benchmark_info=True,
            stream_chunks=long_chunks,
            **kw,
        ),
    )
    assert long_res.record.metrics.n_samples == MIN_SAMPLES_FOR_P95
    assert long_res.record.metrics.itl_p95_ms is not None


def test_different_backend_configs_produce_distinct_record_identities(tmp_path: Path):
    """CPU(thread_count=1) and CPU(thread_count=4) must not share an identity."""
    model = _write_fake_model(tmp_path, size_bytes=1024)
    info = litert_lm.BenchmarkInfo(0.5, 0.2, 16, 100.0, 32, 20.0)

    r1 = run_litert_session(
        LiteRTSessionConfig(
            model_path=model, backend=litert_lm.Backend.CPU(thread_count=1), warmup_runs=0
        ),
        engine_factory=lambda **kw: _FakeEngine(benchmark_info=info, **kw),
    )
    r4 = run_litert_session(
        LiteRTSessionConfig(
            model_path=model, backend=litert_lm.Backend.CPU(thread_count=4), warmup_runs=0
        ),
        engine_factory=lambda **kw: _FakeEngine(benchmark_info=info, **kw),
    )
    assert r1.record.runtime_stack is not None and r4.record.runtime_stack is not None
    assert r1.record.runtime_stack.identity != r4.record.runtime_stack.identity


def test_verify_target_backend_proves_layer2_execution(tmp_path: Path):
    model = _write_fake_model(tmp_path, size_bytes=1024)
    probe = verify_target_backend(
        model,
        litert_lm.Backend.GPU(gpu_decode_steps_per_sync=2),
        engine_factory=lambda **kw: _FakeEngine(**kw),
    )
    assert probe.available is True
    assert probe.layer is ProbeLayer.TARGET_EXECUTED
    assert probe.backend == "gpu"
    assert probe.reason is FailureReason.OK


def test_verify_target_backend_classifies_delegate_and_oom_failures(tmp_path: Path):
    model = _write_fake_model(tmp_path, size_bytes=1024)

    delegate_fail = verify_target_backend(
        model,
        litert_lm.Backend.GPU(),
        engine_factory=lambda **kw: _FakeEngine(
            fail_init=RuntimeError("Metal delegate failed to initialize"), **kw
        ),
    )
    assert delegate_fail.available is False
    assert delegate_fail.layer is ProbeLayer.TARGET_EXECUTED
    assert delegate_fail.reason is FailureReason.DELEGATE_INIT_FAILED

    oom_fail = verify_target_backend(
        model,
        litert_lm.Backend.CPU(),
        engine_factory=lambda **kw: _FakeEngine(
            fail_send=MemoryError("out of memory allocating KV cache"), **kw
        ),
    )
    assert oom_fail.available is False
    assert oom_fail.reason is FailureReason.OUT_OF_MEMORY


def test_ru_maxrss_unit_guard_darwin_vs_linux(monkeypatch: pytest.MonkeyPatch):
    """Darwin reports bytes; Linux reports KiB — a 1024x unit trap."""

    class _FakeRusage:
        ru_maxrss = 1024 * 1024  # 1 MiB on Darwin, 1 GiB on Linux

    monkeypatch.setattr(resource, "getrusage", lambda _: _FakeRusage())
    assert _process_peak_rss_mb("Darwin") == pytest.approx(1.0)
    assert _process_peak_rss_mb("Linux") == pytest.approx(1024.0)


def test_capture_environment_state_populates_host_facts():
    env = capture_environment_state()
    assert env.os_name
    assert env.machine
    assert env.cpu_count is None or env.cpu_count >= 1
    assert env.memory_total_mb is None or env.memory_total_mb > 0
    assert env.power_source in ("ac", "battery", None)


@pytest.mark.skipif(
    not os.environ.get("LITERT_LM_MODEL_PATH"),
    reason="set LITERT_LM_MODEL_PATH to run live LiteRT-LM engine integration test",
)
def test_live_litert_session_with_local_model(tmp_path: Path):
    model_path = Path(os.environ["LITERT_LM_MODEL_PATH"])
    store = EvidenceStore(tmp_path / "live.jsonl")
    result = run_litert_session(
        LiteRTSessionConfig(
            model_path=model_path,
            backend=litert_lm.Backend.CPU(thread_count=4),
            max_output_tokens=16,
            warmup_runs=0,
        ),
        store=store,
    )
    assert result.record.provenance is EvidenceStatus.MEASURED
    assert result.record.layer == "L4"
    assert len(store.load_all()) == 1
