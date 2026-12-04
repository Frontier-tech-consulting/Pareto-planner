"""LiteRT-LM session runner (Spec 03 S6): real clocks -> measured L4 records.

This module closes the two gaps left open by S1-S5:

1. **Layer 2 capability verification** (:func:`verify_target_backend`):
   ``probe_sdk_constructible`` only checks that the SDK accepts the backend
   arguments. Opening an ``Engine`` and executing a 1-token turn proves the
   driver and delegate actually initialised (:attr:`ProbeLayer.TARGET_EXECUTED`).
2. **Measured L4 evidence** (:func:`run_litert_session`):
   drives ``litert_lm.Engine`` / ``Conversation`` with ``enable_benchmark=True``,
   prefers native C++ ``BenchmarkInfo`` timings over Python chunk deltas, records
   thermal/power :class:`EnvironmentState`, keeps ``peak_ram_mb`` separate from
   ``artifact_size_mb``, and emits a validated ``EvidenceStatus.MEASURED`` L4
   :class:`EvidenceRecord`.

``engine_factory`` is injectable so the entire pipeline — timing selection,
unit conversion, ``RuntimeStack`` provenance, ``EnvironmentState`` capture, and
``EvidenceStore`` round-tripping — is tested offline without a 2.5 GB
``.litertlm`` bundle on disk.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import resource
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from paretoplanner.edge.capabilities import (
    LITERT_LM_AVAILABLE,
    BackendProbe,
    FailureReason,
    ProbeLayer,
    backend_name,
    litert_backend_classes,
    probe_sdk_constructible,
)
from paretoplanner.edge.metrics import (
    BYTES_PER_MIB,
    metrics_from_litert_benchmark_info,
    metrics_from_litert_session,
)
from paretoplanner.evidence import (
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    EvidenceStore,
    Metrics,
    RuntimeStack,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.evidence.stack import NumericsSpec, runtime_stack_for

if LITERT_LM_AVAILABLE:
    import litert_lm
else:  # pragma: no cover - exercised only in minimal installs
    litert_lm = None  # type: ignore[assignment]

TimingSource = Literal["benchmark_info", "streaming_clocks"]


class EnvironmentState(BaseModel):
    """Host thermal / power / memory snapshot at measurement time.

    Every sensor field is optional: ``None`` means unreadable on this host,
    never "nominal". An edge latency number measured while throttled or on
    battery is not interchangeable with a cool AC-powered run.
    """

    os_name: str
    os_version: str
    machine: str
    cpu_count: int | None = None
    thermal_state: str | None = None
    power_source: Literal["ac", "battery"] | None = None
    memory_total_mb: float | None = Field(default=None, ge=0)
    captured_at: float = Field(default_factory=time.time)


def _detect_power_source(system: str) -> Literal["ac", "battery"] | None:
    """Best-effort AC vs battery check. Never raises; returns None if unknown."""
    try:
        if system == "Darwin":
            out = subprocess.run(
                ["pmset", "-g", "batt"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            ).stdout
            if "AC Power" in out:
                return "ac"
            if "Battery Power" in out:
                return "battery"
        elif system == "Linux":
            supply_root = Path("/sys/class/power_supply")
            if supply_root.is_dir():
                for entry in supply_root.iterdir():
                    type_file = entry / "type"
                    online_file = entry / "online"
                    if (
                        type_file.is_file()
                        and type_file.read_text().strip() == "Mains"
                        and online_file.is_file()
                    ):
                        return "ac" if online_file.read_text().strip() == "1" else "battery"
    except Exception:  # pragma: no cover - host-specific OS utilities
        return None
    return None


def _detect_memory_total_mb() -> float | None:
    """Total physical RAM in MiB, via POSIX sysconf when available."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / BYTES_PER_MIB
    except (AttributeError, ValueError, OSError):  # pragma: no cover
        return None
    return None


def capture_environment_state() -> EnvironmentState:
    """Snapshot the host's OS, CPU count, memory and power state."""
    system = platform.system()
    return EnvironmentState(
        os_name=system,
        os_version=platform.release(),
        machine=platform.machine(),
        cpu_count=os.cpu_count(),
        thermal_state=None,
        power_source=_detect_power_source(system),
        memory_total_mb=_detect_memory_total_mb(),
    )


def _process_peak_rss_mb(system: str | None = None) -> float:
    """Process peak resident set size in MiB.

    Unit trap guarded explicitly: ``ru_maxrss`` is **bytes** on macOS (Darwin)
    and **KiB** on Linux. Treating KiB as bytes understates Linux memory 1024x;
    treating bytes as KiB overstates macOS memory 1024x.
    """
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    os_name = system or platform.system()
    if os_name == "Darwin":
        return float(raw) / BYTES_PER_MIB
    return float(raw) / 1024.0


def _default_host_device() -> DeviceInfo:
    """Infer a non-arch_ready ``DeviceInfo`` for the current host."""
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin" and machine in ("arm64", "aarch64"):
        vendor: Literal["nvidia", "amd", "cpu", "apple", "qualcomm"] = "apple"
    else:
        vendor = "cpu"
    mem_mb = _detect_memory_total_mb()
    return DeviceInfo(
        vendor=vendor,
        name=f"{system.lower()}-{machine}",
        vram_gb=round(mem_mb / 1024.0, 2) if mem_mb is not None else 0.0,
        status=EvidenceStatus.VENDOR_CLAIM,
    )


def _resolve_backend(backend: Any) -> Any:
    """Accept a live ``litert_lm.Backend`` instance, class, or string name.

    Always returns a live SDK backend instance so ``Backend.get_name()`` and
    dataclass config fields come from the installed package.
    """
    if isinstance(backend, str):
        if not LITERT_LM_AVAILABLE:
            raise RuntimeError("litert_lm is not installed")
        classes = litert_backend_classes()
        ctor = classes.get(backend.upper())
        if ctor is None:
            raise ValueError(
                f"unknown LiteRT backend {backend!r}; available: {sorted(classes)}"
            )
        return ctor()
    if isinstance(backend, type):
        return backend()
    return backend


def _classify_runtime_error(exc: Exception) -> FailureReason:
    """Map an engine/delegate exception onto our structured ``FailureReason``."""
    msg = str(exc).lower()
    if "supported only" in msg or "unsupported platform" in msg:
        return FailureReason.PLATFORM_UNSUPPORTED
    if "out of memory" in msg or "oom" in msg or isinstance(exc, MemoryError):
        return FailureReason.OUT_OF_MEMORY
    if "delegate" in msg or "metal" in msg or "vulkan" in msg or "opencl" in msg:
        return FailureReason.DELEGATE_INIT_FAILED
    if "unsupported op" in msg:
        return FailureReason.UNSUPPORTED_OP
    return FailureReason.RUNTIME_ERROR


def _pkg_version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def _extract_response_text(message: Any) -> str:
    """Pull display text out of a LiteRT-LM ``Message`` or string."""
    if message is None:
        return ""
    if isinstance(message, str):
        return message
    if isinstance(message, dict):
        content = message.get("content", "")
        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return str(content)
    content = getattr(message, "content", None)
    if content is None:
        return str(message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            text = getattr(item, "text", None)
            parts.append(text if text is not None else str(item))
        return "".join(parts)
    text = getattr(content, "text", None)
    return text if text is not None else str(content)


def verify_target_backend(
    model_path: str | Path,
    backend: Any,
    *,
    engine_factory: Callable[..., Any] | None = None,
    prompt: str = "Hi",
    max_output_tokens: int = 1,
    max_num_tokens: int | None = None,
) -> BackendProbe:
    """Layer 2 probe: open an engine and run a 1-token turn on ``backend``.

    Unlike :func:`probe_sdk_constructible`, a passing result here proves a
    driver and delegate actually initialised and executed on the target device
    (:attr:`ProbeLayer.TARGET_EXECUTED`).
    """
    if engine_factory is None and not LITERT_LM_AVAILABLE:
        name = backend if isinstance(backend, str) else getattr(backend, "__name__", str(backend))
        return BackendProbe(
            str(name).lower(),
            False,
            ProbeLayer.TARGET_EXECUTED,
            "litert_lm not installed",
            FailureReason.NOT_INSTALLED,
        )

    try:
        resolved = _resolve_backend(backend)
    except Exception as exc:
        name = backend if isinstance(backend, str) else type(backend).__name__
        return BackendProbe(
            name.lower(),
            False,
            ProbeLayer.SDK_CONSTRUCTIBLE,
            str(exc),
            _classify_runtime_error(exc),
        )

    canonical = backend_name(resolved) if LITERT_LM_AVAILABLE else type(resolved).__name__.lower()
    factory = engine_factory or litert_lm.Engine

    try:
        engine_kwargs: dict[str, Any] = {
            "model_path": str(model_path),
            "backend": resolved,
            "enable_benchmark": False,
        }
        if max_num_tokens is not None:
            engine_kwargs["max_num_tokens"] = max_num_tokens
        with (
            factory(**engine_kwargs) as engine,
            engine.create_conversation(max_output_tokens=max_output_tokens) as conv,
        ):
            conv.send_message(prompt, max_output_tokens=max_output_tokens)
    except Exception as exc:
        return BackendProbe(
            canonical,
            False,
            ProbeLayer.TARGET_EXECUTED,
            f"{type(exc).__name__}: {exc}",
            _classify_runtime_error(exc),
            type(resolved),
        )

    return BackendProbe(
        canonical,
        True,
        ProbeLayer.TARGET_EXECUTED,
        f"executed 1-turn probe with {repr(resolved)}",
        FailureReason.OK,
        type(resolved),
    )


class LiteRTSessionConfig(BaseModel):
    """Configuration for one measured LiteRT-LM session run."""

    model_config = {"arbitrary_types_allowed": True}

    model_path: Path
    #: A live ``litert_lm.Backend`` instance (e.g. ``Backend.CPU(thread_count=4)``),
    #: a backend class, or a backend name string (``"cpu"``, ``"gpu"``).
    backend: Any
    prompt: str = Field(default="Explain roofline analysis in two sentences.", min_length=1)
    max_output_tokens: int = Field(default=64, ge=1)
    max_num_tokens: int | None = Field(default=None, ge=1)
    cache_dir: Path | None = None
    warmup_runs: int = Field(default=1, ge=0)
    measured_runs: int = Field(default=1, ge=1)
    #: Prefer native C++ ``BenchmarkInfo`` over Python ``send_message_async`` deltas.
    prefer_benchmark_info: bool = True
    #: Starting KV cache length for decode quantile context (0 for fresh conversation).
    kv_len_start: int = Field(default=0, ge=0)
    model_name: str | None = None
    numerics: NumericsSpec = Field(default_factory=NumericsSpec)
    device: DeviceInfo | None = None
    spec_ref: str = "03-edge-sdk-layer"
    source: str = "litert-lm-session"


@dataclass(frozen=True)
class LiteRTSessionResult:
    """Output of a measured LiteRT-LM session run."""

    record: EvidenceRecord
    probe: BackendProbe
    environment: EnvironmentState
    raw_response: str
    timing_source: TimingSource


def _run_streaming_turn(
    conv: Any,
    prompt: str,
    *,
    max_output_tokens: int,
) -> tuple[str, float | None, list[float]]:
    """Time a turn via ``send_message_async`` chunk deltas (fallback path)."""
    t_start = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    step_deltas: list[float] = []
    chunks: list[str] = []

    for chunk in conv.send_message_async(prompt, max_output_tokens=max_output_tokens):
        now = time.perf_counter()
        chunks.append(_extract_response_text(chunk))
        if t_first is None:
            t_first = now - t_start
            t_prev = now
        else:
            assert t_prev is not None
            step_deltas.append(now - t_prev)
            t_prev = now

    return "".join(chunks), t_first, step_deltas


def _artifact_size_mb(model_path: Path) -> float | None:
    try:
        if model_path.is_file():
            return model_path.stat().st_size / BYTES_PER_MIB
    except OSError:  # pragma: no cover
        return None
    return None


def _build_stack(resolved_backend: Any, config: LiteRTSessionConfig) -> RuntimeStack:
    return runtime_stack_for(
        resolved_backend,
        litert_lm_version=_pkg_version("litert-lm-api"),
        numerics=config.numerics,
        is_exact_target=True,
    )


def run_litert_session(
    config: LiteRTSessionConfig,
    *,
    store: EvidenceStore | None = None,
    engine_factory: Callable[..., Any] | None = None,
) -> LiteRTSessionResult:
    """Execute a LiteRT-LM session and emit a measured L4 ``EvidenceRecord``.

    Lifecycle:
      1. Preflight check via ``probe_sdk_constructible`` (when using real SDK).
      2. Capture :class:`EnvironmentState` (OS, RAM, AC/battery).
      3. Open ``litert_lm.Engine(..., enable_benchmark=config.prefer_benchmark_info)``
         and time ``engine_init_s`` (``first_load_ms``).
      4. Run ``config.warmup_runs`` discarded turns; measure ``warm_load_ms`` on
         conversation creation.
      5. Run ``config.measured_runs`` turns. Prefer ``conv.get_benchmark_info()``
         mapped via :func:`metrics_from_litert_benchmark_info`; fall back to
         :func:`metrics_from_litert_session` only when ``BenchmarkInfo`` is
         unavailable or ``prefer_benchmark_info=False``.
      6. Emit a validated ``EvidenceStatus.MEASURED`` L4 :class:`EvidenceRecord`
         and optionally append it to ``store``.
    """
    if engine_factory is None and not LITERT_LM_AVAILABLE:
        raise RuntimeError(
            "litert_lm is not installed; install the [edge] extra to run sessions"
        )

    resolved_backend = _resolve_backend(config.backend)
    canonical = (
        backend_name(resolved_backend)
        if LITERT_LM_AVAILABLE
        else type(resolved_backend).__name__.lower()
    )

    # Layer 1 preflight only when running the real SDK without a mock factory.
    if engine_factory is None:
        preflight = probe_sdk_constructible(canonical)
        if not preflight.available:
            raise RuntimeError(
                f"backend {canonical!r} failed preflight ({preflight.reason.value}): "
                f"{preflight.detail}"
            )

    env_state = capture_environment_state()
    factory = engine_factory or litert_lm.Engine

    engine_kwargs: dict[str, Any] = {
        "model_path": str(config.model_path),
        "backend": resolved_backend,
        "enable_benchmark": config.prefer_benchmark_info,
    }
    if config.max_num_tokens is not None:
        engine_kwargs["max_num_tokens"] = config.max_num_tokens
    if config.cache_dir is not None:
        engine_kwargs["cache_dir"] = str(config.cache_dir)

    t_engine_start = time.perf_counter()
    with factory(**engine_kwargs) as engine:
        engine_init_s = time.perf_counter() - t_engine_start

        # Warmup turns: prime caches/JIT, discard latencies.
        for _ in range(config.warmup_runs):
            with engine.create_conversation(max_output_tokens=config.max_output_tokens) as conv:
                conv.send_message(config.prompt, max_output_tokens=config.max_output_tokens)

        # Measured turns: record the final conversation's benchmark info or clocks.
        timing_source: TimingSource = "benchmark_info"
        raw_response = ""
        bench_info: Any = None
        first_token_s: float | None = None
        all_decode_steps: list[float] = []
        warm_load_s: float | None = None
        prompt_tokens: int | None = None
        output_tokens: int | None = None

        for _ in range(config.measured_runs):
            t_conv_start = time.perf_counter()
            with engine.create_conversation(max_output_tokens=config.max_output_tokens) as conv:
                warm_load_s = time.perf_counter() - t_conv_start

                if config.prefer_benchmark_info:
                    reply = conv.send_message(
                        config.prompt, max_output_tokens=config.max_output_tokens
                    )
                    raw_response = _extract_response_text(reply)
                    try:
                        bench_info = conv.get_benchmark_info()
                    except Exception:
                        bench_info = None

                if bench_info is None:
                    timing_source = "streaming_clocks"
                    raw_response, turn_ttft, turn_steps = _run_streaming_turn(
                        conv, config.prompt, max_output_tokens=config.max_output_tokens
                    )
                    first_token_s = turn_ttft
                    all_decode_steps.extend(turn_steps)
                    output_tokens = (output_tokens or 0) + len(turn_steps) + (
                        1 if turn_ttft is not None else 0
                    )
                else:
                    timing_source = "benchmark_info"
                    prompt_tokens = getattr(bench_info, "last_prefill_token_count", None)
                    output_tokens = getattr(bench_info, "last_decode_token_count", None)

    peak_ram_mb = _process_peak_rss_mb()
    artifact_mb = _artifact_size_mb(config.model_path)

    if timing_source == "benchmark_info" and bench_info is not None:
        metrics: Metrics = metrics_from_litert_benchmark_info(
            bench_info,
            engine_init_s=engine_init_s,
            peak_ram_mb=peak_ram_mb,
        )
        metrics.kv_len_start = config.kv_len_start
    else:
        metrics = metrics_from_litert_session(
            prefill_s=first_token_s,
            first_token_s=first_token_s,
            decode_steps_s=all_decode_steps or None,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            peak_memory_mb=peak_ram_mb,
            kv_len_start=config.kv_len_start,
        )
        metrics.first_load_ms = engine_init_s * 1000.0

    # Keep warm_load_ms, cold_start_ms and artifact_size_mb strictly distinct.
    if warm_load_s is not None and config.warmup_runs > 0:
        metrics.warm_load_ms = warm_load_s * 1000.0
    if metrics.first_load_ms is not None and metrics.ttft_p50_ms is not None:
        metrics.cold_start_ms = metrics.first_load_ms + metrics.ttft_p50_ms
    metrics.artifact_size_mb = artifact_mb

    stack = _build_stack(resolved_backend, config)
    device = config.device or _default_host_device()

    total_tokens = (prompt_tokens or 0) + (output_tokens or 0)
    decode_ratio = (output_tokens / total_tokens) if (output_tokens and total_tokens > 0) else 0.0
    seq_lens = [t for t in (prompt_tokens, output_tokens) if t is not None]

    probe = BackendProbe(
        canonical,
        True,
        ProbeLayer.TARGET_EXECUTED,
        f"executed measured session with {repr(resolved_backend)}",
        FailureReason.OK,
        type(resolved_backend),
    )

    record = EvidenceRecord(
        spec_ref=config.spec_ref,
        layer="L4",
        scope="serving_e2e",
        provenance=EvidenceStatus.MEASURED,
        source=config.source,
        device=device,
        runtime_stack=stack,
        software=SoftwareInfo(
            versions={
                "python": platform.python_version(),
                **({"litert-lm-api": stack.litert_lm_version} if stack.litert_lm_version else {}),
                "platform": sys.platform,
            }
        ),
        workload=WorkloadFingerprint(
            profile="single",
            model=config.model_name or config.model_path.stem,
            seq_lens=seq_lens,
            batch=1,
            decode_ratio=decode_ratio,
        ),
        config={
            "prompt_chars": len(config.prompt),
            "max_output_tokens": config.max_output_tokens,
            "warmup_runs": config.warmup_runs,
            "measured_runs": config.measured_runs,
            "timing_source": timing_source,
            "probe_layer": probe.layer.value,
            "environment_state": env_state.model_dump(),
        },
        metrics=metrics,
        verdict=Verdict(
            gate="pass",
            notes=f"LiteRT-LM {canonical} measured via {timing_source}",
        ),
    )

    if store is not None:
        store.append(record)

    return LiteRTSessionResult(
        record=record,
        probe=probe,
        environment=env_state,
        raw_response=raw_response,
        timing_source=timing_source,
    )


__all__ = [
    "EnvironmentState",
    "LiteRTSessionConfig",
    "LiteRTSessionResult",
    "TimingSource",
    "capture_environment_state",
    "run_litert_session",
    "verify_target_backend",
]
