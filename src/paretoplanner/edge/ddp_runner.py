"""Google Cloud Developer Device Platform (DDP) edge runner (Spec 03 / Spec 13 §2a fallback).

Wraps ``gcloud alpha device-run`` to execute full-loop on-device benchmarks (native C++
``llama-bench`` or ``litert-lm`` Android harnesses) on Google-hosted physical devices such as
``e1q`` (Samsung Galaxy S24), without needing a physical phone on the desk.

Why DDP instead of Firebase Test Lab:
    Firebase Test Lab is deprecated and shuts down on 2027-09-30. DDP is its official Google
    Cloud replacement, adding first-class Android C++ binary execution, 3-hour shard limits, and
    real-time device availability while matching Test Lab pricing through 2027-04-30.

Design & invariants:
    * **SOLID / Dependency Inversion:** shell execution is abstracted behind
      :class:`CommandRunner`, so every parser, budget guard, and record-mapping path is tested
      offline without spawning ``gcloud``.
    * **Measured or labelled:** benchmark output yields ``EvidenceStatus.MEASURED`` L4 records;
      rate/cost estimates are explicitly documented as ``vendor_claim`` guards, never measurements.
    * **Units at the boundary:** raw microseconds and bytes from device runners are converted to
      ``_ms`` and ``_mb`` here before touching :class:`~paretoplanner.evidence.metrics.Metrics`.
    * **Statistical honesty:** ``p95`` quantiles are suppressed when ``n_samples < 40``
      (:data:`~paretoplanner.evidence.metrics.MIN_SAMPLES_FOR_P95`).
    * **Fail closed:** missing API enablement (``SERVICE_DISABLED``), budget overruns, or parse
      failures raise :class:`DdpError` with a machine-readable ``reason``.
"""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from paretoplanner.edge.capabilities import EdgeRuntime
from paretoplanner.edge.metrics import bytes_to_mb, us_to_ms
from paretoplanner.evidence import (
    CloudOpexCost,
    Cost,
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    EvidenceStore,
    Quality,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.evidence.metrics import MIN_SAMPLES_FOR_P95, Metrics
from paretoplanner.evidence.stack import DeviceKind, NumericsSpec, RuntimeStack

#: Approximate physical Android device rate on DDP/Test Lab (USD/min, vendor_claim 2026-12).
DDP_PHYSICAL_USD_PER_MIN = 0.085
#: Maximum single-session duration allowed by DDP (3 hours, in seconds).
DDP_MAX_TIMEOUT_S = 10_800
#: Minimum timeout to allow device provisioning + benchmark startup (in seconds).
DDP_MIN_TIMEOUT_S = 30


class DdpError(RuntimeError):
    """Named fail-closed error raised by the Google Cloud DDP runner.

    Attributes:
        reason: Stable machine-readable failure code (for example ``"ddp_api_disabled"`` or
            ``"ddp_budget_exceeded"``).
    """

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {message}")


@dataclass(frozen=True)
class CommandOutput:
    """Result returned by a :class:`CommandRunner` invocation."""

    returncode: int
    stdout: str
    stderr: str


class CommandRunner(Protocol):
    """Subprocess execution protocol for dependency injection (SOLID DIP)."""

    def run(self, argv: Sequence[str], *, timeout_s: int) -> CommandOutput:
        """Execute ``argv`` with a hard timeout in seconds and return captured output."""
        ...


class SubprocessCommandRunner:
    """Default :class:`CommandRunner` backed by :func:`subprocess.run`."""

    def run(self, argv: Sequence[str], *, timeout_s: int) -> CommandOutput:
        """Execute ``argv`` via ``subprocess.run`` without shell interpolation."""
        proc = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return CommandOutput(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )


class DdpDeviceSpec(BaseModel):
    """Target physical or virtual device in Google Cloud DDP's catalog.

    Attributes:
        model_id: DDP / Android device catalog identifier (for example ``"e1q"`` for Galaxy S24).
        os_version: Android API level string (for example ``"34"`` or ``"36"``).
        device_name: Human-readable SKU name recorded on :class:`DeviceInfo`.
        vendor: Hardware silicon vendor literal.
        device_kind: Trust classification (``GENERAL`` for exact physical SKU).
        is_exact_target: ``True`` only when ``device_kind is DeviceKind.GENERAL``.
    """

    model_config = ConfigDict(frozen=True)

    model_id: str = Field(default="e1q", min_length=1)
    os_version: str = Field(default="34", min_length=1)
    device_name: str = Field(default="Samsung Galaxy S24", min_length=1)
    vendor: Literal["qualcomm", "generic", "cpu"] = "qualcomm"
    device_kind: DeviceKind = DeviceKind.GENERAL
    is_exact_target: bool = True

    @model_validator(mode="after")
    def _validate_exact_target(self) -> DdpDeviceSpec:
        if (
            self.device_kind in (DeviceKind.PROXY, DeviceKind.SIMILAR, DeviceKind.FAMILY)
            and self.is_exact_target
        ):
            raise ValueError(
                f"device_kind={self.device_kind.value} cannot claim is_exact_target=True"
            )
        return self


class DdpEdgeConfig(BaseModel):
    """Validated configuration for a Google Cloud DDP on-device LLM benchmark run.

    Attributes:
        project_id: GCP project ID with billing and ``devicerun.googleapis.com`` enabled.
        gcs_bucket_uri: ``gs://`` results bucket URI used by ``gcloud alpha device-run``.
        device: Target DDP device specification (default: physical Samsung Galaxy S24 ``e1q``).
        runtime: On-device edge runtime executing the benchmark (``litert-lm`` or ``llamacpp``).
        litert_backend: Required when ``runtime == EdgeRuntime.LITERT_LM`` (``cpu | gpu | npu``).
        model_name: Logical model identifier recorded on the :class:`WorkloadFingerprint`.
        artifact_path: Local path or GCS URI of the Android APK/binary under test.
        test_apk_path: Optional instrumentation test APK path (omitted for native C++ binary mode).
        prompt_tokens: Prompt length exercised during the benchmark (tokens, ``>= 1``).
        output_tokens: Generated decode length exercised during the benchmark (tokens, ``>= 1``).
        timeout_s: Hard session timeout in seconds (``[30, 10800]``).
        max_budget_usd: Fail-closed upper bound on estimated single-run spend (USD).
        numerics: Explicit structural precision recipe (:class:`NumericsSpec`).
        quality: Optional measured quality retention (:class:`Quality`).
        spec_ref: Spec identifier carried onto emitted :class:`EvidenceRecord`s.
        source: Evidence source prefix.
    """

    model_config = ConfigDict(frozen=True)

    project_id: str = Field(min_length=1)
    gcs_bucket_uri: str = Field(min_length=6)
    device: DdpDeviceSpec = Field(default_factory=DdpDeviceSpec)
    runtime: EdgeRuntime = EdgeRuntime.LLAMACPP
    litert_backend: Literal["cpu", "gpu", "npu"] | None = None
    model_name: str = Field(default="LiquidAI/LFM2.5-1.2B-Instruct", min_length=1)
    artifact_path: str = Field(min_length=1)
    test_apk_path: str | None = None
    prompt_tokens: int = Field(default=256, ge=1)
    output_tokens: int = Field(default=64, ge=1)
    timeout_s: int = Field(default=600, ge=DDP_MIN_TIMEOUT_S, le=DDP_MAX_TIMEOUT_S)
    max_budget_usd: float = Field(default=2.00, gt=0.0)
    numerics: NumericsSpec = Field(default_factory=NumericsSpec)
    quality: Quality | None = None
    spec_ref: str = Field(default="03-edge-sdk-layer", min_length=1)
    source: str = Field(default="gcp-ddp-device-run", min_length=1)

    @field_validator("gcs_bucket_uri")
    @classmethod
    def _must_be_gs_uri(cls, value: str) -> str:
        if not value.startswith("gs://") or len(value) <= 5:
            raise ValueError(f"gcs_bucket_uri must be a valid gs:// bucket URI, got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_runtime(self) -> DdpEdgeConfig:
        if self.runtime is EdgeRuntime.QAI_HUB:
            raise ValueError("DDP runs on-device binaries/APKs; use qai_hub_runner for qai-hub")
        if self.runtime is EdgeRuntime.LITERT_LM and self.litert_backend is None:
            raise ValueError("runtime=litert-lm requires an explicit litert_backend (cpu|gpu|npu)")
        return self


class DdpParsedMetrics(BaseModel):
    """Structured benchmark output parsed from a DDP session log or JSON artifact.

    All latency fields are in milliseconds (``_ms``), memory in megabytes (``_mb``), and rates
    in tokens/sec (``_tok_s``). ``None`` means not measured, never zero.
    """

    model_config = ConfigDict(frozen=True)

    ttft_p50_ms: float | None = Field(default=None, ge=0.0)
    ttft_p95_ms: float | None = Field(default=None, ge=0.0)
    itl_p50_ms: float | None = Field(default=None, ge=0.0)
    itl_p95_ms: float | None = Field(default=None, ge=0.0)
    prefill_tok_s: float | None = Field(default=None, ge=0.0)
    decode_tok_s: float | None = Field(default=None, ge=0.0)
    peak_ram_mb: float | None = Field(default=None, ge=0.0)
    n_samples: int | None = Field(default=None, ge=1)
    kv_len_start: int | None = Field(default=None, ge=0)


class DdpEdgeResult(BaseModel):
    """Structured outcome of a Google Cloud DDP edge benchmark run."""

    model_config = ConfigDict(frozen=True)

    session_id: str
    device_model_id: str
    estimated_cost_usd: float = Field(ge=0.0)
    record: EvidenceRecord
    parsed_metrics: DdpParsedMetrics
    raw_command: tuple[str, ...]


def estimated_ddp_cost_usd(
    timeout_s: int,
    *,
    usd_per_minute: float = DDP_PHYSICAL_USD_PER_MIN,
) -> float:
    """Upper-bound spend guard (USD) for one DDP physical-device session.

    Uses ``vendor_claim`` physical-device pricing (~$5/hr = $0.085/min). This is a budget guard,
    not an invoice measurement.

    Args:
        timeout_s: Maximum session duration, in seconds (``>= 1``).
        usd_per_minute: Per-minute device rate in USD (``>= 0``).

    Returns:
        Upper-bound cost estimate in USD, rounded to 4 decimal places.

    Raises:
        ValueError: If ``timeout_s < 1`` or ``usd_per_minute < 0``.
    """
    if timeout_s < 1:
        raise ValueError(f"timeout_s must be >= 1, got {timeout_s!r}")
    if usd_per_minute < 0:
        raise ValueError(f"usd_per_minute must be >= 0, got {usd_per_minute!r}")
    return round((timeout_s / 60.0) * usd_per_minute, 4)


def build_ddp_submit_command(
    config: DdpEdgeConfig,
    *,
    account: str | None = None,
) -> tuple[str, ...]:
    """Build the ``gcloud alpha device-run sessions submit`` argv tuple for ``config``.

    Args:
        config: Validated DDP benchmark configuration.
        account: Optional ``gcloud`` account email to pass via ``--account``.

    Returns:
        Argument tuple suitable for :meth:`CommandRunner.run` (never shell-joined).
    """
    device_spec = f"model={config.device.model_id},version={config.device.os_version}"
    cmd: list[str] = [
        "gcloud",
        "alpha",
        "device-run",
        "sessions",
        "submit",
        "instrumentation",
        f"--project={config.project_id}",
        f"--device={device_spec}",
        f"--results-bucket={config.gcs_bucket_uri.removeprefix('gs://')}",
        f"--timeout={config.timeout_s}s",
        "--format=json",
    ]
    if account:
        cmd.append(f"--account={account}")
    if config.test_apk_path:
        cmd.append(f"--apps={config.artifact_path},{config.test_apk_path}")
    else:
        cmd.append(f"--apps={config.artifact_path}")
    return tuple(cmd)


def parse_ddp_benchmark_output(raw_stdout: str) -> DdpParsedMetrics:
    """Parse JSON metrics emitted by an on-device ``litert-lm`` or ``llama-bench`` harness.

    Converts microsecond fields (``ttft_p50_us``, ``itl_p50_us``, etc.) to milliseconds and byte
    fields (``peak_ram_bytes``) to megabytes at this adapter boundary. Suppresses ``p95`` tails
    when ``n_samples < MIN_SAMPLES_FOR_P95`` (40) so small sample maxima are never misreported as
    statistically valid tails.

    Args:
        raw_stdout: JSON payload (or stdout whose last JSON object line holds the metrics).

    Returns:
        Validated :class:`DdpParsedMetrics`.

    Raises:
        DdpError: With ``reason="ddp_parse_error"`` when no valid JSON metrics payload is found or
            none of the latency/throughput fields are populated.
    """
    data: dict[str, Any] | None = None
    stripped = raw_stdout.strip()
    if stripped:
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                data = parsed
        except json.JSONDecodeError:
            for line in reversed(stripped.splitlines()):
                candidate = line.strip()
                if not candidate.startswith("{"):
                    continue
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        data = parsed
                        break
                except json.JSONDecodeError:
                    continue

    if data is None:
        raise DdpError("ddp_parse_error", "DDP output did not contain a JSON metrics object")

    def _opt_ms(ms_key: str, us_key: str) -> float | None:
        if data.get(ms_key) is not None:
            return float(data[ms_key])
        if data.get(us_key) is not None:
            return us_to_ms(float(data[us_key]))
        return None

    n_samples = int(data["n_samples"]) if data.get("n_samples") is not None else None
    allow_p95 = n_samples is not None and n_samples >= MIN_SAMPLES_FOR_P95

    ttft_p50_ms = _opt_ms("ttft_p50_ms", "ttft_p50_us")
    ttft_p95_ms = _opt_ms("ttft_p95_ms", "ttft_p95_us") if allow_p95 else None
    itl_p50_ms = _opt_ms("itl_p50_ms", "itl_p50_us")
    itl_p95_ms = _opt_ms("itl_p95_ms", "itl_p95_us") if allow_p95 else None
    prefill_tok_s = float(data["prefill_tok_s"]) if data.get("prefill_tok_s") is not None else None
    decode_tok_s = float(data["decode_tok_s"]) if data.get("decode_tok_s") is not None else None

    if data.get("peak_ram_mb") is not None:
        peak_ram_mb: float | None = float(data["peak_ram_mb"])
    elif data.get("peak_ram_bytes") is not None:
        peak_ram_mb = bytes_to_mb(int(data["peak_ram_bytes"]))
    else:
        peak_ram_mb = None

    kv_len_start = int(data["kv_len_start"]) if data.get("kv_len_start") is not None else None

    if all(v is None for v in (ttft_p50_ms, itl_p50_ms, prefill_tok_s, decode_tok_s)):
        raise DdpError(
            "ddp_parse_error",
            "JSON payload contained no latency or throughput measurement fields",
        )

    return DdpParsedMetrics(
        ttft_p50_ms=ttft_p50_ms,
        ttft_p95_ms=ttft_p95_ms,
        itl_p50_ms=itl_p50_ms,
        itl_p95_ms=itl_p95_ms,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
        peak_ram_mb=peak_ram_mb,
        n_samples=n_samples,
        kv_len_start=kv_len_start,
    )


def metrics_from_ddp(parsed: DdpParsedMetrics) -> Metrics:
    """Convert :class:`DdpParsedMetrics` into a canonical :class:`Metrics` block."""
    return Metrics(
        ttft_p50_ms=parsed.ttft_p50_ms,
        ttft_p95_ms=parsed.ttft_p95_ms,
        itl_p50_ms=parsed.itl_p50_ms,
        itl_p95_ms=parsed.itl_p95_ms,
        prefill_tok_s_per_gpu=parsed.prefill_tok_s,
        tok_s_per_gpu=parsed.decode_tok_s,
        peak_ram_mb=parsed.peak_ram_mb,
        n_samples=parsed.n_samples,
        kv_len_start=parsed.kv_len_start,
    )


def _classify_gcloud_failure(stderr: str, stdout: str) -> DdpError:
    combined = f"{stderr}\n{stdout}"
    lower = combined.lower()
    if "service_disabled" in lower or "has not been used in project" in lower:
        return DdpError("ddp_api_disabled", combined.strip())
    if "not found" in lower or "unavailable" in lower or "unsupported device" in lower:
        return DdpError("ddp_device_unavailable", combined.strip())
    return DdpError("ddp_session_failed", combined.strip() or "gcloud device-run exited non-zero")


def run_ddp_edge_bench(
    config: DdpEdgeConfig,
    *,
    runner: CommandRunner | None = None,
    store: EvidenceStore | None = None,
    account: str | None = None,
) -> DdpEdgeResult:
    """Execute an on-device benchmark via Google Cloud DDP and record ``MEASURED`` evidence.

    Args:
        config: Validated DDP device and workload configuration.
        runner: Optional :class:`CommandRunner` for dependency injection (defaults to subprocess).
        store: Optional :class:`EvidenceStore` to append the validated record into.
        account: Optional ``gcloud`` account email.

    Returns:
        :class:`DdpEdgeResult` containing the session id, cost estimate, parsed metrics, and
        ``EvidenceStatus.MEASURED`` :class:`EvidenceRecord`.

    Raises:
        DdpError: On ``ddp_budget_exceeded``, ``ddp_api_disabled``, ``ddp_device_unavailable``,
            ``ddp_session_failed``, or ``ddp_parse_error``.
    """
    est_cost = estimated_ddp_cost_usd(config.timeout_s)
    if est_cost > config.max_budget_usd:
        raise DdpError(
            "ddp_budget_exceeded",
            f"estimated cost ${est_cost:.4f} exceeds max_budget_usd=${config.max_budget_usd:.4f}",
        )

    cmd = build_ddp_submit_command(config, account=account)
    exec_runner = runner or SubprocessCommandRunner()
    output = exec_runner.run(cmd, timeout_s=config.timeout_s + 60)
    if output.returncode != 0:
        raise _classify_gcloud_failure(output.stderr, output.stdout)

    try:
        session_meta = json.loads(output.stdout)
    except json.JSONDecodeError as exc:
        raise DdpError("ddp_parse_error", f"invalid gcloud JSON output: {exc}") from exc

    if not isinstance(session_meta, dict):
        raise DdpError("ddp_parse_error", "expected JSON object from gcloud alpha device-run")

    session_id = str(session_meta.get("session_id") or session_meta.get("name") or "")
    if not session_id:
        raise DdpError("ddp_parse_error", "gcloud response missing 'session_id' / 'name'")

    metrics_payload = session_meta.get("metrics")
    raw_metrics = (
        json.dumps(metrics_payload) if isinstance(metrics_payload, dict) else output.stdout
    )
    parsed = parse_ddp_benchmark_output(raw_metrics)
    metrics = metrics_from_ddp(parsed)

    stack = RuntimeStack(
        runtime=config.runtime,
        litert_backend=config.litert_backend if config.runtime is EdgeRuntime.LITERT_LM else None,
        device_kind=config.device.device_kind,
        is_exact_target=config.device.is_exact_target,
        numerics=config.numerics,
        notes=f"ddp:{config.device.model_id}:android-{config.device.os_version}",
    )

    edge_cost = Cost(
        model="cloud_opex",
        cloud_opex=CloudOpexCost(
            usd_per_hour=0.0,
            usd_per_1m_tokens=0.0,
            price_table_version="on-device-zero-marginal-opex",
        ),
    )

    record = EvidenceRecord(
        spec_ref=config.spec_ref,
        layer="L4",
        scope="serving_e2e",
        provenance=EvidenceStatus.MEASURED,
        source=f"{config.source}:{session_id}",
        device=DeviceInfo(
            vendor=config.device.vendor,
            name=config.device.device_name,
            status=EvidenceStatus.VENDOR_CLAIM,
        ),
        runtime_stack=stack,
        software=SoftwareInfo(
            versions={
                "python": platform.python_version(),
                "edge_runtime": config.runtime.value,
                "android_api": config.device.os_version,
            }
        ),
        workload=WorkloadFingerprint(
            profile="single",
            model=config.model_name,
            seq_lens=[config.prompt_tokens, config.output_tokens],
            batch=1,
        ),
        config={
            "ddp_session_id": session_id,
            "ddp_model_id": config.device.model_id,
            "os_version": config.device.os_version,
            "estimated_run_usd": est_cost,
        },
        metrics=metrics,
        quality=config.quality,
        cost=edge_cost,
        verdict=Verdict(
            gate="pass",
            notes=(
                f"DDP {config.device.device_name} ({config.runtime.value}): "
                f"ttft_p50_ms={metrics.ttft_p50_ms}, itl_p50_ms={metrics.itl_p50_ms}, "
                f"decode_tok_s={metrics.tok_s_per_gpu}"
            ),
        ),
    )

    if store is not None:
        store.append(record)

    return DdpEdgeResult(
        session_id=session_id,
        device_model_id=config.device.model_id,
        estimated_cost_usd=est_cost,
        record=record,
        parsed_metrics=parsed,
        raw_command=cmd,
    )


__all__ = [
    "DDP_MAX_TIMEOUT_S",
    "DDP_MIN_TIMEOUT_S",
    "DDP_PHYSICAL_USD_PER_MIN",
    "CommandOutput",
    "CommandRunner",
    "DdpDeviceSpec",
    "DdpEdgeConfig",
    "DdpEdgeResult",
    "DdpError",
    "DdpParsedMetrics",
    "SubprocessCommandRunner",
    "build_ddp_submit_command",
    "estimated_ddp_cost_usd",
    "metrics_from_ddp",
    "parse_ddp_benchmark_output",
    "run_ddp_edge_bench",
]
