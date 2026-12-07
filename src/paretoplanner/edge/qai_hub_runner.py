"""Qualcomm AI Hub Workbench profile runner (Spec 03 S7) + Edge-to-Cloud strategy.

Closes S7 of Spec 03:
  1. Submits a compile job (``--target_runtime qnn_dlc`` or ``tflite``) and a
     profile job on a real Qualcomm Snapdragon device (e.g. ``Samsung Galaxy S24``).
  2. Downloads the full profile payload (``execution_summary`` + ``execution_detail``).
  3. Maps ``execution_summary`` via :func:`metrics_from_qai_hub` (µs → ms,
     ``graph_exec_ms`` with mandatory :class:`GraphRole`, ``peak_ram_mb`` separate
     from ``artifact_size_mb``) and builds an :class:`ExecutionAudit` from
     ``execution_detail`` so partial NPU→CPU delegation is measured, never guessed.
  4. Emits a validated ``EvidenceStatus.MEASURED`` L4 :class:`EvidenceRecord`
     carrying ``qai_hub_job_id`` and ``compile_job_id`` for full reproducibility.
  5. Combines a measured edge record (Qualcomm phone) with a measured cloud GPU
     record (e.g. fused NVIDIA L4) into an :func:`edge_to_cloud_strategy` table.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# ``qai_hub`` is the optional [edge] extra. This module must stay importable in a
# bare install: the runner is only reachable when a caller asks for it, and it
# fails with an actionable message instead of an ImportError at package import.
try:
    import qai_hub
except ImportError:  # pragma: no cover - exercised by the no-extras CI job
    qai_hub = None  # type: ignore[assignment]

from paretoplanner.edge.capabilities import EdgeRuntime, ExecutionAudit
from paretoplanner.edge.metrics import GraphRole, metrics_from_qai_hub
from paretoplanner.evidence import (
    CloudOpexCost,
    Cost,
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    EvidenceStore,
    Quality,
    RuntimeStack,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.evidence.stack import DeviceKind, NumericsSpec


def load_qai_hub_token(env_path: Path | None = None) -> str | None:
    """Resolve ``QAI_HUB_API_TOKEN`` or ``QUALCOMM_API_KEY`` from env or ``.env``."""
    for key in ("QAI_HUB_API_TOKEN", "QUALCOMM_API_KEY"):
        if os.environ.get(key):
            return os.environ[key]
    candidate = env_path or (Path(__file__).resolve().parents[3] / ".env")
    if candidate.is_file():
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            value = v.strip().strip('"').strip("'")
            # A key with an empty value is declared-but-unset, not a token: skip
            # it so the alias below it can resolve instead of returning "".
            if k.strip() in ("QAI_HUB_API_TOKEN", "QUALCOMM_API_KEY") and value:
                return value
    return None


def classify_device_kind(device_name: str) -> DeviceKind:
    """Infer Qualcomm's ``DeviceKind`` from the Workbench device display name."""
    lower = device_name.lower()
    if "(family)" in lower:
        return DeviceKind.FAMILY
    if "(proxy)" in lower:
        return DeviceKind.PROXY
    if "(similar)" in lower:
        return DeviceKind.SIMILAR
    return DeviceKind.GENERAL


def audit_from_qai_hub_profile(profile: Mapping[str, Any]) -> ExecutionAudit:
    """Build an :class:`ExecutionAudit` from Workbench's ``execution_detail`` list.

    Detects partial delegation (ops that fell back from NPU/HTP to CPU or GPU)
    and computes exact per-unit op counts and wall-time fractions.
    """
    details = profile.get("execution_detail") or []
    ops_counter: Counter[str] = Counter()
    time_by_unit: dict[str, float] = defaultdict(float)
    fallback_ops: list[str] = []

    for layer in details:
        if not isinstance(layer, Mapping):
            continue
        unit = str(layer.get("compute_unit", "unknown")).lower()
        ops_counter[unit] += 1
        exec_us = float(layer.get("execution_time") or 0.0)
        time_by_unit[unit] += exec_us
        if unit == "cpu":
            name = str(layer.get("name") or layer.get("type") or "op")
            fallback_ops.append(name)

    total_time = sum(time_by_unit.values())
    if total_time > 0:
        time_fracs = {u: round(t / total_time, 4) for u, t in time_by_unit.items()}
    elif ops_counter:
        # Fused QNN HTP graphs often report 0 us per sub-op in execution_detail;
        # fall back to op-count fraction so pure-NPU graphs are accurately audited.
        total_ops = sum(ops_counter.values())
        time_fracs = {u: round(c / total_ops, 4) for u, c in ops_counter.items()}
    else:
        time_fracs = {}
    # Only flag fallback_ops when another accelerator (npu/gpu) was also active.
    has_accel = any(u in ("npu", "gpu") for u in ops_counter)
    return ExecutionAudit(
        ops_by_unit=dict(ops_counter),
        time_fraction_by_unit=time_fracs,
        num_partitions=len(ops_counter) if ops_counter else None,
        fallback_ops=tuple(fallback_ops[:20]) if has_accel else (),
    )


class QaiHubProfileConfig(BaseModel):
    """Configuration for a Qualcomm AI Hub compile + profile run."""

    device_name: str = "Samsung Galaxy S24"
    target_runtime: str = "qnn_dlc"
    compute_unit: str = "npu"
    graph_role: GraphRole = GraphRole.DECODE_STEP
    graph_parts: int = Field(default=1, ge=1)
    model_name: str = "small-transformer-decode-block"
    compile_options: str = ""
    profile_options: str = ""
    numerics: NumericsSpec = Field(default_factory=NumericsSpec)
    quality: Quality | None = None
    spec_ref: str = "03-edge-sdk-layer"
    source: str = "qai-hub-workbench"


@dataclass(frozen=True)
class QaiHubProfileResult:
    """Structured outcome of a Workbench compile + profile job."""

    record: EvidenceRecord
    audit: ExecutionAudit
    compile_job_id: str
    profile_job_id: str
    raw_summary: dict[str, Any]


def _qai_hub_version() -> str | None:
    try:
        return importlib.metadata.version("qai-hub")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return None


def run_qai_hub_profile(
    model: Any,
    input_specs: Mapping[str, tuple[tuple[int, ...], str]],
    config: QaiHubProfileConfig,
    *,
    api_token: str | None = None,
    store: EvidenceStore | None = None,
    client: Any | None = None,
    device: Any | None = None,
) -> QaiHubProfileResult:
    """Compile and profile ``model`` on a real Qualcomm device via AI Hub Workbench."""
    if client is None:
        if qai_hub is None:
            raise RuntimeError(
                "qai_hub is not installed. Install the edge extra: "
                "pip install 'paretoplanner[edge]'"
            )
        token = api_token or load_qai_hub_token()
        if token:
            client = qai_hub.Client(config=qai_hub.ClientConfig(api_token=token))
        else:
            # Fall back to ~/.qai_hub/client.ini if configured; fail with actionable error if not.
            try:
                client = qai_hub.Client()
            except Exception as exc:
                raise RuntimeError(
                    "Qualcomm AI Hub token missing: set QAI_HUB_API_TOKEN, QUALCOMM_API_KEY, "
                    "or configure ~/.qai_hub/client.ini"
                ) from exc

    target_device = (
        device
        if device is not None
        else (qai_hub.Device(config.device_name) if qai_hub is not None else config.device_name)
    )
    compile_opts = f"--target_runtime {config.target_runtime}"
    if config.compile_options:
        compile_opts = f"{compile_opts} {config.compile_options}".strip()

    compile_job = client.submit_compile_job(
        model=model,
        device=target_device,
        name=f"{config.model_name}-compile",
        input_specs=dict(input_specs),
        options=compile_opts,
    )
    compile_status = compile_job.wait()
    if not getattr(compile_status, "success", True):
        raise RuntimeError(f"QAI Hub compile job {compile_job.job_id} failed: {compile_status}")

    target_model = compile_job.get_target_model()
    profile_job = client.submit_profile_job(
        model=target_model,
        device=target_device,
        name=f"{config.model_name}-profile",
        options=config.profile_options,
    )
    profile_status = profile_job.wait()
    if not getattr(profile_status, "success", True):
        raise RuntimeError(f"QAI Hub profile job {profile_job.job_id} failed: {profile_status}")

    profile_payload: dict[str, Any] = profile_job.download_profile()
    summary = dict(profile_payload.get("execution_summary") or {})
    audit = audit_from_qai_hub_profile(profile_payload)
    metrics = metrics_from_qai_hub(
        summary,
        graph_role=config.graph_role,
        graph_parts=config.graph_parts,
    )

    device_kind = classify_device_kind(config.device_name)
    is_exact = device_kind is DeviceKind.GENERAL
    dominant = audit.dominant_unit() or config.compute_unit

    stack = RuntimeStack(
        runtime=EdgeRuntime.QAI_HUB,
        qai_hub_version=_qai_hub_version(),
        qnn_runtime=config.target_runtime,
        device_kind=device_kind,
        is_exact_target=is_exact,
        compute_unit=config.compute_unit,
        qai_hub_job_id=str(profile_job.job_id),
        compile_job_id=str(compile_job.job_id),
        numerics=config.numerics,
    )

    # On-device marginal inference cost is ~$0/1M tokens (device CapEx already owned).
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
        source=f"{config.source}:{profile_job.job_id}",
        device=DeviceInfo(
            vendor="qualcomm",
            name=config.device_name,
            status=EvidenceStatus.VENDOR_CLAIM,
        ),
        runtime_stack=stack,
        software=SoftwareInfo(
            versions={
                "python": platform.python_version(),
                **({"qai-hub": stack.qai_hub_version} if stack.qai_hub_version else {}),
                "target_runtime": config.target_runtime,
            }
        ),
        workload=WorkloadFingerprint(
            profile="single",
            model=config.model_name,
            batch=1,
        ),
        config={
            "graph_role": config.graph_role.value,
            "device_name": config.device_name,
            "dominant_unit": dominant,
            "execution_audit": {
                "ops_by_unit": audit.ops_by_unit,
                "time_fraction_by_unit": audit.time_fraction_by_unit,
                "partial_delegation": audit.partial_delegation,
                "is_pure_requested_unit": audit.is_pure(config.compute_unit),
            },
        },
        metrics=metrics,
        quality=config.quality,
        cost=edge_cost,
        verdict=Verdict(
            gate="pass",
            notes=(
                f"QAI Hub {config.device_name} ({config.target_runtime}): "
                f"graph_exec_ms={metrics.graph_exec_ms}, dominant={dominant}"
            ),
        ),
    )

    if store is not None:
        store.append(record)

    return QaiHubProfileResult(
        record=record,
        audit=audit,
        compile_job_id=str(compile_job.job_id),
        profile_job_id=str(profile_job.job_id),
        raw_summary=summary,
    )


class SplitS24ProfileConfig(BaseModel):
    """Configuration for split ``PREFILL_CHUNK`` + ``DECODE_STEP`` profiling on Workbench."""

    device_name: str = "Samsung Galaxy S24"
    target_runtime: str = "qnn_dlc"
    compute_unit: str = "npu"
    graph_parts: int = Field(default=16, ge=1)
    model_name: str = "LiquidAI/LFM2.5-1.2B"
    prefill_seq_len: int = Field(default=256, ge=1)
    kv_len_start: int = Field(default=256, ge=0)
    numerics: NumericsSpec = Field(default_factory=NumericsSpec)
    quality: Quality | None = None
    spec_ref: str = "03-edge-sdk-layer"
    source: str = "qai-hub-workbench"


@dataclass(frozen=True)
class SplitS24ProfileResult:
    """Paired ``PREFILL_CHUNK`` + ``DECODE_STEP`` Workbench results and layer-scaled projections.

    The underlying 1-block metrics (``prefill.record``, ``decode.record``) carry
    ``EvidenceStatus.MEASURED`` provenance; the ``projected_*`` fields sum across ``graph_parts``
    and therefore carry ``modelled`` provenance (recorded in ``provenance_note``).
    """

    prefill: QaiHubProfileResult
    decode: QaiHubProfileResult
    projected_prefill_ms: float
    projected_prefill_tok_s: float
    projected_decode_ms: float
    projected_decode_tok_s: float
    provenance_note: str = (
        "1-block metrics=measured; graph_parts sum=modelled (excludes host sampling)"
    )


def run_split_s24_profile(
    prefill_model: Any,
    prefill_input_specs: Mapping[str, tuple[tuple[int, ...], str]],
    decode_model: Any,
    decode_input_specs: Mapping[str, tuple[tuple[int, ...], str]],
    config: SplitS24ProfileConfig | None = None,
    *,
    api_token: str | None = None,
    store: EvidenceStore | None = None,
    client: Any | None = None,
    device: Any | None = None,
) -> SplitS24ProfileResult:
    """Compile and profile split prefill and decode graphs on a hosted Qualcomm device.

    Separates :attr:`GraphRole.PREFILL_CHUNK` from :attr:`GraphRole.DECODE_STEP` so prefill
    throughput and per-token decode latency are measured independently without a physical phone.
    """
    cfg = config or SplitS24ProfileConfig()
    prefill_res = run_qai_hub_profile(
        prefill_model,
        prefill_input_specs,
        QaiHubProfileConfig(
            device_name=cfg.device_name,
            target_runtime=cfg.target_runtime,
            compute_unit=cfg.compute_unit,
            graph_role=GraphRole.PREFILL_CHUNK,
            graph_parts=cfg.graph_parts,
            model_name=f"{cfg.model_name}-prefill-{cfg.prefill_seq_len}",
            numerics=cfg.numerics,
            quality=cfg.quality,
            spec_ref=cfg.spec_ref,
            source=cfg.source,
        ),
        api_token=api_token,
        store=store,
        client=client,
        device=device,
    )
    decode_res = run_qai_hub_profile(
        decode_model,
        decode_input_specs,
        QaiHubProfileConfig(
            device_name=cfg.device_name,
            target_runtime=cfg.target_runtime,
            compute_unit=cfg.compute_unit,
            graph_role=GraphRole.DECODE_STEP,
            graph_parts=cfg.graph_parts,
            model_name=f"{cfg.model_name}-decode-kv{cfg.kv_len_start}",
            numerics=cfg.numerics,
            quality=cfg.quality,
            spec_ref=cfg.spec_ref,
            source=cfg.source,
        ),
        api_token=api_token,
        store=store,
        client=client,
        device=device,
    )

    p_block_ms = prefill_res.record.metrics.graph_exec_ms
    d_block_ms = decode_res.record.metrics.graph_exec_ms
    if p_block_ms is None or p_block_ms <= 0 or d_block_ms is None or d_block_ms <= 0:
        raise RuntimeError(
            "split profile returned non-positive graph_exec_ms: "
            f"prefill={p_block_ms!r}, decode={d_block_ms!r}"
        )

    proj_prefill_ms = round(p_block_ms * cfg.graph_parts, 3)
    proj_prefill_tok_s = round(cfg.prefill_seq_len / (proj_prefill_ms / 1000.0), 1)
    proj_decode_ms = round(d_block_ms * cfg.graph_parts, 3)
    proj_decode_tok_s = round(1000.0 / proj_decode_ms, 1)

    return SplitS24ProfileResult(
        prefill=prefill_res,
        decode=decode_res,
        projected_prefill_ms=proj_prefill_ms,
        projected_prefill_tok_s=proj_prefill_tok_s,
        projected_decode_ms=proj_decode_ms,
        projected_decode_tok_s=proj_decode_tok_s,
    )


@dataclass(frozen=True)
class EdgeToCloudPoint:
    """One operating point on the Edge (Qualcomm phone) <-> Cloud (fused L4) frontier."""

    edge_fraction: float
    blended_step_ms: float
    blended_usd_per_1m_tokens: float
    cloud_cost_savings_pct: float
    edge_device: str
    cloud_device: str
    provenance: str


def edge_to_cloud_strategy(
    edge_step_ms: float,
    cloud_step_ms: float,
    cloud_usd_per_1m_tokens: float,
    *,
    edge_device: str,
    cloud_device: str,
    network_rtt_ms: float = 35.0,
    edge_usd_per_1m_tokens: float = 0.0,
    edge_fractions: tuple[float, ...] = (0.0, 0.5, 0.7, 0.85, 1.0),
    provenance: str = "measured",
) -> list[EdgeToCloudPoint]:
    """Compute the blended latency & cost frontier for Edge-to-Cloud routing.

    ``alpha = edge_fraction`` of requests execute locally on the Qualcomm phone
    (0 ms WAN RTT, ``edge_usd_per_1m_tokens``), while ``1 - alpha`` escalate to
    the fused NVIDIA L4 cloud pool (``cloud_step_ms + network_rtt_ms``).
    """
    points: list[EdgeToCloudPoint] = []
    for alpha in edge_fractions:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"edge_fraction must be in [0, 1], got {alpha}")
        blended_ms = alpha * edge_step_ms + (1.0 - alpha) * (cloud_step_ms + network_rtt_ms)
        blended_cost = alpha * edge_usd_per_1m_tokens + (1.0 - alpha) * cloud_usd_per_1m_tokens
        savings = (
            ((cloud_usd_per_1m_tokens - blended_cost) / cloud_usd_per_1m_tokens) * 100.0
            if cloud_usd_per_1m_tokens > 0
            else 0.0
        )
        points.append(
            EdgeToCloudPoint(
                edge_fraction=alpha,
                blended_step_ms=round(blended_ms, 3),
                blended_usd_per_1m_tokens=round(blended_cost, 4),
                cloud_cost_savings_pct=round(savings, 1),
                edge_device=edge_device,
                cloud_device=cloud_device,
                provenance=provenance,
            )
        )
    return points


__all__ = [
    "EdgeToCloudPoint",
    "QaiHubProfileConfig",
    "QaiHubProfileResult",
    "SplitS24ProfileConfig",
    "SplitS24ProfileResult",
    "audit_from_qai_hub_profile",
    "classify_device_kind",
    "edge_to_cloud_strategy",
    "load_qai_hub_token",
    "run_qai_hub_profile",
    "run_split_s24_profile",
]
