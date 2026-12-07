"""Tests for Spec 03 S7 (Qualcomm AI Hub runner) + Edge-to-Cloud strategy.

Includes a golden contract test based on the real captured Samsung Galaxy S24
(QNN DLC, job jgdyw1dkg) profile payload and the real Modal NVIDIA L4 fused
benchmark (0.2893 ms fused vs 1.8028 ms eager).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from paretoplanner.edge import QAI_HUB_AVAILABLE
from paretoplanner.edge.metrics import GraphRole
from paretoplanner.edge.qai_hub_runner import (
    QaiHubProfileConfig,
    SplitS24ProfileConfig,
    audit_from_qai_hub_profile,
    classify_device_kind,
    edge_to_cloud_strategy,
    load_qai_hub_token,
    run_qai_hub_profile,
    run_split_s24_profile,
)
from paretoplanner.evidence import EvidenceStatus, EvidenceStore
from paretoplanner.evidence.stack import ActivationDtype, DeviceKind, NumericsSpec


class _FakeJob:
    def __init__(self, job_id: str, payload: dict[str, Any] | None = None) -> None:
        self.job_id = job_id
        self._payload = payload or {}

    def wait(self) -> Any:
        class _Status:
            success = True

        return _Status()

    def get_target_model(self) -> str:
        return f"compiled-{self.job_id}"

    def download_profile(self) -> dict[str, Any]:
        return self._payload


class _FakeQaiHubClient:
    def __init__(self, profile_payload: dict[str, Any]) -> None:
        self._payload = profile_payload

    def submit_compile_job(self, **kwargs: Any) -> _FakeJob:
        return _FakeJob("jpe09m77g")

    def submit_profile_job(self, **kwargs: Any) -> _FakeJob:
        return _FakeJob("jgdyw1dkg", self._payload)


def test_classify_device_kind_distinguishes_exact_vs_family_proxy():
    assert classify_device_kind("Samsung Galaxy S24") is DeviceKind.GENERAL
    assert classify_device_kind("Samsung Galaxy S24 (Family)") is DeviceKind.FAMILY
    assert classify_device_kind("Snapdragon 8 Gen 3 (Proxy)") is DeviceKind.PROXY


def test_load_qai_hub_token_skips_empty_values_and_prefers_primary(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    monkeypatch.delenv("QAI_HUB_API_TOKEN", raising=False)
    monkeypatch.delenv("QUALCOMM_API_KEY", raising=False)

    # A declared-but-empty primary must not shadow the alias below it.
    env_file.write_text("# comment\nQAI_HUB_API_TOKEN=\nQUALCOMM_API_KEY=alias-token\n")
    assert load_qai_hub_token(env_file) == "alias-token"

    # The primary wins when both are set.
    env_file.write_text("QAI_HUB_API_TOKEN=primary-token\nQUALCOMM_API_KEY=alias-token\n")
    assert load_qai_hub_token(env_file) == "primary-token"

    # All-empty is unset, not an empty-string token.
    env_file.write_text("QAI_HUB_API_TOKEN=\nQUALCOMM_API_KEY=\n")
    assert load_qai_hub_token(env_file) is None

    # The process environment wins over the file.
    monkeypatch.setenv("QAI_HUB_API_TOKEN", "env-token")
    assert load_qai_hub_token(env_file) == "env-token"


def test_audit_from_qai_hub_profile_handles_fused_npu_and_partial_delegation():
    # Real S24 QNN DLC shape: 75 NPU ops, fused execution_time=0 per sub-op.
    pure_profile = {
        "execution_detail": [
            {"name": f"op_{i}", "compute_unit": "NPU", "execution_time": 0} for i in range(75)
        ]
    }
    pure_audit = audit_from_qai_hub_profile(pure_profile)
    assert pure_audit.ops_by_unit == {"npu": 75}
    assert pure_audit.partial_delegation is False
    assert pure_audit.is_pure("npu") is True

    # Partial delegation: 35% CPU fallback -> fails purity check.
    mixed_profile = {
        "execution_detail": [
            {"name": "qnn_graph", "compute_unit": "NPU", "execution_time": 650},
            {"name": "cpu_softmax", "compute_unit": "CPU", "execution_time": 350},
        ]
    }
    mixed_audit = audit_from_qai_hub_profile(mixed_profile)
    assert mixed_audit.partial_delegation is True
    assert mixed_audit.is_pure("npu") is False
    assert mixed_audit.time_fraction_by_unit == {"npu": 0.65, "cpu": 0.35}


@pytest.mark.skipif(
    not QAI_HUB_AVAILABLE,
    reason="golden contract test constructs a real qai_hub.Device: requires the [edge] extra",
)
def test_run_qai_hub_profile_golden_s24_contract_and_store_roundtrip(tmp_path: Path):
    """Golden contract test matching real captured Samsung Galaxy S24 job jgdyw1dkg."""
    golden_payload = {
        "execution_summary": {
            "estimated_inference_time": 211,  # 0.211 ms
            "first_load_time": 621344,  # 621.344 ms
            "warm_load_time": 158966,  # 158.966 ms
            "estimated_inference_peak_memory": int(200.668 * 1024 * 1024),
        },
        "execution_detail": [
            {"name": f"htp_op_{i}", "compute_unit": "NPU", "execution_time": 0} for i in range(75)
        ],
    }
    store = EvidenceStore(tmp_path / "edge.jsonl")
    cfg = QaiHubProfileConfig(
        device_name="Samsung Galaxy S24",
        target_runtime="qnn_dlc",
        compute_unit="npu",
        graph_role=GraphRole.DECODE_STEP,
        model_name="tiny-edge-llm-2l-d512",
        numerics=NumericsSpec(weight_dtype="fp16", activation_dtype=ActivationDtype.FP16),
    )

    res = run_qai_hub_profile(
        model="fake-model.pt",
        input_specs={"x": ((1, 16, 512), "float32")},
        config=cfg,
        store=store,
        client=_FakeQaiHubClient(golden_payload),
    )

    rec = res.record
    assert rec.provenance is EvidenceStatus.MEASURED
    assert rec.layer == "L4"
    assert rec.runtime_stack is not None
    assert rec.runtime_stack.qai_hub_job_id == "jgdyw1dkg"
    assert rec.runtime_stack.compile_job_id == "jpe09m77g"
    assert rec.runtime_stack.is_exact_target is True
    assert rec.metrics.graph_exec_ms == pytest.approx(0.211)
    assert rec.metrics.first_load_ms == pytest.approx(621.344)
    assert rec.metrics.warm_load_ms == pytest.approx(158.966)
    assert rec.metrics.ttft_p50_ms is None  # never fabricated from static graph time
    assert rec.metrics.itl_p50_ms is None
    assert res.audit.is_pure("npu") is True
    assert len(store.load_all()) == 1


def test_edge_to_cloud_strategy_blends_measured_s24_and_fused_l4():
    points = edge_to_cloud_strategy(
        edge_step_ms=0.211,
        cloud_step_ms=0.2893,
        cloud_usd_per_1m_tokens=0.20,
        edge_device="Samsung Galaxy S24 (Snapdragon 8 Gen 3 NPU)",
        cloud_device="NVIDIA L4 (torch.compile fused)",
        network_rtt_ms=35.0,
    )
    assert len(points) == 5
    cloud_only, hybrid_70, edge_only = points[0], points[2], points[-1]
    assert cloud_only.edge_fraction == 0.0
    assert cloud_only.blended_step_ms == pytest.approx(35.289, abs=1e-3)
    assert cloud_only.cloud_cost_savings_pct == 0.0

    # 70% local on Qualcomm S24 NPU, 30% escalated to fused L4
    assert hybrid_70.cloud_cost_savings_pct == pytest.approx(70.0)
    assert hybrid_70.blended_step_ms < cloud_only.blended_step_ms / 3.0

    assert edge_only.edge_fraction == 1.0
    assert edge_only.blended_step_ms == pytest.approx(0.211)
    assert edge_only.blended_usd_per_1m_tokens == 0.0
    assert edge_only.cloud_cost_savings_pct == 100.0


class _SplitFakeClient:
    """Returns distinct PREFILL_CHUNK and DECODE_STEP golden payloads in order."""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)
        self._compile_idx = 0
        self._profile_idx = 0

    def submit_compile_job(self, **kwargs: Any) -> _FakeJob:
        self._compile_idx += 1
        return _FakeJob(f"comp-{self._compile_idx}")

    def submit_profile_job(self, **kwargs: Any) -> _FakeJob:
        payload = self._payloads[self._profile_idx]
        self._profile_idx += 1
        return _FakeJob(f"prof-{self._profile_idx}", payload)


def test_run_split_s24_profile_offline_golden_pair(tmp_path: Path):
    """Split PREFILL_CHUNK (jg9r4v68g) + DECODE_STEP (jg9r4vvmg) contract, runs without [edge]."""
    prefill_payload = {
        "execution_summary": {
            "estimated_inference_time": 1855,  # 1.855 ms
            "first_load_time": 1131828,
            "warm_load_time": 183130,
            "estimated_inference_peak_memory": int(143.46 * 1024 * 1024),
        },
        "execution_detail": [
            {"name": f"npu_{i}", "compute_unit": "NPU", "execution_time": 0} for i in range(44)
        ],
    }
    decode_payload = {
        "execution_summary": {
            "estimated_inference_time": 953,  # 0.953 ms
            "first_load_time": 911450,
            "warm_load_time": 161665,
            "estimated_inference_peak_memory": int(168.95 * 1024 * 1024),
        },
        "execution_detail": [
            {"name": f"npu_{i}", "compute_unit": "NPU", "execution_time": 0} for i in range(40)
        ],
    }

    store = EvidenceStore(tmp_path / "split.jsonl")
    cfg = SplitS24ProfileConfig(
        graph_parts=16,
        prefill_seq_len=256,
        kv_len_start=256,
        numerics=NumericsSpec(weight_dtype="fp16", activation_dtype=ActivationDtype.FP16),
    )
    res = run_split_s24_profile(
        "prefill.pt",
        {"x": ((1, 256, 2048), "float32")},
        "decode.pt",
        {"x": ((1, 1, 2048), "float32")},
        config=cfg,
        store=store,
        client=_SplitFakeClient([prefill_payload, decode_payload]),
        device="Samsung Galaxy S24",
    )

    assert res.prefill.record.config["graph_role"] == GraphRole.PREFILL_CHUNK.value
    assert res.decode.record.config["graph_role"] == GraphRole.DECODE_STEP.value
    assert res.projected_prefill_ms == pytest.approx(1.855 * 16)
    assert res.projected_prefill_tok_s == pytest.approx(round(256 / (29.68 / 1000.0), 1))
    assert res.projected_decode_ms == pytest.approx(0.953 * 16)
    assert res.projected_decode_tok_s == pytest.approx(round(1000.0 / 15.248, 1))
    assert len(store.load_all()) == 2
