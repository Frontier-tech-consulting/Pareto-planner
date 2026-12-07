#!/usr/bin/env python3
"""End-to-end HybridEnvironment evaluator: YAML -> S2.1 + Qovery + opt-in live probes.

Loads any ``kind: hybrid`` YAML (such as ``examples/hybrid-edge-cloud.yaml``), computes the
offline ``modelled`` baseline (roofline, S2.1 KV oracle, cross-model handoff, Qovery spec), and
— when ``live=True`` — optionally runs:
  * WAN gateway probe (:mod:`tools.probe_wan_gateway`)
  * Cloud vLLM endpoint probe (:mod:`tools.probe_vllm_endpoint`)
  * Edge S24 probe callback (Qualcomm AI Hub split profile or Google Cloud DDP fallback)

All records are written into a provenance-partitioned :class:`EvidenceStore` so ``modelled``
predictions and ``measured`` observations are compared side-by-side without ever mixing tiers.

Usage::

    uv run python tools/run_hybrid_e2e.py --yaml examples/hybrid-edge-cloud.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paretoplanner.deploy import QoveryDeploymentSpec, render_qovery_spec
from paretoplanner.environments import HybridEnvironment, WanLink
from paretoplanner.evidence import (
    DeviceInfo,
    EvidenceRecord,
    EvidenceStatus,
    EvidenceStore,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)
from paretoplanner.evidence.metrics import Metrics
from paretoplanner.runtime import (
    HandoffBreakEven,
    KVBlockSpec,
    KVPlan,
    handoff_break_even,
)
from paretoplanner.simulate import MODEL_ARCH_PRESETS, evaluate_roofline
from paretoplanner.targets import QuantId, get_backend
from paretoplanner.targets import get as get_target


@dataclass(frozen=True)
class HybridE2EReport:
    """Structured output of :func:`evaluate_hybrid_yaml`."""

    environment: HybridEnvironment
    kv_plan: KVPlan
    handoff_modelled: HandoffBreakEven
    handoff_measured_wan: HandoffBreakEven | None
    qovery_spec: QoveryDeploymentSpec
    measured_wan_link: WanLink | None
    modelled_cloud_record: EvidenceRecord
    measured_cloud_record: EvidenceRecord | None
    measured_edge_records: tuple[EvidenceRecord, ...]

    def comparison_rows(self) -> list[dict[str, Any]]:
        """Return a provenance-labelled modelled-vs-measured comparison table."""
        rows: list[dict[str, Any]] = [
            {
                "axis": "cloud_decode_tok_s",
                "modelled": self.modelled_cloud_record.metrics.tok_s_per_gpu,
                "measured": (
                    self.measured_cloud_record.metrics.tok_s_per_gpu
                    if self.measured_cloud_record
                    else None
                ),
            },
            {
                "axis": "cloud_kv_blocks",
                "modelled": self.kv_plan.blocks_per_gpu,
                "measured": (
                    self.measured_cloud_record.config.get("num_gpu_blocks")
                    if self.measured_cloud_record
                    else None
                ),
            },
            {
                "axis": "wan_transfer_gbps",
                "modelled": self.environment.wan_link.wan_transfer_gbps,
                "measured": (
                    self.measured_wan_link.wan_transfer_gbps if self.measured_wan_link else None
                ),
            },
            {
                "axis": "wan_rtt_ms",
                "modelled": self.environment.wan_link.wan_rtt_ms,
                "measured": (
                    self.measured_wan_link.wan_rtt_ms if self.measured_wan_link else None
                ),
            },
            {
                "axis": "edge_measured_records",
                "modelled": 0,
                "measured": len(self.measured_edge_records),
            },
        ]
        return rows


def evaluate_hybrid_yaml(
    yaml_path: str | Path,
    *,
    live: bool = False,
    store: EvidenceStore | None = None,
    cloud_model_id: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
    cloud_arch_preset: str = "Qwen/Qwen2.5-7B",
    cloud_weights_gb: float = 4.5,
    seq_len: int = 4096,
    prefix_tokens: int = 1024,
    edge_kv_spec: KVBlockSpec | None = None,
    wan_url: str | None = None,
    vllm_url: str | None = None,
    wan_probe_fn: Callable[[str], WanLink] | None = None,
    vllm_probe_fn: Callable[[str, str], EvidenceRecord] | None = None,
    edge_probe_fn: Callable[[], list[EvidenceRecord]] | None = None,
) -> HybridE2EReport:
    """Evaluate a ``kind: hybrid`` YAML offline and (optionally) run live probes.

    Args:
        yaml_path: Path to a validated ``kind: hybrid`` environment YAML.
        live: When ``True``, invokes the supplied/default live WAN, vLLM, and edge probes.
        store: Optional :class:`EvidenceStore` collecting both ``MODELLED`` and ``MEASURED`` rows.
        cloud_model_id: Served model ID on the cloud tier.
        cloud_arch_preset: Key in :data:`MODEL_ARCH_PRESETS` for roofline + KV geometry.
        cloud_weights_gb: Quantized model weight footprint in decimal GB.
        seq_len: Target context length for KV admission calculation.
        prefix_tokens: Shared prefix length for edge->cloud handoff break-even.
        edge_kv_spec: Edge SLM KV geometry (defaults to LFM2.5-1.2B ``L=16, H_kv=8, d=64, fp8``).
        wan_url: Gateway URL for :func:`measure_wan_link` when ``live=True``.
        vllm_url: vLLM endpoint URL for :func:`measure_vllm_cloud_tier` when ``live=True``.
        wan_probe_fn: Injected WAN probe callable (SOLID DI for offline tests).
        vllm_probe_fn: Injected vLLM probe callable (SOLID DI for offline tests).
        edge_probe_fn: Injected edge probe callable returning ``MEASURED`` records.

    Returns:
        :class:`HybridE2EReport` holding offline predictions and any live measurements.
    """
    env = HybridEnvironment.from_yaml(yaml_path)
    primary_node = env.cloud_tier.nodes[0]
    cloud_target = get_target(primary_node.target)
    backend = get_backend(primary_node.engine)
    arch = MODEL_ARCH_PRESETS[cloud_arch_preset]
    quant = primary_node.quant or QuantId.FP16

    rf = evaluate_roofline(
        target=cloud_target,
        backend=backend,
        arch=arch,
        quant=quant,
        prompt_tokens=prefix_tokens,
        output_tokens=256,
        batch=1,
        tp_degree=primary_node.tp_degree,
    )
    prefill_tok_s = rf.prefill_tok_s_per_device or 1000.0
    cloud_kv_spec = KVBlockSpec.from_arch(arch, block_size=16)
    kv_plan = env.cloud_kv_plan(
        cloud_kv_spec,
        weights_gb=cloud_weights_gb,
        seq_len=seq_len,
        prefill_tok_s=prefill_tok_s,
    )

    slm_spec = edge_kv_spec or KVBlockSpec(
        num_layers=16, num_kv_heads=8, head_dim=64, kv_bits=8, block_size=16
    )
    ho_modelled = handoff_break_even(
        slm_spec,
        cloud_kv_spec,
        prefix_tokens,
        wan_transfer_gbps=env.wan_link.wan_transfer_gbps,
        server_prefill_tok_s=prefill_tok_s,
        provenance=env.wan_link.provenance,
    )
    qspec = render_qovery_spec(
        env,
        kv_plan=kv_plan,
        handoff=ho_modelled,
        model_id=cloud_model_id,
    )

    cc = cloud_target.compute_capability
    sm_int = (cc[0] * 10 + cc[1]) if isinstance(cc, tuple) and len(cc) == 2 else int(cc or 0)
    modelled_rec = EvidenceRecord(
        spec_ref="13-runtime-middle-layer",
        layer="L2",
        scope="serving_e2e",
        provenance=EvidenceStatus.MODELLED,
        source="tools/run_hybrid_e2e:roofline+kv_oracle",
        device=DeviceInfo(
            vendor=cloud_target.vendor,  # type: ignore[arg-type]
            name=cloud_target.key,
            sm=sm_int,
            vram_gb=cloud_target.mem_capacity_gb,
            interconnect=cloud_target.interconnect,
            status=EvidenceStatus.VENDOR_CLAIM,
        ),
        software=SoftwareInfo(versions={"engine": primary_node.engine}),
        workload=WorkloadFingerprint(
            profile="single",
            model=cloud_model_id,
            seq_lens=[prefix_tokens, 256],
            batch=1,
        ),
        config={
            "blocks_per_gpu": kv_plan.blocks_per_gpu,
            "max_concurrent_sequences": kv_plan.max_concurrent_sequences,
            "handoff_reason": ho_modelled.reason,
        },
        metrics=Metrics(
            ttft_p50_ms=rf.ttft_p50_ms,
            tok_s_per_gpu=rf.decode_tok_s_per_device,
            prefill_tok_s_per_gpu=rf.prefill_tok_s_per_device,
        ),
        verdict=Verdict(
            gate="pass" if kv_plan.feasibility == "fits_in_vram" else "fail",
            notes=f"modelled cloud baseline: {kv_plan.feasibility}, blocks={kv_plan.blocks_per_gpu}",
        ),
    )
    if store is not None:
        store.append(modelled_rec)

    measured_wan: WanLink | None = None
    ho_measured: HandoffBreakEven | None = None
    measured_cloud: EvidenceRecord | None = None
    measured_edge: list[EvidenceRecord] = []

    if live:
        if wan_probe_fn is not None or wan_url is not None:
            if wan_probe_fn is not None:
                measured_wan = wan_probe_fn(wan_url or "")
            elif wan_url is not None:
                from tools.probe_wan_gateway import measure_wan_link

                measured_wan = measure_wan_link(wan_url)
            ho_measured = handoff_break_even(
                slm_spec,
                cloud_kv_spec,
                prefix_tokens,
                wan_transfer_gbps=measured_wan.wan_transfer_gbps,
                server_prefill_tok_s=prefill_tok_s,
                provenance="measured",
            )

        if vllm_probe_fn is not None or vllm_url is not None:
            if vllm_probe_fn is not None:
                measured_cloud = vllm_probe_fn(vllm_url or "", cloud_model_id)
            elif vllm_url is not None:
                from tools.probe_vllm_endpoint import measure_vllm_cloud_tier

                measured_cloud = measure_vllm_cloud_tier(
                    vllm_url, cloud_model_id, target_key=primary_node.target
                )
            if store is not None and measured_cloud is not None:
                store.append(measured_cloud)

        if edge_probe_fn is not None:
            measured_edge = list(edge_probe_fn())
            if store is not None:
                for rec in measured_edge:
                    store.append(rec)

    return HybridE2EReport(
        environment=env,
        kv_plan=kv_plan,
        handoff_modelled=ho_modelled,
        handoff_measured_wan=ho_measured,
        qovery_spec=qspec,
        measured_wan_link=measured_wan,
        modelled_cloud_record=modelled_rec,
        measured_cloud_record=measured_cloud,
        measured_edge_records=tuple(measured_edge),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a kind=hybrid environment YAML")
    parser.add_argument("--yaml", default="examples/hybrid-edge-cloud.yaml", help="Hybrid YAML path")
    parser.add_argument("--live", action="store_true", help="Run opt-in live probes")
    parser.add_argument("--wan-url", default=None, help="Live Qovery gateway URL for WAN probe")
    parser.add_argument("--vllm-url", default=None, help="Live vLLM endpoint URL")
    parser.add_argument("--store", default=None, help="Optional JSONL EvidenceStore output path")
    args = parser.parse_args(argv)

    store = EvidenceStore(args.store) if args.store else None
    report = evaluate_hybrid_yaml(
        args.yaml,
        live=args.live,
        store=store,
        wan_url=args.wan_url,
        vllm_url=args.vllm_url,
    )
    print(
        json.dumps(
            {
                "environment": report.environment.name,
                "qovery_project": report.qovery_spec.project_name,
                "comparison": report.comparison_rows(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
