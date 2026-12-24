"""Golden snapshots for rendered ``LaunchSpec`` — S3.4 Subtask 4 (ticket #10).

Pins the exact JSON representation of ``VllmServingAdapter.launch()`` and
``SglangServingAdapter.launch()`` for a canonical ``Qwen/Qwen2.5-7B`` config, and verifies
the same snapshot renders identically through ``LocalExecutionPlane`` and ``ModalExecutionPlane``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paretoplanner.infra import LocalExecutionPlane, ModalExecutionPlane
from paretoplanner.ports import LaunchSpec
from paretoplanner.serving import SglangServingAdapter, VllmServingAdapter
from tests._helpers.determinism import assert_deterministic_rerun, canonical_digest

pytestmark = pytest.mark.golden

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"
CANONICAL_TARGET = "nvidia/hopper-h100-sxm"
CANONICAL_ENV = {"HF_HUB_ENABLE_HF_TRANSFER": "1"}
CANONICAL_VOLUMES = {"hf-cache": "/root/.cache/huggingface"}

VLLM_CONFIG = {
    "model": "Qwen/Qwen2.5-7B",
    "max_num_seqs": 64,
    "gpu_memory_utilization": 0.92,
    "enable_prefix_caching": True,
    "kv_cache_dtype": "fp8",
    "tensor_parallel_size": 2,
    "port": 8000,
}

SGLANG_CONFIG = {
    "model": "Qwen/Qwen2.5-7B",
    "tp_size": 2,
    "mem_fraction_static": 0.88,
    "chunked_prefill_size": 4096,
    "kv_cache_dtype": "fp8_e5m2",
    "disable_radix_cache": False,
    "enable_torch_compile": True,
    "port": 30000,
}


def _render_canonical(engine: str) -> LaunchSpec:
    """Build the canonical ``LaunchSpec`` for ``vllm`` or ``sglang``."""
    if engine == "vllm":
        return VllmServingAdapter().launch(
            dict(VLLM_CONFIG),
            env=dict(CANONICAL_ENV),
            volumes=dict(CANONICAL_VOLUMES),
            target_key=CANONICAL_TARGET,
        )
    if engine == "sglang":
        return SglangServingAdapter().launch(
            dict(SGLANG_CONFIG),
            env=dict(CANONICAL_ENV),
            volumes=dict(CANONICAL_VOLUMES),
            target_key=CANONICAL_TARGET,
        )
    raise ValueError(f"unknown engine {engine!r}")


@pytest.mark.parametrize(
    ("engine", "snapshot_file"),
    [
        ("vllm", "vllm_launch_spec.json"),
        ("sglang", "sglang_launch_spec.json"),
    ],
)
def test_launch_spec_snapshot_matches_golden(engine: str, snapshot_file: str) -> None:
    """Rendered LaunchSpec JSON matches the pinned snapshot and round-trips losslessly."""
    expected = json.loads((SNAPSHOT_DIR / snapshot_file).read_text(encoding="utf-8"))
    spec = _render_canonical(engine)

    assert json.loads(spec.model_dump_json()) == expected
    assert LaunchSpec.model_validate_json(spec.model_dump_json()) == spec

    local_plan = LocalExecutionPlane().render_launch(spec)
    modal_plan = ModalExecutionPlane(
        "tools/probe_modal.py", "real_llm", gpu="H100"
    ).render_launch(spec)

    assert local_plan["argv"] == modal_plan["argv"] == list(spec.argv)
    assert local_plan["ports"] == modal_plan["ports"] == list(spec.ports)
    assert modal_plan["gpu"] == f"H100:{spec.gpu_request}"


def test_launch_spec_rendering_is_deterministic_for_both_engines() -> None:
    """Repeated renders produce the same canonical digest (no ambient ordering or clock)."""
    payload = [_render_canonical("vllm"), _render_canonical("sglang")]
    digest = assert_deterministic_rerun(
        lambda: [_render_canonical("vllm"), _render_canonical("sglang")],
        runs=3,
        label="launch-spec",
    )
    assert digest == canonical_digest(payload)
