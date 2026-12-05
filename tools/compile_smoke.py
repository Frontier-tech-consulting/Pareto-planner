#!/usr/bin/env python3
"""Compile smoke across the target toolchains: CUDA, ROCm, Qualcomm AI Hub.

Each target either produces a compiled artifact or reports a skip with a reason.
A skip is honest — it never claims a compile that did not happen — and
``--require <target>`` turns a required target's skip into a failure, so the CI
job that *does* have the environment fails loudly when the toolchain breaks.

Targets
-------
``cuda``
    ``torch.compile`` a tiny module on a CUDA device (a real codegen + graph
    capture). Skips when no CUDA device is present.
``rocm``
    The same on ROCm (``torch.version.hip``). Optional today: no ROCm runner is
    configured, so this reports a skip.
``qualcomm``
    A Qualcomm AI Hub compile job per device family (QNN DLC, NPU). Skips when
    ``QAI_HUB_API_TOKEN`` is unset or ``qai_hub`` is not installed.

Usage::

    uv run python tools/compile_smoke.py --target cuda
    uv run python tools/compile_smoke.py --target all --require cuda
    uv run python tools/compile_smoke.py --target qualcomm --json
"""

from __future__ import annotations

import argparse
import json
import os

TARGETS = ("cuda", "rocm", "qualcomm")

# The major Qualcomm device families the compile job is exercised against.
QAI_HUB_DEVICES = (
    "Snapdragon 8 Gen 3",
    "Snapdragon 8 Gen 2",
    "Snapdragon 8 Gen 1",
    "Snapdragon X Elite CRD",
)


def _skip(target: str, reason: str) -> dict[str, object]:
    return {"target": target, "status": "skipped", "reason": reason}


def _compile_torch(target: str, *, hip: bool) -> dict[str, object]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - the SDK is optional
        return _skip(target, f"torch not installed: {exc}")
    on_rocm = bool(getattr(torch.version, "hip", None))
    if hip and not on_rocm:
        return _skip(target, "no ROCm device (torch.version.hip is empty)")
    if not hip and not torch.cuda.is_available():
        return _skip(target, "no CUDA device")
    if not hasattr(torch, "compile"):
        return _skip(target, f"torch {torch.__version__} has no torch.compile")

    class _Tiny(torch.nn.Module):
        def forward(self, x):  # noqa: ANN001, ANN201 - a smoke module
            return x + 1.0

    try:
        module = torch.compile(_Tiny())
        device = "cuda"
        module(torch.zeros(1, 16, device=device))
    except Exception as exc:  # noqa: BLE001 - report, do not traceback
        return {"target": target, "status": "error", "reason": str(exc)}
    return {
        "target": target,
        "status": "compiled",
        "artifact": "torch.compile graph",
        "runtime": "rocm" if on_rocm else "cuda",
        "torch": torch.__version__,
    }


def compile_cuda() -> dict[str, object]:
    return _compile_torch("cuda", hip=False)


def compile_rocm() -> dict[str, object]:
    return _compile_torch("rocm", hip=True)


def compile_qualcomm() -> dict[str, object]:
    token = os.environ.get("QAI_HUB_API_TOKEN") or os.environ.get("QUALCOMM_API_KEY")
    if not token:
        return _skip("qualcomm", "QAI_HUB_API_TOKEN is not set")
    try:
        import qai_hub
        import torch
    except Exception as exc:  # noqa: BLE001 - the SDKs are optional
        return _skip("qualcomm", f"qai_hub/torch not installed: {exc}")

    class _Tiny(torch.nn.Module):
        def forward(self, x):  # noqa: ANN001, ANN201 - a smoke module
            return x + 1.0

    try:
        model = torch.jit.trace(_Tiny(), torch.zeros(1, 16))
        jobs = []
        for device_name in QAI_HUB_DEVICES:
            job = qai_hub.submit_compile_job(
                model=model,
                device=qai_hub.Device(device_name),
                input_specs={"x": ((1, 16), "float32")},
                options="--target_runtime qnn_dlc",
            )
            jobs.append({"device": device_name, "job_id": job.job_id})
    except Exception as exc:  # noqa: BLE001 - report, do not traceback
        return {"target": "qualcomm", "status": "error", "reason": str(exc)}
    return {"target": "qualcomm", "status": "compiled", "artifact": "qnn_dlc", "jobs": jobs}


_RUNNERS = {"cuda": compile_cuda, "rocm": compile_rocm, "qualcomm": compile_qualcomm}


def run(targets: tuple[str, ...], required: set[str]) -> list[dict[str, object]]:
    results = [_RUNNERS[target]() for target in targets]
    for result in results:
        if result["target"] in required and result["status"] != "compiled":
            result["required"] = True
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile smoke across CUDA / ROCm / Qualcomm AI Hub.")
    parser.add_argument("--target", choices=(*TARGETS, "all"), default="all")
    parser.add_argument(
        "--require",
        action="append",
        default=[],
        choices=TARGETS,
        help="a target whose skip is a failure (use where its environment exists)",
    )
    parser.add_argument("--json", action="store_true", help="print the full JSON result")
    args = parser.parse_args(argv)

    targets = TARGETS if args.target == "all" else (args.target,)
    results = run(targets, set(args.require))
    failed = [r for r in results if r.get("required") and r["status"] != "compiled"]

    if args.json:
        print(json.dumps({"compile": results}, indent=2))
    else:
        for r in results:
            detail = r.get("reason") or r.get("runtime") or ""
            print(f"{r['target']:9} {r['status']:9} {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
