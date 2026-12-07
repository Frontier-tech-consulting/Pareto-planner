#!/usr/bin/env python3
"""Compile smoke across the target toolchains: CUDA, ROCm, Qualcomm AI Hub.

Each target reports one of three statuses:

``compiled``
    an artifact was produced **and verified** (a `torch.compile` graph ran; an AI
    Hub job reached terminal success and returned a target model);
``skipped``
    the toolchain is not present, with a reason — a skip never claims a compile;
``error``
    the toolchain was present and compilation failed. An ``error`` is always a
    nonzero exit, so a broken SDK cannot leave the weekly canary green.

``--require <target>`` additionally makes a *skip* of that target a failure, for
the CI job that does have the environment.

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


def _error(target: str, reason: str) -> dict[str, object]:
    return {"target": target, "status": "error", "reason": reason}


def _import_torch():
    import torch  # noqa: PLC0415 - optional, imported lazily for a clean skip

    return torch


def _import_qai_hub():
    import qai_hub  # noqa: PLC0415 - optional, imported lazily for a clean skip

    return qai_hub


def _compile_torch(target: str, *, hip: bool) -> dict[str, object]:
    try:
        torch = _import_torch()
    except Exception as exc:  # noqa: BLE001 - the SDK is optional
        return _skip(target, f"torch not installed: {exc}")
    on_rocm = bool(getattr(torch.version, "hip", None))
    if hip:
        if not on_rocm:
            return _skip(target, "no ROCm runtime (torch.version.hip is empty)")
        if not torch.cuda.is_available():
            return _skip(target, "ROCm runtime present but no HIP device")
    else:
        if on_rocm:
            return _skip(target, "CUDA target on a ROCm build (torch.version.hip is set)")
        if not torch.cuda.is_available():
            return _skip(target, "no CUDA device")
    if not hasattr(torch, "compile"):
        return _skip(target, f"torch {torch.__version__} has no torch.compile")

    class _Tiny(torch.nn.Module):
        def forward(self, x):  # noqa: ANN001, ANN201 - a smoke module
            return x + 1.0

    try:
        module = torch.compile(_Tiny())
        module(torch.zeros(1, 16, device="cuda"))
    except Exception as exc:  # noqa: BLE001 - report, do not traceback
        return _error(target, str(exc))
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
        qai_hub = _import_qai_hub()
        torch = _import_torch()
    except Exception as exc:  # noqa: BLE001 - the SDKs are optional
        return _skip("qualcomm", f"qai_hub/torch not installed: {exc}")

    class _Tiny(torch.nn.Module):
        def forward(self, x):  # noqa: ANN001, ANN201 - a smoke module
            return x + 1.0

    try:
        model = torch.jit.trace(_Tiny(), torch.zeros(1, 16))
        client = qai_hub.Client(config=qai_hub.ClientConfig(api_token=token))
        jobs: list[dict[str, str]] = []
        for device_name in QAI_HUB_DEVICES:
            device = qai_hub.Device(device_name)
            job = client.submit_compile_job(
                model=model,
                device=device,
                name=f"compile-smoke-{device_name.replace(' ', '-').lower()}",
                input_specs={"x": ((1, 16), "float32")},
                options="--target_runtime qnn_dlc",
            )
            status = job.wait()
            if not getattr(status, "success", True):
                return _error(
                    "qualcomm", f"{device_name}: compile job {job.job_id} failed: {status}"
                )
            if job.get_target_model() is None:
                return _error(
                    "qualcomm", f"{device_name}: job {job.job_id} produced no target model"
                )
            jobs.append({"device": device_name, "job_id": str(job.job_id)})
    except Exception as exc:  # noqa: BLE001 - report, do not traceback
        return _error("qualcomm", str(exc))
    return {"target": "qualcomm", "status": "compiled", "artifact": "qnn_dlc", "jobs": jobs}


_RUNNERS = {"cuda": compile_cuda, "rocm": compile_rocm, "qualcomm": compile_qualcomm}


def run(targets: tuple[str, ...], required: set[str]) -> list[dict[str, object]]:
    results = [_RUNNERS[target]() for target in targets]
    for result in results:
        if result["target"] in required:
            result["required"] = True
    return results


def failed(results: list[dict[str, object]]) -> list[dict[str, object]]:
    """A run fails on any ``error``, or on a *required* target that skipped."""
    return [
        r
        for r in results
        if r["status"] == "error" or (r.get("required") and r["status"] != "compiled")
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile smoke across CUDA / ROCm / Qualcomm AI Hub."
    )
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

    if args.json:
        print(json.dumps({"compile": results}, indent=2))
    else:
        for r in results:
            detail = r.get("reason") or r.get("runtime") or ""
            print(f"{r['target']:9} {r['status']:9} {detail}")
    return 1 if failed(results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
