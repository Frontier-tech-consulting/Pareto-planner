"""Execution planes: where adapters run.

Two implementations behind one contract:

* ``LocalExecutionPlane`` — in-process / local subprocess; the CI plane.
  Offline, fast, and marked ``measured=False``.
* ``ModalExecutionPlane`` — runs a declared Modal app function on a pinned GPU
  card, following the ohlala two-plane conventions (control plane local,
  execution in a Linux+CUDA container, weights via Volumes). Marked
  ``measured=True``.

The contract accepts either a zero-arg callable (local) or a
:class:`JobSpec` (remote): remote execution runs declared entrypoints, not
arbitrary pickled callables, so the control plane never needs torch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from paretoplanner.ports import ExecutionPlane, LaunchSpec


@dataclass(frozen=True)
class JobSpec:
    """A declared remote entrypoint: ``modal run <app_path> :: <function>``."""

    app_path: str
    function_name: str
    args: dict[str, Any] = field(default_factory=dict)


RemoteJob = JobSpec | str


class LocalExecutionPlane:
    """Runs a zero-arg callable in-process, or a script via subprocess.

    Whatever runs here never touches an accelerator unless the job itself
    opens one; results are JSON-normalized so downstream code cannot tell a
    local and a remote result apart by shape — only by ``measured``.
    """

    name = "local"

    def render_launch(self, spec: LaunchSpec) -> dict[str, Any]:
        """Render a :class:`LaunchSpec` into a deterministic local-plane execution plan."""
        return {
            "plane": self.name,
            "engine": spec.engine,
            "image": spec.image,
            "argv": list(spec.argv),
            "env": dict(spec.env),
            "ports": list(spec.ports),
            "gpu_request": spec.gpu_request,
            "volumes": dict(spec.volumes),
            "target_key": spec.target_key,
            "measured": False,
        }

    def execute(self, job: Callable[[], dict[str, Any]] | LaunchSpec | str) -> dict[str, Any]:
        if isinstance(job, LaunchSpec):
            env = dict(os.environ)
            env.update(job.env)
            result = subprocess.run(
                list(job.argv), capture_output=True, text=True, timeout=600, env=env
            )
            return {
                "plane": self.name,
                "engine": job.engine,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "measured": False,
            }
        if callable(job):
            return json.loads(json.dumps(job(), default=str))
        if isinstance(job, str):
            result = subprocess.run(
                [sys.executable, job], capture_output=True, text=True, timeout=600
            )
            return {
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "measured": False,
            }
        raise TypeError(
            f"LocalExecutionPlane takes a callable, LaunchSpec, or script path, got {type(job)!r}"
        )


class ModalExecutionPlane:
    """Executes a declared Modal app function remotely on one pinned GPU.

    The modal client is imported lazily so the package installs — and the
    whole offline suite runs — without it. Subprocess ``modal run`` is the
    contract the ohlala project proves out: it ships local sources, streams
    logs, and entrypoints return plain dicts. GPU is a single named card,
    never a fallback list: a speedup measured across two cards is part GPU,
    part kernel, and the evidence schema records the card with every timing.
    """

    name = "modal"

    def __init__(
        self,
        app_path: str,
        function_name: str,
        *,
        gpu: str = "L4",
        timeout_s: int = 1800,
        env: dict[str, str] | None = None,
    ):
        self.app_path = app_path
        self.function_name = function_name
        self.gpu = gpu
        self.timeout_s = timeout_s
        self.env = env or {}

    def render_launch(self, spec: LaunchSpec) -> dict[str, Any]:
        """Render a :class:`LaunchSpec` into a deterministic Modal GPU execution plan."""
        gpu_spec = f"{self.gpu}:{spec.gpu_request}" if spec.gpu_request > 1 else self.gpu
        merged_env = {**self.env, **spec.env, "PARETO_MODAL_GPU": gpu_spec}
        return {
            "plane": self.name,
            "engine": spec.engine,
            "image": spec.image,
            "argv": list(spec.argv),
            "env": merged_env,
            "ports": list(spec.ports),
            "gpu": gpu_spec,
            "gpu_request": spec.gpu_request,
            "volumes": dict(spec.volumes),
            "target_key": spec.target_key,
            "app_path": self.app_path,
            "function_name": self.function_name,
            "timeout_s": self.timeout_s,
            "measured": True,
        }

    def execute(
        self, job: JobSpec | LaunchSpec | Callable[[], dict[str, Any]] | str
    ) -> dict[str, Any]:
        extra_env: dict[str, str] = {}
        gpu_spec = self.gpu
        if isinstance(job, LaunchSpec):
            app_path, function_name, args = self.app_path, self.function_name, {}
            gpu_spec = f"{self.gpu}:{job.gpu_request}" if job.gpu_request > 1 else self.gpu
            extra_env.update(job.env)
            extra_env["PARETO_LAUNCH_SPEC"] = job.model_dump_json()
            extra_env["PARETO_MODAL_GPU"] = gpu_spec
        elif isinstance(job, JobSpec):
            app_path, function_name, args = job.app_path, job.function_name, job.args
        elif isinstance(job, str):
            # "path::function" shorthand
            app_path, _, function_name = job.partition("::")
            args = {}
        elif callable(job):
            raise TypeError(
                "ModalExecutionPlane runs declared entrypoints (JobSpec, LaunchSpec, or "
                "'app.py::function'), not in-process callables — remote "
                "execution must not require torch in the control plane. Use "
                "LocalExecutionPlane for callables."
            )
        else:
            raise TypeError(f"unsupported job type {type(job)!r}")

        try:
            import modal  # noqa: F401 - availability probe; import error is the actionable one
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError(
                "modal client not installed; run `uv pip install -e '.[modal]'` "
                "and `modal setup` once"
            ) from exc

        target = f"{app_path}::{function_name}" if function_name else app_path
        cmd = ["modal", "run", target]
        for key, value in args.items():
            cmd.extend([f"--{key.replace('_', '-')}", str(value)])

        env = dict(os.environ)
        env.update(self.env)
        env.update(extra_env)
        env.setdefault("PARETO_MODAL_GPU", gpu_spec)
        env.setdefault("OHLALA_GPU", self.gpu)

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=self.timeout_s, env=env
        )
        payload: dict[str, Any] = {
            "returncode": result.returncode,
            "stdout": result.stdout[-8000:],
            "stderr": result.stderr[-4000:],
            "gpu": gpu_spec,
            "measured": True,
        }
        if result.returncode != 0:
            payload["error"] = f"modal run failed (exit {result.returncode})"
        return payload


def plane_for(name: str, **kwargs: Any) -> ExecutionPlane:
    if name == "local":
        return LocalExecutionPlane()
    if name == "modal":
        gpu = kwargs.pop("gpu", "L4")
        return ModalExecutionPlane(gpu=gpu, **kwargs)
    raise ValueError(f"unknown execution plane {name!r}; have: local, modal")


__all__ = [
    "ExecutionPlane",
    "JobSpec",
    "LocalExecutionPlane",
    "ModalExecutionPlane",
    "RemoteJob",
    "plane_for",
]
