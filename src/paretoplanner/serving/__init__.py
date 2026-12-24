"""Serving adapters (vLLM and SGLang): LaunchSpec generation, sweep grids, benchmark parsing.

The adapters are complete and offline-testable: ``serve_command`` maps a config
dict to exact engine CLI flags and ``launch`` returns a frozen ``LaunchSpec``;
``parse_bench_json`` turns a ``vllm bench serve`` output file into planner
``Metrics``; ``sweep_grid`` generates the Phase-0 parameter grid. What the
adapters do not do is run the GPU themselves — execution goes through an
injected runner (a modal app or a local subprocess), which is the
dependency-inversion the ports contract encodes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

from paretoplanner.evidence import Metrics, estimate_opex_cost
from paretoplanner.ports import (
    LaunchSpec,  # noqa: F401 - re-exported L2/L3 launch blueprint
    ServingPort,  # noqa: F401 - re-exported contract for adapter authors
)

# vLLM config keys -> serve flags, with value coercion. Keys outside this
# table are rejected rather than passed through: an unmapped knob silently
# ignored by serve is exactly the kind of drift the evidence schema exists to
# prevent.
_FLAG_MAP: dict[str, tuple[str, type]] = {
    "model": ("model", str),  # positional, handled specially
    "max_num_seqs": ("max-num-seqs", int),
    "max_num_batched_tokens": ("max-num-batched-tokens", int),
    "max_model_len": ("max-model-len", int),
    "gpu_memory_utilization": ("gpu-memory-utilization", float),
    "block_size": ("block-size", int),
    "enable_prefix_caching": ("enable-prefix-caching", bool),
    "disable_prefix_caching": ("disable-prefix-caching", bool),
    "enable_chunked_prefill": ("enable-chunked-prefill", bool),
    "kv_cache_dtype": ("kv-cache-dtype", str),
    "dtype": ("dtype", str),
    "quantization": ("quantization", str),
    "tensor_parallel_size": ("tensor-parallel-size", int),
    "pipeline_parallel_size": ("pipeline-parallel-size", int),
    "enforce_eager": ("enforce-eager", bool),
    "swap_space": ("swap-space", int),
    "cpu_offload_gb": ("cpu-offload-gb", float),
    "speculative_model": ("speculative-model", str),
    "num_speculative_tokens": ("num-speculative-tokens", int),
    "served_model_name": ("served-model-name", str),
    "port": ("port", int),
    "host": ("host", str),
}

_BOOL_FLAGS = {
    "enable_prefix_caching",
    "disable_prefix_caching",
    "enable_chunked_prefill",
    "enforce_eager",
}


class ConfigError(ValueError):
    """Unknown or mistyped serving config key — fail loud, never pass through."""


@dataclass(frozen=True)
class SweepCell:
    """One point of the sweep grid: a complete vLLM config."""

    config: dict[str, Any]

    @property
    def id(self) -> str:
        return "-".join(f"{k}={v}" for k, v in sorted(self.config.items()))


class VllmServingAdapter:
    """ServingPort implementation for vLLM. Engine id: ``vllm``."""

    engine = "vllm"

    def __init__(self, runner: Any | None = None):
        # runner: optional injected callable(config) -> dict (the execution
        # plane). Injection keeps the adapter pure and the GPU boundary
        # explicit; without one the adapter generates and validates configs.
        self.runner = runner

    # -- ServingPort -------------------------------------------------------

    default_image: str = "vllm/vllm-openai:latest"
    default_port: int = 8000

    def launch(
        self,
        config: dict[str, Any],
        *,
        image: str | None = None,
        env: dict[str, str] | None = None,
        volumes: dict[str, str] | None = None,
        target_key: str | None = None,
    ) -> LaunchSpec:
        """Build a runtime-agnostic :class:`LaunchSpec` for ``vllm serve``. Pure: no side effects."""
        argv = self.serve_command(config)
        if target_key is not None:
            from paretoplanner.targets import resolve as resolve_target

            resolution = resolve_target(target_key, self.engine)
            if not resolution.compatible:
                raise ConfigError(
                    f"target {target_key!r} is incompatible with engine {self.engine!r}: "
                    f"{resolution.reason}"
                )
        tp = int(config.get("tensor_parallel_size", 1))
        pp = int(config.get("pipeline_parallel_size", 1))
        if tp < 1 or pp < 1:
            raise ConfigError(
                f"tensor_parallel_size ({tp}) and pipeline_parallel_size ({pp}) must be >= 1"
            )
        port = int(config.get("port", self.default_port))
        return LaunchSpec(
            engine=self.engine,
            image=image if image is not None else self.default_image,
            argv=tuple(argv),
            env=dict(env or {}),
            ports=(port,),
            gpu_request=tp * pp,
            volumes=dict(volumes or {}),
            target_key=target_key,
        )

    def run(self, workload: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.runner is None:
            raise RuntimeError(
                "VllmServingAdapter has no runner injected; construct with "
                "VllmServingAdapter(runner=<modal plane or subprocess runner>) "
                "to execute on a device"
            )
        return self.runner(config or workload)

    def shutdown(self) -> None:
        return None

    # -- config -> argv ------------------------------------------------------

    @staticmethod
    def serve_command(config: dict[str, Any]) -> list[str]:
        unknown = set(config) - set(_FLAG_MAP)
        if unknown:
            raise ConfigError(
                f"unknown vLLM config keys {sorted(unknown)}; known: {sorted(_FLAG_MAP)}"
            )
        argv = ["vllm", "serve"]
        if "model" in config:
            model_val = config["model"]
            if not isinstance(model_val, str) or not model_val.strip():
                raise ConfigError(f"model expects non-empty str, got {model_val!r}")
            argv.append(model_val)
        for key, (flag, cast) in _FLAG_MAP.items():
            if key not in config or key == "model":
                continue
            value = config[key]
            if key in _BOOL_FLAGS:
                if value is True:
                    argv.append(f"--{flag}")
                elif value is not False:
                    raise ConfigError(f"{key} must be a bool, got {value!r}")
                continue
            if cast is str and (not isinstance(value, str) or not value.strip()):
                raise ConfigError(f"{key} expects non-empty str, got {value!r}")
            if cast in (int, float) and isinstance(value, bool):
                raise ConfigError(f"{key} expects {cast.__name__}, got bool {value!r}")
            if cast is int and isinstance(value, float):
                raise ConfigError(f"{key} expects int, got float {value!r}")
            try:
                argv.extend([f"--{flag}", str(cast(value))])
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"{key}={value!r} is not coercible to {cast.__name__}") from exc
        return argv


def sweep_grid(
    base_config: dict[str, Any],
    *,
    gpu_memory_utilization: list[float] = (0.85, 0.92),
    max_num_seqs: list[int] = (16, 32, 64),
    max_num_batched_tokens: list[int] = (2048, 8192),
    enable_prefix_caching: list[bool] = (True, False),
) -> list[SweepCell]:
    """The Phase-0 sweep: base config crossed with the knobs that matter for
    the Quality-Cost-Latency frontier. Grids stay small on purpose — each cell
    is a real GPU run with a real price tag."""
    axes = [
        [("gpu_memory_utilization", v) for v in gpu_memory_utilization],
        [("max_num_seqs", v) for v in max_num_seqs],
        [("max_num_batched_tokens", v) for v in max_num_batched_tokens],
        [("enable_prefix_caching", v) for v in enable_prefix_caching],
    ]
    cells: list[SweepCell] = []
    for combo in product(*axes):
        config = dict(base_config)
        config.update(dict(combo))
        cells.append(SweepCell(config=config))
    return cells


def parse_bench_json(bench_output: dict[str, Any]) -> Metrics:
    """``vllm bench serve`` JSON -> planner Metrics.

    Handles both the aggregate-only and per-percentile output shapes; missing
    fields stay None rather than being invented.
    """

    def pick(*keys: str) -> float | None:
        for key in keys:
            value = bench_output.get(key)
            if value is not None:
                return float(value)
        return None

    return Metrics(
        ttft_p50_ms=pick("median_ttft_ms", "mean_ttft_ms"),
        ttft_p95_ms=pick("p95_ttft_ms"),
        itl_p50_ms=pick("median_itl_ms", "mean_itl_ms"),
        itl_p95_ms=pick("p95_itl_ms"),
        tok_s_per_gpu=pick("output_throughput", "request_throughput"),
    )


def metrics_from_bench_file(path: str | Path) -> Metrics:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_bench_json(data)


def cost_from_bench(
    bench_output: dict[str, Any],
    usd_per_hour: float,
    *,
    price_table_version: str,
):
    """Measured throughput -> $/1M tokens via the versioned price table."""
    tok_s = bench_output.get("output_throughput") or bench_output.get("request_throughput")
    if not tok_s:
        raise ValueError("bench output has no throughput field; cannot price honestly")
    return estimate_opex_cost(usd_per_hour, float(tok_s), price_table_version=price_table_version)


_SGLANG_FLAG_MAP: dict[str, tuple[str, type]] = {
    "model": ("model-path", str),
    "tp_size": ("tp-size", int),
    "dp_size": ("dp-size", int),
    "mem_fraction_static": ("mem-fraction-static", float),
    "max_running_requests": ("max-running-requests", int),
    "max_total_tokens": ("max-total-tokens", int),
    "context_length": ("context-length", int),
    "chunked_prefill_size": ("chunked-prefill-size", int),
    "quantization": ("quantization", str),
    "kv_cache_dtype": ("kv-cache-dtype", str),
    "dtype": ("dtype", str),
    "disable_radix_cache": ("disable-radix-cache", bool),
    "enable_torch_compile": ("enable-torch-compile", bool),
    "speculative_algorithm": ("speculative-algorithm", str),
    "speculative_num_steps": ("speculative-num-steps", int),
    "speculative_draft_model_path": ("speculative-draft-model-path", str),
    "served_model_name": ("served-model-name", str),
    "port": ("port", int),
    "host": ("host", str),
}

_SGLANG_BOOL_FLAGS = {
    "disable_radix_cache",
    "enable_torch_compile",
}


class SglangServingAdapter:
    """ServingPort implementation for SGLang. Engine id: ``sglang``.

    Differs from :class:`VllmServingAdapter` only in its flag table, default container image,
    and default port. Rejects unmapped knobs loudly with :class:`ConfigError`.
    """

    engine = "sglang"
    default_image: str = "lmsysorg/sglang:latest"
    default_port: int = 30000

    def __init__(self, runner: Any | None = None):
        self.runner = runner

    def launch(
        self,
        config: dict[str, Any],
        *,
        image: str | None = None,
        env: dict[str, str] | None = None,
        volumes: dict[str, str] | None = None,
        target_key: str | None = None,
    ) -> LaunchSpec:
        """Build a runtime-agnostic :class:`LaunchSpec` for ``sglang.launch_server``."""
        argv = self.serve_command(config)
        if target_key is not None:
            from paretoplanner.targets import resolve as resolve_target

            resolution = resolve_target(target_key, self.engine)
            if not resolution.compatible:
                raise ConfigError(
                    f"target {target_key!r} is incompatible with engine {self.engine!r}: "
                    f"{resolution.reason}"
                )
        tp = int(config.get("tp_size", 1))
        dp = int(config.get("dp_size", 1))
        if tp < 1 or dp < 1:
            raise ConfigError(f"tp_size ({tp}) and dp_size ({dp}) must be >= 1")
        port = int(config.get("port", self.default_port))
        return LaunchSpec(
            engine=self.engine,
            image=image if image is not None else self.default_image,
            argv=tuple(argv),
            env=dict(env or {}),
            ports=(port,),
            gpu_request=tp * dp,
            volumes=dict(volumes or {}),
            target_key=target_key,
        )

    def run(self, workload: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.runner is None:
            raise RuntimeError(
                "SglangServingAdapter has no runner injected; construct with "
                "SglangServingAdapter(runner=<modal plane or subprocess runner>) "
                "to execute on a device"
            )
        return self.runner(config or workload)

    def shutdown(self) -> None:
        return None

    @staticmethod
    def serve_command(config: dict[str, Any]) -> list[str]:
        unknown = set(config) - set(_SGLANG_FLAG_MAP)
        if unknown:
            raise ConfigError(
                f"unknown SGLang config keys {sorted(unknown)}; known: {sorted(_SGLANG_FLAG_MAP)}"
            )
        argv = ["python3", "-m", "sglang.launch_server"]
        for key, (flag, cast) in _SGLANG_FLAG_MAP.items():
            if key not in config:
                continue
            value = config[key]
            if key in _SGLANG_BOOL_FLAGS:
                if value is True:
                    argv.append(f"--{flag}")
                elif value is not False:
                    raise ConfigError(f"{key} expects bool, got {value!r}")
                continue
            if cast is str and (not isinstance(value, str) or not value.strip()):
                raise ConfigError(f"{key} expects non-empty str, got {value!r}")
            if cast in (int, float) and isinstance(value, bool):
                raise ConfigError(f"{key} expects {cast.__name__}, got bool {value!r}")
            if cast is int and isinstance(value, float):
                raise ConfigError(f"{key} expects int, got float {value!r}")
            try:
                coerced = cast(value)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"{key} expects {cast.__name__}, got {value!r}") from exc
            argv.extend([f"--{flag}", str(coerced)])
        return argv


__all__ = [
    "ConfigError",
    "LaunchSpec",
    "SglangServingAdapter",
    "SweepCell",
    "VllmServingAdapter",
    "cost_from_bench",
    "metrics_from_bench_file",
    "parse_bench_json",
    "sweep_grid",
]
