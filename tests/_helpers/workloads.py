"""Workload builders: canonical :class:`WorkloadSpec` objects for simulation tests."""

from __future__ import annotations

from paretoplanner.workload import Stage, TrafficProfile, WorkloadSpec
from tests._helpers.paths import example_path

#: The model arch most simulation tests price: 7B-class, GQA with 4 KV heads.
DEFAULT_MODEL: str = "Qwen/Qwen2.5-7B"


def make_workload(
    *,
    name: str = "test-workload",
    model: str = DEFAULT_MODEL,
    input_tokens: int = 512,
    output_tokens: int = 128,
    concurrency: int = 1,
    arrival_rate_rps: float = 1.0,
) -> WorkloadSpec:
    """Build a :class:`WorkloadSpec` in memory without touching YAML.

    Args:
        name: Workload name recorded on emitted records.
        model: Model identifier; defaults to a preset the engine knows.
        input_tokens: Prompt length, in tokens.
        output_tokens: Generated length, in tokens.
        concurrency: Batch size.
        arrival_rate_rps: Offered load, in requests per second.

    Returns:
        A validated :class:`WorkloadSpec`.
    """
    return WorkloadSpec(
        name=name,
        profile="single",
        stages=[Stage(name="serving", kind="serving", model=model)],
        traffic=TrafficProfile(
            input_tokens_min=input_tokens,
            input_tokens_max=input_tokens,
            output_tokens=output_tokens,
            concurrency=concurrency,
            arrival_rate_rps=arrival_rate_rps,
        ),
    )


def example_workload(name: str = "quickscale-rag.yaml") -> WorkloadSpec:
    """Load a shipped example workload (for tests that exercise the workload loader).

    Args:
        name: File name inside ``examples/``.

    Returns:
        A validated :class:`WorkloadSpec`.

    Raises:
        FileNotFoundError: When the example does not exist.
    """
    return WorkloadSpec.from_yaml(example_path(name))


__all__ = ["DEFAULT_MODEL", "example_workload", "make_workload"]
