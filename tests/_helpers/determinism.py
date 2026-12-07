"""Determinism helpers: frozen clocks, fixed seeds and rerun-stability assertions.

The engine already guarantees byte-identical reruns (``deterministic_id(...)`` plus
``created_at=0.0``). These helpers make that property *assertable* in any test, and stop the suite
from depending on wall-clock time, ambient RNG state or host-specific ordering.
"""

from __future__ import annotations

import contextlib
import json
import random
from collections.abc import Callable, Iterator, Sequence
from typing import Any, TypeVar

T = TypeVar("T")


@contextlib.contextmanager
def frozen_clock(monkeypatch: Any, *, epoch: float = 1_700_000_000.0) -> Iterator[float]:
    """Freeze ``time.time`` and ``time.monotonic`` for the duration of the block.

    Args:
        monkeypatch: The pytest ``monkeypatch`` fixture (never construct one by hand).
        epoch: The wall-clock value every ``time.time()`` call will return.

    Yields:
        The frozen epoch, so a test can assert against the same value it installed.
    """
    ticks = iter(float(epoch + i) for i in range(1_000_000))
    monkeypatch.setattr("time.time", lambda: epoch)
    monkeypatch.setattr("time.monotonic", lambda: next(ticks))
    yield epoch


def seeded_random(seed: int = 0) -> random.Random:
    """Return a dedicated :class:`random.Random` rather than mutating global RNG state.

    Args:
        seed: Seed for the generator.

    Returns:
        An isolated generator, so one test cannot perturb another through ``random``.
    """
    return random.Random(seed)


def seeded_numpy(seed: int = 0) -> Any:
    """Return a seeded NumPy generator, or raise a skip-free ``RuntimeError`` when NumPy is absent.

    NumPy arrives only via optional extras (``kernel-*``, ``edge``). Tests that need it should mark
    themselves ``@pytest.mark.requires("numpy")`` and skip, rather than this helper hiding the gap.

    Args:
        seed: Seed for the generator.

    Returns:
        ``numpy.random.default_rng(seed)``.

    Raises:
        ImportError: When NumPy is not installed.
    """
    import numpy as np  # imported lazily: NumPy is an optional extra

    return np.random.default_rng(seed)


def canonical_digest(payload: Any) -> str:
    """A stable digest of a JSON-serialisable payload (used for golden assertions).

    Args:
        payload: Any structure made of dicts, lists, strings, numbers and Pydantic models.

    Returns:
        The first 16 hex characters of the SHA-256 of the canonical JSON.
    """
    import hashlib

    def _default(obj: Any) -> Any:
        dump = getattr(obj, "model_dump", None)
        return dump(mode="json") if callable(dump) else str(obj)

    text = json.dumps(payload, sort_keys=True, default=_default)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def assert_deterministic_rerun(
    produce: Callable[[], Sequence[Any]],
    *,
    runs: int = 2,
    label: str = "output",
) -> str:
    """Assert that ``produce()`` yields byte-identical output on repeated calls.

    Args:
        produce: A zero-argument callable returning the records (or any Pydantic models) to compare.
        runs: How many times to call it (``>= 2``; three catches an ordering bug that two hides).
        label: Human label used in the failure message.

    Returns:
        The canonical digest, so a caller can pin it as a golden value.

    Raises:
        AssertionError: When two runs differ, naming the first differing record index.
        ValueError: When ``runs < 2``.
    """
    if runs < 2:
        raise ValueError(f"runs must be >= 2, got {runs}")

    digests: list[str] = []
    serialised: list[list[Any]] = []
    for _ in range(runs):
        records = list(produce())
        payload = [r.model_dump(mode="json") if hasattr(r, "model_dump") else r for r in records]
        serialised.append(payload)
        digests.append(canonical_digest(payload))

    if len(set(digests)) != 1:
        first = serialised[0]
        for idx, other in enumerate(serialised[1:], start=1):
            if other != first:
                for rec_idx, (left, right) in enumerate(zip(first, other, strict=False)):
                    if left != right:
                        raise AssertionError(
                            f"{label} is not deterministic: run 0 vs run {idx} differ at record "
                            f"{rec_idx}\n  run0={left}\n  run{idx}={right}"
                        )
                raise AssertionError(
                    f"{label} is not deterministic: run 0 and run {idx} have different lengths "
                    f"({len(first)} vs {len(other)})"
                )
        raise AssertionError(f"{label} is not deterministic: digests {digests}")
    return digests[0]


__all__ = [
    "assert_deterministic_rerun",
    "canonical_digest",
    "frozen_clock",
    "seeded_numpy",
    "seeded_random",
]
