"""Offline unit tests for tools/probe_wan_gateway.py (injected HttpTransport, no network)."""

from __future__ import annotations

import importlib.util
import sys

import pytest

from paretoplanner.environments import WanLink
from tests._helpers.paths import REPO_ROOT

pytestmark = pytest.mark.unit

ROOT = REPO_ROOT
_spec = importlib.util.spec_from_file_location(
    "probe_wan_gateway", ROOT / "tools" / "probe_wan_gateway.py"
)
probe_wan = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules[_spec.name] = probe_wan
_spec.loader.exec_module(probe_wan)


class _FakeHttpTransport:
    def __init__(self, responses: dict[str, list[object]]) -> None:
        self._responses = {k: list(v) for k, v in responses.items()}
        self.urls: list[str] = []

    def get(self, url: str, *, timeout_s: float):
        self.urls.append(url)
        for suffix, queue in self._responses.items():
            if url.endswith(suffix):
                return queue.pop(0)
        raise AssertionError(f"unexpected URL {url}")


def test_measure_wan_link_hand_arithmetic_from_mocked_samples():
    # 3 /health samples with TTFB 360, 350, 355 ms -> median = 355.0 ms.
    # 10 MB = 10_000_000 bytes in 2500.0 ms (2.5 s) -> 4_000_000 B/s = 0.004 GB/s.
    transport = _FakeHttpTransport(
        {
            "/health": [
                probe_wan.HttpProbeSample(
                    status_code=200, body_bytes=42, ttfb_ms=360.0, total_ms=361.0
                ),
                probe_wan.HttpProbeSample(
                    status_code=200, body_bytes=42, ttfb_ms=350.0, total_ms=351.0
                ),
                probe_wan.HttpProbeSample(
                    status_code=200, body_bytes=42, ttfb_ms=355.0, total_ms=356.0
                ),
            ],
            "/probe-bytes?mb=10": [
                probe_wan.HttpProbeSample(
                    status_code=200, body_bytes=10_000_000, ttfb_ms=400.0, total_ms=2500.0
                ),
            ],
        }
    )

    link = probe_wan.measure_wan_link(
        "https://gateway.example.com/", payload_mb=10, rtt_samples=3, transport=transport
    )
    assert isinstance(link, WanLink)
    assert link.wan_rtt_ms == pytest.approx(355.0)
    assert link.wan_transfer_gbps == pytest.approx(0.004)
    assert link.provenance == "measured"


def test_probe_wan_gateway_validates_inputs_and_fails_closed():
    with pytest.raises(probe_wan.WanProbeError, match="invalid_base_url"):
        probe_wan.measure_wan_link("ftp://bad.example.com")
    with pytest.raises(ValueError, match="payload_mb"):
        probe_wan.measure_wan_link("https://ok.example.com", payload_mb=0)

    bad_health = _FakeHttpTransport(
        {
            "/health": [
                probe_wan.HttpProbeSample(
                    status_code=503, body_bytes=0, ttfb_ms=10.0, total_ms=10.0
                )
            ]
        }
    )
    with pytest.raises(probe_wan.WanProbeError, match="wan_health_failed"):
        probe_wan.measure_wan_link("https://ok.example.com", rtt_samples=1, transport=bad_health)

    empty_bulk = _FakeHttpTransport(
        {
            "/health": [
                probe_wan.HttpProbeSample(
                    status_code=200, body_bytes=10, ttfb_ms=20.0, total_ms=21.0
                )
            ],
            "/probe-bytes?mb=5": [
                probe_wan.HttpProbeSample(
                    status_code=200, body_bytes=0, ttfb_ms=20.0, total_ms=20.0
                )
            ],
        }
    )
    with pytest.raises(probe_wan.WanProbeError, match="wan_empty_payload"):
        probe_wan.measure_wan_link(
            "https://ok.example.com", payload_mb=5, rtt_samples=1, transport=empty_bulk
        )
