#!/usr/bin/env python3
"""Live WAN gateway probe: measures RTT and bulk transfer bandwidth -> ``WanLink``.

Hits the Qovery-deployed data-plane gateway (``/health`` for steady-state RTT/TTFB and
``/probe-bytes?mb=<N>`` for bulk payload throughput) and returns a validated
:class:`~paretoplanner.environments.WanLink` with ``provenance="measured"``.

Usage::

    uv run python tools/probe_wan_gateway.py --base-url https://<qovery-gateway> --payload-mb 10
"""

from __future__ import annotations

import argparse
import json
import ssl
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from paretoplanner.environments.hybrid import WanLink

_BYTES_PER_MB = 1_000_000
_BYTES_PER_GB = 1_000_000_000


class WanProbeError(RuntimeError):
    """Named fail-closed error raised when the WAN gateway probe cannot verify a link."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {message}")


@dataclass(frozen=True)
class HttpProbeSample:
    """Single HTTP timing and byte-count measurement from :class:`HttpTransport`."""

    status_code: int
    body_bytes: int
    ttfb_ms: float
    total_ms: float


class HttpTransport(Protocol):
    """HTTP transport abstraction for deterministic offline testing (SOLID DIP)."""

    def get(self, url: str, *, timeout_s: float) -> HttpProbeSample:
        """Issue an HTTP GET to ``url`` and return status, byte length, TTFB, and total ms."""
        ...


class UrllibHttpTransport:
    """Default :class:`HttpTransport` using :mod:`urllib.request`."""

    def __init__(self, *, verify_tls: bool = True) -> None:
        self._ctx = None if verify_tls else ssl._create_unverified_context()

    def get(self, url: str, *, timeout_s: float) -> HttpProbeSample:
        """Fetch ``url`` and measure TTFB (response open) and full-body download elapsed ms."""
        req = urllib.request.Request(url, method="GET")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, context=self._ctx, timeout=timeout_s) as resp:
                ttfb_ms = (time.perf_counter() - t0) * 1000.0
                data = resp.read()
                total_ms = (time.perf_counter() - t0) * 1000.0
                return HttpProbeSample(
                    status_code=int(getattr(resp, "status", 200)),
                    body_bytes=len(data),
                    ttfb_ms=ttfb_ms,
                    total_ms=total_ms,
                )
        except urllib.error.HTTPError as exc:
            raise WanProbeError("wan_http_error", f"{url} returned HTTP {exc.code}") from exc
        except Exception as exc:
            raise WanProbeError("wan_unreachable", f"{url} failed: {exc}") from exc


@dataclass(frozen=True)
class WanProbeReport:
    """Detailed WAN probe result wrapping the validated :class:`WanLink`."""

    base_url: str
    median_health_ttfb_ms: float
    bulk_payload_bytes: int
    bulk_elapsed_ms: float
    wan_transfer_gbps: float
    wan_link: WanLink


def _validate_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        raise WanProbeError(
            "invalid_base_url", f"base_url must start with http:// or https://, got {base_url!r}"
        )
    return cleaned


def probe_wan_gateway(
    base_url: str,
    *,
    payload_mb: int = 10,
    rtt_samples: int = 3,
    usd_per_gb: float = 0.09,
    timeout_s: float = 30.0,
    verify_tls: bool = True,
    transport: HttpTransport | None = None,
) -> WanProbeReport:
    """Measure live gateway RTT/TTFB and bulk download bandwidth, returning :class:`WanProbeReport`.

    Args:
        base_url: Gateway origin (for example ``https://zb5303755-ze47ac9df-gtw.zca841880.llvm.sh``).
        payload_mb: Bulk payload size in decimal MB (``[1, 50]``) requested from ``/probe-bytes``.
        rtt_samples: Number of ``/health`` probes to take for median latency (``>= 1``).
        usd_per_gb: Cloud egress tariff (``vendor_claim``, USD per GB, ``>= 0``).
        timeout_s: Per-request timeout in seconds (``> 0``).
        verify_tls: Whether to verify TLS certificates when using default transport.
        transport: Optional :class:`HttpTransport` override for unit testing.

    Returns:
        :class:`WanProbeReport` with a ``WanLink(provenance="measured")``.
    """
    if not 1 <= payload_mb <= 50:
        raise ValueError(f"payload_mb must be in [1, 50], got {payload_mb!r}")
    if rtt_samples < 1:
        raise ValueError(f"rtt_samples must be >= 1, got {rtt_samples!r}")
    if usd_per_gb < 0:
        raise ValueError(f"usd_per_gb must be >= 0, got {usd_per_gb!r}")
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")

    origin = _validate_base_url(base_url)
    client = transport or UrllibHttpTransport(verify_tls=verify_tls)

    ttfb_samples: list[float] = []
    for _ in range(rtt_samples):
        sample = client.get(f"{origin}/health", timeout_s=timeout_s)
        if sample.status_code != 200:
            raise WanProbeError(
                "wan_health_failed", f"/health returned status {sample.status_code}"
            )
        ttfb_samples.append(sample.ttfb_ms)

    median_ttfb_ms = round(float(statistics.median(ttfb_samples)), 3)

    bulk = client.get(f"{origin}/probe-bytes?mb={payload_mb}", timeout_s=timeout_s)
    if bulk.status_code != 200:
        raise WanProbeError(
            "wan_bulk_failed", f"/probe-bytes returned status {bulk.status_code}"
        )
    if bulk.body_bytes <= 0 or bulk.total_ms <= 0:
        raise WanProbeError(
            "wan_empty_payload",
            f"/probe-bytes returned body_bytes={bulk.body_bytes}, total_ms={bulk.total_ms}",
        )

    gbps = round((bulk.body_bytes / (bulk.total_ms / 1000.0)) / _BYTES_PER_GB, 6)
    link = WanLink(
        wan_rtt_ms=median_ttfb_ms,
        wan_transfer_gbps=gbps,
        wan_usd_per_gb=usd_per_gb,
        provenance="measured",
    )
    return WanProbeReport(
        base_url=origin,
        median_health_ttfb_ms=median_ttfb_ms,
        bulk_payload_bytes=bulk.body_bytes,
        bulk_elapsed_ms=round(bulk.total_ms, 3),
        wan_transfer_gbps=gbps,
        wan_link=link,
    )


def measure_wan_link(
    base_url: str,
    *,
    payload_mb: int = 10,
    rtt_samples: int = 3,
    usd_per_gb: float = 0.09,
    timeout_s: float = 30.0,
    verify_tls: bool = True,
    transport: HttpTransport | None = None,
) -> WanLink:
    """Measure live gateway RTT + bulk throughput and return a validated :class:`WanLink`."""
    return probe_wan_gateway(
        base_url,
        payload_mb=payload_mb,
        rtt_samples=rtt_samples,
        usd_per_gb=usd_per_gb,
        timeout_s=timeout_s,
        verify_tls=verify_tls,
        transport=transport,
    ).wan_link


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure WAN RTT and bulk GB/s against a gateway")
    parser.add_argument("--base-url", required=True, help="Gateway URL (https://...)")
    parser.add_argument("--payload-mb", type=int, default=10, help="Payload size in decimal MB")
    parser.add_argument("--rtt-samples", type=int, default=3, help="Number of /health samples")
    parser.add_argument("--usd-per-gb", type=float, default=0.09, help="Egress price USD/GB")
    parser.add_argument("--insecure", action="store_true", help="Disable TLS verification")
    args = parser.parse_args(argv)

    report = probe_wan_gateway(
        args.base_url,
        payload_mb=args.payload_mb,
        rtt_samples=args.rtt_samples,
        usd_per_gb=args.usd_per_gb,
        verify_tls=not args.insecure,
    )
    print(
        json.dumps(
            {
                "base_url": report.base_url,
                "median_health_ttfb_ms": report.median_health_ttfb_ms,
                "bulk_payload_bytes": report.bulk_payload_bytes,
                "bulk_elapsed_ms": report.bulk_elapsed_ms,
                "wan_link": report.wan_link.model_dump(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
