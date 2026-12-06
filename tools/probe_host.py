#!/usr/bin/env python3
"""Probe the real host configuration: this Apple Silicon machine and any connected iPhone.

Emits one JSON object on stdout with *measured* values (unified-memory size, GPU working set, memory
bandwidth, NVMe read bandwidth) and the probed identity of a connected iPhone. Nothing here is a
datasheet copy — the bandwidth numbers come from a live benchmark and the NVMe number bypasses the
OS page cache with ``F_NOCACHE``.

Used by ``tests/test_real_probe_e2e.py``; also runnable directly::

    python tools/probe_host.py
"""

from __future__ import annotations

import fcntl
import json
import os
import platform
import subprocess
import sys
import time


def probe_apple_host() -> dict:
    """Measured unified-memory and NVMe numbers for this Apple Silicon host.

    Values that cannot be read are reported as ``None`` (with the reason in ``mlx_error``) rather than
    a fabricated ``0``, so a caller can tell "not measured" from "measured as zero".
    """
    memsize = _sysctl("hw.memsize")
    out: dict = {
        "kind": "apple_host",
        "machine": platform.machine(),
        "chip": _sysctl("machdep.cpu.brand_string") or _sysctl("hw.model") or None,
        # `hw.memsize` is a byte count; None when the sysctl is unreadable (never 0.0).
        "ram_gb": round(int(memsize) / 1e9, 2) if memsize.isdigit() else None,
    }
    try:
        import mlx.core as mx

        info = dict(mx.device_info())
        memory_size = info.get("memory_size")
        working_set = info.get("max_recommended_working_set_size")
        out["mlx_available"] = True
        out["device_name"] = info.get("device_name", "")
        out["architecture"] = info.get("architecture", "")
        # Missing keys report None, never a fabricated 0.0 (no silent defaults).
        out["memory_size_gb"] = round(memory_size / 1e9, 2) if memory_size else None
        out["gpu_working_set_gb"] = round(working_set / 1e9, 2) if working_set else None
        out["usable_fraction_measured"] = (
            round(working_set / memory_size, 4) if memory_size and working_set else None
        )
        out["unified_bandwidth_gbs"] = _mlx_bandwidth_gbs()
    except Exception as exc:  # pragma: no cover - mlx is an optional probe extra
        out["mlx_available"] = False
        out["mlx_error"] = f"{type(exc).__name__}: {exc}"
    out["nvme_read_gbs"] = _nvme_read_gbs()
    return out


def probe_connected_iphone() -> dict | None:
    """Identity of a USB-connected iPhone, or ``None``. Memory is a vendor claim by model id."""
    product_type = _ideviceinfo("ProductType")
    if not product_type:
        return None
    # iPhone17,3 = iPhone 16 (base): A18, 8 GB unified. The value is a vendor_claim keyed by model.
    known_ram_gb = {
        "iPhone17,3": 8.0,  # iPhone 16
        "iPhone17,4": 8.0,  # iPhone 16 Plus
        "iPhone17,1": 8.0,  # iPhone 16 Pro
        "iPhone17,2": 8.0,  # iPhone 16 Pro Max
        "iPhone16,1": 8.0,  # iPhone 15 Pro
    }
    return {
        "kind": "iphone",
        "product_type": product_type,
        "hardware_model": _ideviceinfo("HardwareModel"),
        "hardware_platform": _ideviceinfo("HardwarePlatform"),
        "product_version": _ideviceinfo("ProductVersion"),
        "cpu_architecture": _ideviceinfo("CPUArchitecture"),
        "ram_gb": known_ram_gb.get(product_type),
        "ram_provenance": "vendor_claim" if product_type in known_ram_gb else "unverified",
        "runtime": "mlx (mlx-swift) / Metal",
        "measured": False,  # identity probed; on-device bandwidth not measured from the host
    }


def _mlx_bandwidth_gbs() -> float:
    """Measured unified-memory bandwidth from a large fp32 vector add (2 reads + 1 write)."""
    import mlx.core as mx

    n = 64 * 1024 * 1024  # 64M fp32 = 256 MB per array
    a = mx.ones((n,), dtype=mx.float32)
    b = mx.ones((n,), dtype=mx.float32)
    mx.eval(a, b)
    for _ in range(3):
        mx.eval(a + b)
    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        mx.eval(a + b)
    dt = time.perf_counter() - t0
    return round((n * 4 * 3 * reps) / dt / 1e9, 1)


def _nvme_read_gbs(size_gib: int = 1) -> float:
    """Measured NVMe read bandwidth, cache-bypassed with ``F_NOCACHE``."""
    path = "/tmp/pp_host_nvme_probe.bin"
    blk = 1024 * 1024
    with open(path, "wb") as fh:
        for _ in range(size_gib * 1024):
            fh.write(b"\0" * blk)
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        t0 = time.perf_counter()
        total = 0
        while True:
            chunk = os.read(fd, blk)
            if not chunk:
                break
            total += len(chunk)
        dt = time.perf_counter() - t0
    finally:
        os.close(fd)
        os.unlink(path)
    return round(total / dt / 1e9, 2)


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(
            ["sysctl", "-n", key], capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except Exception:
        return ""


def _ideviceinfo(key: str) -> str:
    try:
        return subprocess.run(
            ["ideviceinfo", "-k", key], capture_output=True, text=True, timeout=15
        ).stdout.strip()
    except Exception:
        return ""


def probe_host() -> dict:
    """The full host report: this Mac plus any connected iPhone."""
    report = {"apple_host": probe_apple_host()}
    phone = probe_connected_iphone()
    report["iphone"] = phone
    return report


def main() -> int:
    print(json.dumps(probe_host(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
