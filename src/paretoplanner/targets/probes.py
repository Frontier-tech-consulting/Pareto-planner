"""Live ISA probes: read the device, never claim a measurement.

A probe answers one question — *is there silicon on this host, and what does it
say it is?* — by calling the vendor SDK for that ISA: ``pynvml`` (CUDA),
``amdsmi`` (ROCm), ``dpctl`` (oneAPI/SYCL), MLX (Metal), ``qai-hub`` (NPU),
``wgpu`` (Vulkan), and the platform itself (CPU/AVX/NEON).

What a probe is NOT
-------------------
A probe is not a benchmark. It reads device facts (name, memory, driver) and
returns a ``DeviceInfo``. It deliberately cannot produce an ``EvidenceRecord``:
presence is not performance, and a "measured" record that only proves a driver
answered would be the exact provenance corruption the evidence schema exists to
prevent. :func:`device_info_from_probe` is the only bridge, and it returns a
``DeviceInfo`` — whose datasheet fields stay ``vendor_claim`` — never a record.

The trust it does carry
-----------------------
``ProbeResult.evidence`` is the trust level of the *observation*: ``measured``
when a vendor SDK read a device on this host, ``unverified`` when the SDK is
absent, unreachable, or only points at a remote workbench. That value is for the
caller to reason with; it is never copied onto a record's ``provenance``.
"""

from __future__ import annotations

import contextlib
import platform
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from paretoplanner.evidence import DeviceInfo, EvidenceStatus
from paretoplanner.targets.isa import ISA


@dataclass(frozen=True)
class ProbeResult:
    """What a live probe found. Device facts only — never an inference number."""

    isa: ISA
    sdk: str
    available: bool
    evidence: EvidenceStatus
    device: DeviceInfo | None = None
    details: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    @property
    def note(self) -> str:
        if not self.available:
            return f"{self.sdk} unavailable: {self.reason}"
        if self.device is None:
            return f"{self.sdk} present: {self.reason}"
        return f"{self.device.name} via {self.sdk} ({self.reason or 'ok'})"


def _unavailable(isa: ISA, sdk: str, reason: str) -> ProbeResult:
    return ProbeResult(
        isa=isa, sdk=sdk, available=False, evidence=EvidenceStatus.UNVERIFIED, reason=reason
    )


def _chip_name() -> str:
    if platform.system() == "Darwin":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.stdout.strip():
                return result.stdout.strip()
    return platform.processor() or platform.machine() or "cpu"


def probe_cuda() -> ProbeResult:
    """NVIDIA CUDA via NVML (``nvidia-ml-py``)."""
    try:
        import pynvml  # type: ignore[import-not-found]
    except ImportError:
        return _unavailable(ISA.CUDA, "pynvml", "not-installed")
    try:
        pynvml.nvmlInit()
        count = int(pynvml.nvmlDeviceGetCount())
        if count < 1:
            return _unavailable(ISA.CUDA, "pynvml", "no-device")
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        name = raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)
        raw_driver = pynvml.nvmlSystemGetDriverVersion()
        driver = raw_driver.decode() if isinstance(raw_driver, bytes) else str(raw_driver)
        total = int(pynvml.nvmlDeviceGetMemoryInfo(handle).total)
        return ProbeResult(
            isa=ISA.CUDA,
            sdk="pynvml",
            available=True,
            evidence=EvidenceStatus.MEASURED,
            device=DeviceInfo(
                vendor="nvidia",
                name=name,
                vram_gb=round(total / 1024**3, 1),
                status=EvidenceStatus.VENDOR_CLAIM,
            ),
            details={
                "driver": driver,
                "device_count": count,
            },
            reason="ok",
        )
    except Exception as exc:  # a probe reports, it never raises
        return _unavailable(ISA.CUDA, "pynvml", f"runtime-error: {exc}")
    finally:
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


def probe_rocm() -> ProbeResult:
    """AMD ROCm via AMD SMI (``amdsmi``, or the pip ``pyrsmi`` wrapper)."""
    try:
        import amdsmi  # type: ignore[import-not-found]
    except ImportError:
        return _probe_rocm_via_pyrsmi()
    try:
        amdsmi.amdsmi_init()
        handles = list(amdsmi.amdsmi_get_processor_handles())
        if not handles:
            return _unavailable(ISA.ROCM, "amdsmi", "no-device")
        handle = handles[0]
        asic = amdsmi.amdsmi_get_gpu_asic_info(handle)
        name = str(asic.get("market_name") or asic.get("device_id") or "amd-gpu")
        total = int(amdsmi.amdsmi_get_gpu_memory_total(handle, amdsmi.AmdSmiMemoryType.VRAM))
        return ProbeResult(
            isa=ISA.ROCM,
            sdk="amdsmi",
            available=True,
            evidence=EvidenceStatus.MEASURED,
            device=DeviceInfo(
                vendor="amd",
                name=name,
                vram_gb=round(total / 1024**3, 1),
                status=EvidenceStatus.VENDOR_CLAIM,
            ),
            details={"device_count": len(handles)},
            reason="ok",
        )
    except Exception as exc:
        return _unavailable(ISA.ROCM, "amdsmi", f"runtime-error: {exc}")
    finally:
        with contextlib.suppress(Exception):
            amdsmi.amdsmi_shut_down()


def _probe_rocm_via_pyrsmi() -> ProbeResult:
    """Fallback for the pip-installable ``pyrsmi`` package (``pyrsmi.rocml``)."""
    try:
        from pyrsmi import rocml  # type: ignore[import-not-found]
    except ImportError:
        return _unavailable(ISA.ROCM, "amdsmi", "not-installed")
    try:
        rocml.smi_initialize()
        if int(rocml.smi_get_device_count()) < 1:
            return _unavailable(ISA.ROCM, "pyrsmi", "no-device")
        name = str(rocml.smi_get_device_name(0))
        total = int(rocml.smi_get_device_memory_total(0, "VRAM"))
        return ProbeResult(
            isa=ISA.ROCM,
            sdk="pyrsmi",
            available=True,
            evidence=EvidenceStatus.MEASURED,
            device=DeviceInfo(
                vendor="amd",
                name=name,
                vram_gb=round(total / 1024**3, 1),
                status=EvidenceStatus.VENDOR_CLAIM,
            ),
            details={"device_count": int(rocml.smi_get_device_count())},
            reason="ok",
        )
    except Exception as exc:
        return _unavailable(ISA.ROCM, "pyrsmi", f"runtime-error: {exc}")
    finally:
        with contextlib.suppress(Exception):
            rocml.smi_shutdown()


def _oneapi_vendor(device: Any) -> str:
    """Map a dpctl device vendor onto the DeviceInfo vocabulary, failing closed."""
    raw = str(getattr(device, "vendor", "") or "").lower()
    if "intel" in raw:
        return "intel"
    if "nvidia" in raw:
        return "nvidia"
    if "amd" in raw or "advanced micro" in raw:
        return "amd"
    if "apple" in raw:
        return "apple"
    return "generic"


def probe_oneapi(expected_isa: ISA = ISA.ONEAPI) -> ProbeResult:
    """Intel oneAPI / SYCL via ``dpctl`` (Level Zero backend when present).

    ``dpctl`` can enumerate non-Intel devices (it is a SYCL runtime, not an
    Intel runtime), so the vendor is read from the device rather than assumed.
    ``expected_isa`` keeps ``probe_isa(ISA.SYCL)`` reporting SYCL, not oneAPI.
    """
    try:
        import dpctl  # type: ignore[import-not-found]
    except ImportError:
        return _unavailable(expected_isa, "dpctl", "not-installed")
    try:
        devices = list(dpctl.get_devices())
        if not devices:
            return _unavailable(expected_isa, "dpctl", "no-device")
        gpus = [d for d in devices if "gpu" in str(getattr(d, "device_type", "")).lower()]
        chosen = (gpus or devices)[0]
        memory = int(getattr(chosen, "global_mem_size", 0) or 0)
        return ProbeResult(
            isa=expected_isa,
            sdk="dpctl",
            available=True,
            evidence=EvidenceStatus.MEASURED,
            device=DeviceInfo(
                vendor=_oneapi_vendor(chosen),
                name=str(getattr(chosen, "name", "sycl-device")),
                vram_gb=round(memory / 1024**3, 1),
                status=EvidenceStatus.VENDOR_CLAIM,
            ),
            details={"device_count": len(devices), "gpu_count": len(gpus)},
            reason="ok",
        )
    except Exception as exc:
        return _unavailable(expected_isa, "dpctl", f"runtime-error: {exc}")


def probe_metal() -> ProbeResult:
    """Apple Metal via MLX, the runtime that can actually execute on it.

    Metal availability is queried, not assumed: an Intel Mac or a macOS VM can
    import MLX and still have no Metal device. ``mx.metal.is_available()`` is the
    surviving gate; ``mx.metal.device_info()`` is deprecated in favour of the
    top-level ``mx.device_info()``.
    """
    if platform.system() != "Darwin":
        return _unavailable(ISA.METAL, "mlx", "platform-unsupported")
    try:
        import mlx.core as mx  # type: ignore[import-not-found]
    except ImportError:
        return _unavailable(ISA.METAL, "mlx", "not-installed")

    is_available = getattr(getattr(mx, "metal", None), "is_available", None)
    if not callable(is_available):
        return _unavailable(ISA.METAL, "mlx", "cannot-verify-metal")
    try:
        if not is_available():
            return _unavailable(ISA.METAL, "mlx", "no-device")
        device_info = getattr(mx, "device_info", None)
        info = device_info() if callable(device_info) else {}
    except Exception as exc:
        return _unavailable(ISA.METAL, "mlx", f"runtime-error: {exc}")

    details = (
        {k: v for k, v in info.items() if isinstance(v, (str, int, float, bool))}
        if isinstance(info, dict)
        else {}
    )
    name = str(details.get("device_name") or details.get("name") or _chip_name())
    memory = details.get("memory_size") or details.get("memory") or 0
    return ProbeResult(
        isa=ISA.METAL,
        sdk="mlx",
        available=True,
        evidence=EvidenceStatus.MEASURED,
        device=DeviceInfo(
            vendor="apple",
            name=name,
            vram_gb=round(int(memory) / 1024**3, 1) if memory else 0.0,
            status=EvidenceStatus.VENDOR_CLAIM,
        ),
        details=details,
        reason="ok",
    )


def probe_npu() -> ProbeResult:
    """Qualcomm NPU via ``qai-hub``. The silicon is remote, so this stays unverified."""
    try:
        import qai_hub  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        return _unavailable(ISA.NPU, "qai-hub", "not-installed")
    # qai-hub submits to a Workbench device over the network; the SDK being
    # installed says nothing about a local NPU, so no device and no measured read.
    return ProbeResult(
        isa=ISA.NPU,
        sdk="qai-hub",
        available=True,
        evidence=EvidenceStatus.UNVERIFIED,
        device=None,
        reason="remote-workbench: SDK present, no local silicon to read",
    )


def probe_cpu(expected_isa: ISA | None = None) -> ProbeResult:
    """The host CPU. NEON on arm64, AVX on x86_64 — we are running on it.

    ``expected_isa`` lets ``probe_isa(ISA.AVX)`` answer honestly on an arm64
    host: the architecture must match, or the probe reports arch-unsupported
    rather than claiming the other ISA's silicon.
    """
    machine = platform.machine().lower()
    host_isa = ISA.NEON if machine in ("arm64", "aarch64") else ISA.AVX
    wanted = expected_isa or host_isa
    if wanted != host_isa:
        return _unavailable(wanted, "platform", f"arch-unsupported: host is {machine}")
    name = _chip_name()
    return ProbeResult(
        isa=wanted,
        sdk="platform",
        available=True,
        evidence=EvidenceStatus.MEASURED,
        device=DeviceInfo(vendor="generic", name=name, status=EvidenceStatus.VENDOR_CLAIM),
        details={"machine": machine, "system": platform.system()},
        reason="ok",
    )


def probe_vulkan() -> ProbeResult:
    """Vulkan via ``wgpu`` (wgpu-py)."""
    try:
        import wgpu  # type: ignore[import-not-found]
    except ImportError:
        return _unavailable(ISA.VULKAN, "wgpu", "not-installed")
    try:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        # request_adapter_sync returns None when no adapter matches; it does not
        # raise. Without this guard the probe would fabricate a MEASURED device.
        if adapter is None:
            return _unavailable(ISA.VULKAN, "wgpu", "no-device")
        info = getattr(adapter, "info", None)
        name = (
            str(info.get("device"))
            if isinstance(info, dict) and info.get("device")
            else "vulkan-device"
        )
        return ProbeResult(
            isa=ISA.VULKAN,
            sdk="wgpu",
            available=True,
            evidence=EvidenceStatus.MEASURED,
            device=DeviceInfo(vendor="generic", name=name, status=EvidenceStatus.VENDOR_CLAIM),
            details={"adapter": dict(info) if isinstance(info, dict) else {}},
            reason="ok",
        )
    except Exception as exc:
        return _unavailable(ISA.VULKAN, "wgpu", f"runtime-error: {exc}")


#: One probe per ISA. AVX/NEON are architecture-gated, oneAPI and SYCL share
#: dpctl (SYCL is the programming model dpctl enumerates) but keep their own ISA
#: label, and CPU is the ungated host probe.
PROBES: dict[ISA, Callable[[], ProbeResult]] = {
    ISA.CUDA: probe_cuda,
    ISA.ROCM: probe_rocm,
    ISA.ONEAPI: lambda: probe_oneapi(ISA.ONEAPI),
    ISA.SYCL: lambda: probe_oneapi(ISA.SYCL),
    ISA.METAL: probe_metal,
    ISA.NPU: probe_npu,
    ISA.VULKAN: probe_vulkan,
    ISA.AVX: lambda: probe_cpu(ISA.AVX),
    ISA.NEON: lambda: probe_cpu(ISA.NEON),
    ISA.CPU: probe_cpu,
}


def probe_isa(isa: ISA) -> ProbeResult:
    """Run the probe registered for ``isa``."""
    try:
        probe = PROBES[isa]
    except KeyError as exc:
        raise KeyError(f"no probe for ISA {isa!r}; have {sorted(str(k) for k in PROBES)}") from exc
    return probe()


def probe_all() -> dict[ISA, ProbeResult]:
    """Run every registered probe. Absent SDKs report, they do not raise."""
    return {isa: probe() for isa, probe in PROBES.items()}


def device_info_from_probe(result: ProbeResult) -> DeviceInfo | None:
    """The only bridge from a probe into the evidence schema.

    Returns a ``DeviceInfo`` — device facts whose datasheet fields stay
    ``vendor_claim`` — or ``None``. There is deliberately no function that turns
    a probe into an ``EvidenceRecord``: presence is not performance, and only a
    harness run may emit a ``measured`` record.
    """
    return result.device


__all__ = [
    "PROBES",
    "ProbeResult",
    "device_info_from_probe",
    "probe_all",
    "probe_cpu",
    "probe_cuda",
    "probe_isa",
    "probe_metal",
    "probe_npu",
    "probe_oneapi",
    "probe_rocm",
    "probe_vulkan",
]
