"""Live ISA probes: device facts, and the invariant that they are not measurements.

The probes are tested without any vendor SDK installed by injecting fake modules
into ``sys.modules``, so the success path, the not-installed path, and the
platform gate are all exercised on any host.
"""

from __future__ import annotations

import sys
import types

import pytest

from paretoplanner.evidence import DeviceInfo, EvidenceStatus
from paretoplanner.targets import ISA, PROBES, TARGETS, device_info_from_probe, probe_all, probe_isa
from paretoplanner.targets import probes as probes_module
from paretoplanner.targets.probes import (
    probe_cpu,
    probe_cuda,
    probe_metal,
    probe_npu,
)


class _FakeMemory:
    total = 24 * 1024**3


class _FakeNvml:
    """The slice of NVML the CUDA probe touches, and nothing more."""

    @staticmethod
    def nvmlInit() -> None: ...

    @staticmethod
    def nvmlShutdown() -> None: ...

    @staticmethod
    def nvmlDeviceGetCount() -> int:
        return 1

    @staticmethod
    def nvmlDeviceGetHandleByIndex(index: int) -> int:
        return index

    @staticmethod
    def nvmlDeviceGetName(handle: int) -> str:
        return "NVIDIA A100-SXM4-40GB"

    @staticmethod
    def nvmlDeviceGetMemoryInfo(handle: int) -> _FakeMemory:
        return _FakeMemory()

    @staticmethod
    def nvmlSystemGetDriverVersion() -> str:
        return "550.54.14"


def test_every_isa_has_a_probe():
    assert set(PROBES) == set(ISA)


def test_missing_sdk_reports_not_installed(monkeypatch: pytest.MonkeyPatch):
    # ``sys.modules[name] = None`` makes ``import name`` raise ImportError.
    monkeypatch.setitem(sys.modules, "pynvml", None)
    result = probe_cuda()
    assert result.available is False
    assert result.reason == "not-installed"
    assert result.evidence is EvidenceStatus.UNVERIFIED
    assert result.device is None


def test_probe_with_a_live_sdk_returns_device_facts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "pynvml", _FakeNvml)
    result = probe_cuda()

    assert result.available is True
    assert result.evidence is EvidenceStatus.MEASURED  # the read happened on this host
    assert result.device is not None
    assert result.device.vendor == "nvidia"
    assert result.device.name == "NVIDIA A100-SXM4-40GB"
    assert result.device.vram_gb == 24.0
    # Datasheet fields stay a claim: the probe read the device, it did not
    # measure peak FLOP/s or bandwidth.
    assert result.device.status is EvidenceStatus.VENDOR_CLAIM


def test_probe_result_cannot_become_a_measured_record(monkeypatch: pytest.MonkeyPatch):
    """Presence is not performance: the probe module has no path to a record."""
    monkeypatch.setitem(sys.modules, "pynvml", _FakeNvml)
    result = probe_cuda()

    bridged = device_info_from_probe(result)
    assert isinstance(bridged, DeviceInfo)
    assert not isinstance(bridged, probes_module.ProbeResult)

    # Structural guard: the module never binds EvidenceRecord, so it has no way
    # to construct one. (The docstring names it; the namespace must not.)
    assert "EvidenceRecord" not in vars(probes_module)


def test_npu_probe_stays_unverified_even_with_the_sdk_present(
    monkeypatch: pytest.MonkeyPatch,
):
    """qai-hub targets a remote Workbench device — no local silicon is read."""
    monkeypatch.setitem(sys.modules, "qai_hub", types.SimpleNamespace())
    result = probe_npu()
    assert result.available is True
    assert result.evidence is EvidenceStatus.UNVERIFIED
    assert result.device is None
    assert "remote-workbench" in result.reason


def test_metal_probe_gates_on_the_platform(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(probes_module.platform, "system", lambda: "Linux")
    result = probe_metal()
    assert result.available is False
    assert result.reason == "platform-unsupported"


def test_cpu_probe_reports_the_host():
    result = probe_cpu()
    assert result.available is True
    assert result.device is not None
    assert result.device.vendor == "generic"
    assert result.isa in (ISA.AVX, ISA.NEON)


def test_probe_all_covers_every_isa_and_never_raises():
    results = probe_all()
    assert set(results) == set(ISA)
    assert all(isinstance(r.evidence, EvidenceStatus) for r in results.values())


def test_probe_isa_rejects_an_unknown_isa():
    with pytest.raises(KeyError):
        probe_isa("tpu")  # type: ignore[arg-type]


def test_every_preset_vendor_is_representable():
    """Regression: intel/generic used to be silently relabelled as cpu."""
    from paretoplanner.simulate.engine import _DEVICE_VENDORS

    for target in TARGETS.values():
        assert target.vendor in _DEVICE_VENDORS, target.key
        # The vocabulary must accept it, or a modelled record cannot name it.
        DeviceInfo(vendor=target.vendor, name=target.key)  # type: ignore[arg-type]


def test_unknown_vendor_fails_closed():
    from paretoplanner.simulate.engine import _vendor_literal

    with pytest.raises(ValueError, match="unknown device vendor"):
        _vendor_literal("acme")


def test_mock_adapter_never_reports_measured():
    """The offline reference adapter stays labelled: it is not evidence."""
    from paretoplanner.ports import MockServingAdapter

    workload = types.SimpleNamespace(traffic=types.SimpleNamespace(concurrency=1))
    assert MockServingAdapter().run(workload)["measured"] is False
