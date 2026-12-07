"""Backend capabilities: delegated to the installed SDKs, not re-declared.

**Design rule this module follows:** the third-party packages are the source of
truth. ``litert_lm`` already defines its backend hierarchy and a ``get_name()``
accessor, and ``qai_hub`` defines its own enums and protobuf ``ComputeUnit``. We
do not restate those as our own string enums — a copy can drift from the package
it copies, and a drift here would silently mislabel every edge measurement.

What this module adds is the thing the packages do *not* offer: a probe that
records what can actually run, plus the reason when it cannot.

**Three probe layers** (Gemini-4-Neon edge review, finding d). The original
version of this module conflated them, which overstated what construction proves:

1. :func:`probe_sdk_constructible` — can the SDK build the backend object at all?
   This is a *preflight only*. ``GPU()`` is a plain dataclass: it constructs on a
   headless machine with no Metal/Vulkan/OpenCL driver. ``NPU()`` checks
   ``sys.platform`` and nothing else.
2. :func:`probe_target_device` — does a 1-op matmul actually execute on the
   target backend? That is what proves a driver and delegate initialised.
3. :class:`ExecutionAudit` — did every op really run on the requested unit, or did
   the runtime silently delegate some to the CPU? Partial delegation is the
   primary edge-measurement bug: a run labelled ``npu`` whose wall time is 35% CPU
   fallback is not an NPU measurement.

Only two things are defined locally, and only because they are ours:
``EdgeRuntime`` (which SDK produced the number) and the documented support matrix
(the SDK's published platform table, cited).
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from enum import StrEnum

# --- the SDKs are the source of truth -------------------------------------
# ``qai_hub`` is an optional extra ([edge]). When installed it is authoritative:
# compute units are read from its protobuf descriptor, never hardcoded. When it
# is absent the package still imports and degrades explicitly, so a bare
# ``pip install paretoplanner`` works and the capability layer reports
# ``not-installed`` instead of crashing at import time.
try:
    import qai_hub

    QAI_HUB_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised by the no-extras CI job
    qai_hub = None  # type: ignore[assignment]
    QAI_HUB_AVAILABLE = False

try:  # the package is an optional extra; absence must be explicit, not fatal
    import litert_lm
    from litert_lm import interfaces as litert_interfaces

    LITERT_LM_AVAILABLE = True
    LITERT_BACKEND_CLASS = litert_lm.Backend
except ImportError:  # pragma: no cover - exercised only in minimal installs
    litert_lm = None  # type: ignore[assignment]
    litert_interfaces = None  # type: ignore[assignment]
    LITERT_LM_AVAILABLE = False
    LITERT_BACKEND_CLASS = None  # type: ignore[assignment]


class EdgeRuntime(StrEnum):
    """Which SDK produced a number. Ours, because no single package names this.

    The same chip through QNN/HTP and through a LiteRT GPU delegate are two
    different systems, so the runtime belongs in the measurement identity.
    """

    LITERT_LM = "litert-lm"
    LITERT = "litert"
    QNN = "qnn"
    QAI_HUB = "qai-hub"
    ONNX_RUNTIME = "onnxruntime"
    MLX = "mlx"
    LLAMACPP = "llamacpp"


class ProbeLayer(StrEnum):
    """What a probe result actually establishes. Never conflate these."""

    #: The SDK built the backend object. Says nothing about the hardware.
    SDK_CONSTRUCTIBLE = "sdk_constructible"
    #: A trivial op ran on the backend, proving a driver/delegate initialised.
    TARGET_EXECUTED = "target_executed"


class FailureReason(StrEnum):
    """Structured cause, so callers branch on a code and not a vendor string."""

    OK = "ok"
    NOT_INSTALLED = "not-installed"
    PLATFORM_UNSUPPORTED = "platform-unsupported"
    DELEGATE_INIT_FAILED = "delegate-init-failed"
    UNSUPPORTED_OP = "unsupported-op"
    COMPILE_FAILED = "compile-failed"
    OUT_OF_MEMORY = "oom"
    RUNTIME_ERROR = "runtime-error"
    UNKNOWN_BACKEND = "unknown-backend"


@dataclass(frozen=True)
class BackendProbe:
    """The outcome of one capability check on one backend, at a stated layer."""

    #: The authoritative name, taken from ``Backend.get_name()`` when available.
    backend: str
    available: bool
    #: Which layer this result came from. A constructible backend is NOT a
    #: hardware-available backend, and the two must not be reported as one.
    layer: ProbeLayer = ProbeLayer.SDK_CONSTRUCTIBLE
    detail: str = ""
    #: Machine-readable cause so callers branch on a code, not a vendor string.
    reason: FailureReason = FailureReason.OK
    #: The concrete SDK class, when the package is installed.
    backend_class: type | None = None

    @property
    def usable(self) -> bool:
        return self.available

    @property
    def proves_hardware(self) -> bool:
        """Only an executed op proves the target backend works."""
        return self.available and self.layer is ProbeLayer.TARGET_EXECUTED


@dataclass(frozen=True)
class HostProfile:
    """Where this process runs. Recorded on every edge measurement."""

    system: str
    machine: str
    python: str
    litert_lm_version: str | None = None
    qai_hub_version: str | None = None
    probes: tuple[BackendProbe, ...] = ()

    def probe(self, backend: str) -> BackendProbe | None:
        return next((p for p in self.probes if p.backend == backend), None)

    @property
    def available_backends(self) -> tuple[str, ...]:
        return tuple(p.backend for p in self.probes if p.available)

    @property
    def hardware_verified_backends(self) -> tuple[str, ...]:
        """Backends proven by an executed op, not merely constructible."""
        return tuple(p.backend for p in self.probes if p.proves_hardware)

    def supports(self, backend: str) -> bool:
        """Constructible. Prefer :meth:`verified` before trusting a measurement."""
        probe = self.probe(backend)
        return bool(probe and probe.available)

    def verified(self, backend: str) -> bool:
        """Backend is constructible *and* executed a trivial op."""
        probe = self.probe(backend)
        return bool(probe and probe.proves_hardware)


def _pkg_version(dist: str) -> str | None:
    try:
        from importlib import metadata

        return metadata.version(dist)
    except Exception:
        return None


def litert_backend_classes() -> dict[str, type]:
    """The SDK's real backend classes, keyed by the SDK's own name."""
    if not LITERT_LM_AVAILABLE:
        return {}
    backend = litert_lm.Backend
    return {
        name: getattr(backend, name) for name in ("CPU", "GPU", "NPU") if hasattr(backend, name)
    }


def backend_name(backend_class_or_instance) -> str:
    """Ask the SDK what this backend is called; never re-derive it ourselves."""
    if not LITERT_LM_AVAILABLE:
        raise RuntimeError("litert_lm is not installed")
    return litert_lm.Backend.get_name(backend_class_or_instance)


def probe_sdk_constructible(name: str) -> BackendProbe:
    """Layer 1: construct the SDK backend. A preflight, not a hardware check.

    Construction *is* the vendor's platform gate — it catches ``NPU()`` on a
    non-Windows host — but it does **not** prove a driver exists: ``GPU()`` is a
    plain dataclass and succeeds with no Vulkan/Metal driver present.
    """
    if not LITERT_LM_AVAILABLE:
        return BackendProbe(
            name.lower(),
            False,
            ProbeLayer.SDK_CONSTRUCTIBLE,
            "litert_lm not installed",
            FailureReason.NOT_INSTALLED,
        )

    classes = litert_backend_classes()
    ctor = classes.get(name.upper())
    if ctor is None:
        return BackendProbe(
            name,
            False,
            ProbeLayer.SDK_CONSTRUCTIBLE,
            f"no backend named {name!r} in the SDK",
            FailureReason.UNKNOWN_BACKEND,
        )

    # Canonical name is the class name lowercased, matching Backend.get_name().
    # It must be consistent between the success and failure paths, otherwise the
    # same backend appears under two names depending on the host.
    canonical = ctor.__name__.lower()

    try:
        instance = ctor()
    except RuntimeError as exc:
        message = str(exc)
        reason = (
            FailureReason.PLATFORM_UNSUPPORTED
            if "supported only" in message
            else FailureReason.RUNTIME_ERROR
        )
        return BackendProbe(canonical, False, ProbeLayer.SDK_CONSTRUCTIBLE, message, reason, ctor)
    except Exception as exc:  # pragma: no cover - defensive
        return BackendProbe(
            canonical,
            False,
            ProbeLayer.SDK_CONSTRUCTIBLE,
            f"{type(exc).__name__}: {exc}",
            FailureReason.RUNTIME_ERROR,
            ctor,
        )

    # Report the name the SDK itself gives, so the string cannot drift.
    return BackendProbe(
        backend_name(instance),
        True,
        ProbeLayer.SDK_CONSTRUCTIBLE,
        repr(instance),
        FailureReason.OK,
        ctor,
    )


def probe_target_device(name: str) -> BackendProbe:
    """Layer 2: prove the backend by executing a trivial op on it.

    Layer 1 only shows the SDK accepted the arguments. This layer would compile
    and run a 1-op matmul through a real engine to show the driver and delegate
    initialised.

    **Not implemented here on purpose.** It needs a model path and a real engine,
    so it belongs with the session runner (spec 03 §5 S6) rather than in a module
    whose whole value is being testable offline. Until it runs, a record must say
    ``layer=sdk_constructible`` and must not claim verified hardware.
    """
    base = probe_sdk_constructible(name)
    if not base.available:
        return base
    return BackendProbe(
        base.backend,
        False,
        ProbeLayer.TARGET_EXECUTED,
        "not verified: target-op probe requires an engine and a model; "
        "see spec 03 S6. Treat this backend as constructible only.",
        FailureReason.RUNTIME_ERROR,
        base.backend_class,
    )


def probe_host(backend_names: tuple[str, ...] | None = None) -> HostProfile:
    """Probe every backend the SDK advertises, at the constructible layer."""
    names = backend_names
    if names is None:
        # Derive from the SDK when installed; otherwise fall back to the fixed set
        # the SDK defines, lowercased so a backend keeps one name whether or not
        # the package is importable.
        names = tuple(litert_backend_classes()) or ("cpu", "gpu", "npu")
    return HostProfile(
        system=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        litert_lm_version=_pkg_version("litert-lm-api"),
        qai_hub_version=_pkg_version("qai-hub"),
        probes=tuple(probe_sdk_constructible(n) for n in names),
    )


#: Platform -> backend support, transcribed from the published LiteRT-LM
#: overview matrix. Used only to *explain* a probe result, never to override one:
#: the probe is the fact, this table is the documentation of why.
DOCUMENTED_BACKENDS: dict[str, dict[str, bool]] = {
    "Android": {"CPU": True, "GPU": True, "NPU": True},
    "iOS": {"CPU": True, "GPU": True, "NPU": False},
    "Darwin": {"CPU": True, "GPU": True, "NPU": False},
    "Linux": {"CPU": True, "GPU": True, "NPU": False},
    "Windows": {"CPU": True, "GPU": True, "NPU": True},
}
DOCUMENTED_BACKENDS["macOS"] = DOCUMENTED_BACKENDS["Darwin"]


def documented_support(system: str, backend: str) -> bool | None:
    row = DOCUMENTED_BACKENDS.get(system)
    return None if row is None else row.get(backend.upper())


@dataclass(frozen=True)
class CapabilityMatrix:
    """Host probes paired with the documented expectation.

    A disagreement is surfaced rather than hidden: it usually means the SDK build
    or the driver changed underneath us.
    """

    host: HostProfile
    disagreements: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def build(cls, host: HostProfile | None = None) -> CapabilityMatrix:
        host = host or probe_host()
        notes: list[str] = []
        for probe in host.probes:
            documented = documented_support(host.system, probe.backend)
            if documented is None:
                continue
            if documented and not probe.available:
                notes.append(
                    f"{probe.backend}: documented available on {host.system} "
                    f"but probe failed ({probe.reason.value})"
                )
            elif not documented and probe.available:
                notes.append(
                    f"{probe.backend}: documented unavailable on {host.system} but probe succeeded"
                )
        return cls(host=host, disagreements=tuple(notes))

    def usable(self, backend: str) -> bool:
        return self.host.supports(backend)


@dataclass(frozen=True)
class ExecutionAudit:
    """Where the ops and the time actually went, from a delegate/per-layer trace.

    Partial delegation is the primary edge bug this class exists to catch. Mobile
    NPU and GPU runtimes rarely hard-fail on an unsupported op: they delegate a
    subset and fall the rest back to CPU with expensive buffer copies and
    re-quantisation. A run labelled ``compute_unit=npu`` whose wall time is 35%
    CPU fallback is not an NPU measurement and must not enter a per-unit frontier.
    """

    #: Count of ops per executing unit, e.g. {"npu": 210, "cpu": 12}.
    ops_by_unit: dict[str, int] = field(default_factory=dict)
    #: Fraction of wall time per unit, e.g. {"npu": 0.65, "cpu": 0.35}.
    time_fraction_by_unit: dict[str, float] = field(default_factory=dict)
    num_partitions: int | None = None
    fallback_ops: tuple[str, ...] = ()

    @property
    def partial_delegation(self) -> bool:
        return bool(self.fallback_ops)

    def dominant_unit(self) -> str | None:
        if not self.time_fraction_by_unit:
            return None
        return max(self.time_fraction_by_unit, key=self.time_fraction_by_unit.get)

    def is_pure(self, requested_unit: str) -> bool:
        """True only if the requested unit did all the work.

        Fails closed: with no audit data we cannot claim purity.
        """
        if not self.time_fraction_by_unit:
            return False
        return (
            not self.partial_delegation
            and self.dominant_unit() == requested_unit
            and len(self.time_fraction_by_unit) == 1
        )


def qai_hub_compute_units() -> tuple[str, ...]:
    """The protobuf ``ComputeUnit`` names, prefix-stripped, from the package.

    Reading the descriptor is the only way to stay correct if Qualcomm adds a
    unit; hardcoding CPU/GPU/NPU would silently omit it. Returns ``()`` when the
    optional ``[edge]`` extra is absent, so callers validate against an empty
    set rather than a guessed one.
    """
    if not QAI_HUB_AVAILABLE:
        return ()
    try:
        from qai_hub.client import api_pb

        return tuple(
            value.name[len("COMPUTE_UNIT_") :].lower()
            for value in api_pb.ComputeUnit.DESCRIPTOR.values
        )
    except Exception:  # pragma: no cover - package internals moved
        return ()


def qai_hub_job_types() -> tuple[str, ...]:
    """Job kinds the Workbench client exposes, from the package."""
    if not QAI_HUB_AVAILABLE:
        return ()
    return tuple(name for name in dir(qai_hub.JobType) if not name.startswith("_"))


__all__ = [
    "BackendProbe",
    "CapabilityMatrix",
    "DOCUMENTED_BACKENDS",
    "EdgeRuntime",
    "ExecutionAudit",
    "FailureReason",
    "HostProfile",
    "LITERT_LM_AVAILABLE",
    "ProbeLayer",
    "QAI_HUB_AVAILABLE",
    "backend_name",
    "documented_support",
    "litert_backend_classes",
    "probe_host",
    "probe_sdk_constructible",
    "probe_target_device",
    "qai_hub_compute_units",
    "qai_hub_job_types",
]
