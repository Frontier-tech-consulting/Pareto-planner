"""Lowering seam: typed plugins that import real kernel packages per hardware (Spec 13 §8).

What this module is
-------------------
The planner must price a stage (prefill, decode, preprocess, postprocess, etl) on a specific
``(ISATarget, RuntimeBackend)`` pair without ``simulate/`` ever branching on a vendor. That seam is a
registry of :class:`LoweringPlugin` implementations keyed by stage.

**Every concrete plugin imports a real package.** None of them returns a hardcoded stub:
:class:`FlashInferLoweringPlugin` imports ``flashinfer`` and binds
``BatchPrefillWithPagedKVCacheWrapper`` / ``BatchDecodeWithPagedKVCacheWrapper``;
:class:`FlashAttentionLoweringPlugin` imports ``flash_attn`` and binds ``flash_attn_varlen_func`` /
``flash_attn_with_kvcache`` (or the CuTe FA-4 entrypoint); :class:`TorchSdpaLoweringPlugin` imports
``torch`` and reads its real SDPA backend toggles. When a package is absent, or the target's ISA /
compute capability cannot run it, the plugin reports ``supports() == False`` and the registry falls
through to the next candidate — finally to :class:`BackendEfficiencyPlugin`, which reproduces today's
``RuntimeBackend.efficiency`` defaults exactly so existing simulation output stays byte-identical.

Design (SOLID)
--------------
* **Single responsibility** — a plugin answers "can this stage run here?" and "what does it cost?".
  It does not decide precedence (:class:`LoweringRegistry`) or compatibility
  (``targets/backends.resolve``).
* **Open/closed** — a new chip is a new subclass; nothing here or in ``simulate/`` is edited.
* **Liskov** — :class:`BaseKernelLoweringPlugin` implements the template method
  (:meth:`~BaseKernelLoweringPlugin.supports`, :meth:`~BaseKernelLoweringPlugin.lower`) and leaves
  only capability probing to subclasses.
* **Dependency inversion** — the loader, finder and importer are injectable, so every path is tested
  offline with no GPU and no installed kernel package.

Provenance
----------
Efficiency stays whatever the calibrated backend or the backend default says; a plugin never
manufactures an uplift. What a plugin *adds* is the verified technique and the observed capabilities
(version, bound symbol, generation), tagged with the trust tier they were obtained at. A paper's
speedup figure is ``vendor_claim`` and is recorded in ``notes``, never folded into ``eff_*``.
"""

from __future__ import annotations

import contextlib
import importlib.util
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from types import ModuleType
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from paretoplanner.runtime.kv_cache import Provenance
from paretoplanner.standards import (
    KernelBackendUnavailable,
    StageIntent,
    hardware_supports_backend,
    has_submodule,
    kernel_generation_for,
    load_kernel_backend,
    platform_supports_backend,
    probe_kernel_backend,
    resolve_symbol,
    stage_symbols_for,
)
from paretoplanner.standards.kernel_backends import _installed_version
from paretoplanner.targets import ISATarget, RuntimeBackend
from paretoplanner.targets.backends import resolve as resolve_backend

#: Roofline dial a stage fills, mirroring the published stage-intent standard.
EfficiencyDial = str

#: Default efficiency the roofline falls back to when a backend declares none.
DEFAULT_PREFILL_EFFICIENCY: float = 0.5
#: Default decode efficiency the roofline falls back to when a backend declares none.
DEFAULT_DECODE_EFFICIENCY: float = 0.65


class LoweringMissError(ValueError):
    """Raised when no plugin can price a ``(target, backend, intent)`` triple.

    Attributes:
        reason: Machine-readable cause — ``incompatible_triple`` or ``no_lowering_plugin``.
        target_key: The target that was requested.
        backend_key: The runtime backend that was requested.
        intent: The stage that was requested.
        candidates: Registered plugin keys that declare this stage, so the caller can see what *is*
            available instead of guessing.
    """

    def __init__(
        self,
        reason: str,
        *,
        target_key: str,
        backend_key: str,
        intent: StageIntent,
        candidates: tuple[str, ...] = (),
    ) -> None:
        self.reason = reason
        self.target_key = target_key
        self.backend_key = backend_key
        self.intent = intent
        self.candidates = candidates
        listing = f"; candidates for {intent.value}: {list(candidates)}" if candidates else ""
        super().__init__(f"{reason}: {target_key} + {backend_key} @ {intent.value}{listing}")


class LoweredPlan(BaseModel):
    """The priced outcome of lowering one stage on one ``(target, backend)`` pair.

    Attributes:
        intent: The stage this plan prices.
        target_key: Target preset key the plan was computed for.
        backend_key: Runtime backend key the plan was computed for.
        lowerer_key: Plugin key that produced the plan, for auditability.
        kernel_backend: Kernel package actually imported (empty for the backend-default fallback).
        kernel_generation: Kernel generation resolved for the target (``fa2``/``fa3``/``fa4``).
        technique: The concrete library entrypoint that implements the stage.
        eff_flops: Fraction of peak FLOP/s the stage can sustain, in ``(0, 1]``.
        eff_bw: Fraction of peak memory bandwidth the stage can sustain, in ``(0, 1]``.
        capabilities: Capabilities observed by probing the real package (not declared marketing).
        provenance: Trust tier of the plan.
        notes: One-line human rationale, including any cited ``vendor_claim`` figure.
    """

    model_config = ConfigDict(frozen=True)

    intent: StageIntent
    target_key: str = Field(min_length=1)
    backend_key: str = Field(min_length=1)
    lowerer_key: str = Field(min_length=1)
    kernel_backend: str = ""
    kernel_generation: str = ""
    technique: str = ""
    eff_flops: float = Field(gt=0.0, le=1.0)
    eff_bw: float = Field(gt=0.0, le=1.0)
    capabilities: tuple[str, ...] = ()
    #: SRAM / tile ceiling the plugin may tile into, in bytes. Taken from the target's ``smem_kb``
    #: (hardware data), not invented; ``None`` when the stage does not tile.
    tile_bytes: int | None = None
    #: Achieved arithmetic intensity (FLOP/byte) when a plugin can state it; ``None`` otherwise.
    #: Left unset rather than guessed, because a fabricated intensity silently moves the roofline.
    arithmetic_intensity: float | None = None
    #: ``True`` when the declared technique was resolved to a real callable in the imported package.
    technique_verified: bool = False
    provenance: Provenance = "modelled"
    notes: str = ""

    @property
    def ratios(self) -> dict[str, float]:
        """The mapping :func:`paretoplanner.simulate.roofline.evaluate_roofline` consumes."""
        return {"prefill": self.eff_flops, "decode": self.eff_bw}

    def describe(self) -> str:
        """One-line audit string for logs and the dossier."""
        tech = self.technique or "backend-default"
        backend = self.kernel_backend or "none"
        verified = (
            ""
            if not self.kernel_backend
            else (" verified" if self.technique_verified else " UNVERIFIED")
        )
        return (
            f"{self.target_key} + {self.backend_key} @ {self.intent.value}: {tech} "
            f"[kernel={backend}"
            f"{f'/{self.kernel_generation}' if self.kernel_generation else ''}{verified}] "
            f"flops={self.eff_flops} bw={self.eff_bw} ({self.provenance})"
        )


@runtime_checkable
class LoweringPlugin(Protocol):
    """Contract every lowering plugin satisfies
    (structural, so third parties need not subclass).
    """

    key: str

    def supports(
        self,
        target: ISATarget,
        backend: RuntimeBackend,
        intent: StageIntent,
        *,
        quant: Any | None = None,
    ) -> bool:
        """Whether this plugin can price ``intent`` for this target and backend."""
        ...

    def lower(
        self,
        target: ISATarget,
        backend: RuntimeBackend,
        intent: StageIntent,
        *,
        quant: Any | None = None,
    ) -> LoweredPlan:
        """Price the stage, or raise when the plugin cannot serve it."""
        ...


def _backend_default(backend: RuntimeBackend, intent: StageIntent) -> float:
    """The backend's declared efficiency for a stage, mirroring ``simulate/roofline`` defaults."""
    key = "prefill" if intent is StageIntent.PREFILL else "decode"
    fallback = DEFAULT_PREFILL_EFFICIENCY if key == "prefill" else DEFAULT_DECODE_EFFICIENCY
    return float(backend.efficiency.get(key, fallback))


class BackendEfficiencyPlugin:
    """Byte-identical fallback: today's ``RuntimeBackend.efficiency`` defaults, nothing more.

    Registering the registry must not move a single number, so this plugin reproduces exactly what
    ``simulate/engine.py`` reads today (``0.5`` prefill / ``0.65`` decode when undeclared).
    """

    key = "backend-efficiency"
    #: Declared explicitly so ``candidates_for`` never lists this fallback for a stage it refuses
    #: (ETL, preprocess, postprocess). Without it the default ``(intent,)`` made it look like a candidate.
    supported_intents: tuple[StageIntent, ...] = (StageIntent.PREFILL, StageIntent.DECODE)

    def supports(
        self,
        target: ISATarget,
        backend: RuntimeBackend,
        intent: StageIntent,
        *,
        quant: Any | None = None,
    ) -> bool:
        """Supports the two inference stages the roofline models."""
        return intent in (StageIntent.PREFILL, StageIntent.DECODE)

    def lower(
        self,
        target: ISATarget,
        backend: RuntimeBackend,
        intent: StageIntent,
        *,
        quant: Any | None = None,
    ) -> LoweredPlan:
        """Return the backend's declared efficiency verbatim."""
        eff = _backend_default(backend, intent)
        return LoweredPlan(
            intent=intent,
            target_key=target.key,
            backend_key=backend.key,
            lowerer_key=self.key,
            eff_flops=eff
            if intent is StageIntent.PREFILL
            else _backend_default(backend, StageIntent.PREFILL),
            eff_bw=eff
            if intent is StageIntent.DECODE
            else _backend_default(backend, StageIntent.DECODE),
            provenance=backend.status.value,
            notes="uncalibrated backend default (byte-identical to the pre-registry path)",
        )


class BaseKernelLoweringPlugin(ABC):
    """Typed base for plugins that import a real kernel package before pricing a stage.

    Template method: :meth:`supports` gates on the declared hardware envelope, and :meth:`lower`
    imports the package, probes it, and builds the plan. A subclass supplies only
    :meth:`probe_capabilities` and :attr:`techniques`.

    Attributes:
        key: Plugin key registered in the registry.
        kernel_backend: Key of ``standards.KERNEL_BACKENDS`` this plugin drives.
        supported_intents: Stages this plugin can price.
        priority: Lower values are consulted first, so a specialised plugin wins over the fallback.
    """

    key: str = ""
    kernel_backend: str = ""
    supported_intents: tuple[StageIntent, ...] = (
        StageIntent.PREFILL,
        StageIntent.DECODE,
    )
    priority: int = 10
    #: A probe-only plugin reports capabilities but prices no stage (a kernel DSL has no stage API).
    #: The registry never resolves it; :meth:`LoweringRegistry.probe` calls it explicitly.
    probe_only: bool = False

    def __init__(
        self,
        *,
        importer: Callable[[str], ModuleType] | None = None,
        finder: Callable[[str], object | None] | None = None,
        version_lookup: Callable[[str], str | None] | None = None,
        platform_tag: str | None = None,
    ) -> None:
        self._importer = importer
        self._finder = finder
        self._version_lookup = version_lookup
        self._platform_tag = platform_tag

    # -- plumbing ---------------------------------------------------------
    def _load_kwargs(self) -> dict[str, Any]:
        """Shared loader kwargs so the whole chain receives the same injected doubles."""
        kwargs: dict[str, Any] = {}
        if self._importer is not None:
            kwargs["importer"] = self._importer
        if self._finder is not None:
            kwargs["finder"] = self._finder
        if self._version_lookup is not None:
            kwargs["version_lookup"] = self._version_lookup
        if self._platform_tag is not None:
            kwargs["platform_tag"] = self._platform_tag
        return kwargs

    # -- subclass hooks ---------------------------------------------------
    @abstractmethod
    def probe_capabilities(self, target: ISATarget, module: ModuleType) -> tuple[str, ...]:
        """Return capabilities observed by inspecting the imported package (never declared ones)."""

    def techniques(self, target: ISATarget, intent: StageIntent) -> tuple[str, ...]:
        """Candidate library entrypoints that implement ``intent`` on ``target``."""
        return stage_symbols_for(self.kernel_backend, intent)

    # -- template ---------------------------------------------------------
    def supports(
        self,
        target: ISATarget,
        backend: RuntimeBackend,
        intent: StageIntent,
        *,
        quant: Any | None = None,
    ) -> bool:
        """Gate on compatibility, hardware envelope, and platform/installed availability."""
        if self.probe_only or intent not in self.supported_intents:
            return False
        if not resolve_backend(target, backend, quant).compatible:
            return False
        if not hardware_supports_backend(self.kernel_backend, target.key).compatible:
            return False
        # ``supports`` must be total: claim only what ``lower`` can actually deliver, so a missing
        # wheel or an unimportable package falls through to the next candidate instead of raising
        # from inside resolution.
        if not platform_supports_backend(self.kernel_backend, platform_tag=self._platform_tag):
            return False
        probe = probe_kernel_backend(
            self.kernel_backend,
            finder=self._finder or importlib.util.find_spec,
            version_lookup=self._version_lookup or _installed_version,
            platform_tag=self._platform_tag,
        )
        if not probe.available:
            return False
        return bool(self.techniques(target, intent))

    def _load(self, target: ISATarget) -> ModuleType:
        return load_kernel_backend(self.kernel_backend, target=target.key, **self._load_kwargs())

    def verify_technique(self, target: ISATarget, intent: StageIntent) -> tuple[str, str | None]:
        """Resolve the declared technique to a real callable in the imported package.

        A declared symbol is a claim; resolving it proves the claim. Stage-agnostic symbols are
        resolved by name (``resolve_symbol``) rather than by stage, because several libraries use one
        entrypoint for both prefill and decode.

        Args:
            target: The silicon the stage would run on.
            intent: The stage whose technique is being verified.

        Returns:
            ``(symbol, None)`` when the callable bound, ``(symbol, reason)`` when it did not.
            ``("", None)`` when the backend declares no symbol for the stage.
        """
        symbols = self.techniques(target, intent)
        if not symbols:
            return "", None
        symbol = symbols[0]
        try:
            resolve_symbol(self.kernel_backend, symbol, target=target.key, **self._load_kwargs())
        except (KernelBackendUnavailable, KeyError, AttributeError, TypeError, ValueError) as exc:
            return symbol, f"{type(exc).__name__}: {exc}"
        return symbol, None

    def lower(
        self,
        target: ISATarget,
        backend: RuntimeBackend,
        intent: StageIntent,
        *,
        quant: Any | None = None,
    ) -> LoweredPlan:
        """Import the real package, probe it, and price the stage.

        Args:
            target: The silicon the stage would run on.
            backend: The runtime backend (its efficiency remains the cost basis).
            intent: The stage to price.
            quant: Optional quantisation, passed through to compatibility checks.

        Returns:
            A :class:`LoweredPlan` naming the real technique and the observed capabilities.

        Raises:
            LoweringMissError: With ``reason="unsupported_stage"`` when this plugin does not serve
                ``intent``.
        """
        if intent not in self.supported_intents:
            raise LoweringMissError(
                "unsupported_stage",
                target_key=target.key,
                backend_key=backend.key,
                intent=intent,
                candidates=(self.key,),
            )
        module = self._load(target)
        capabilities = self.probe_capabilities(target, module)
        technique, unverified = self.verify_technique(target, intent)
        generation = kernel_generation_for(self.kernel_backend, target.key) or ""
        verified = bool(technique) and unverified is None
        note = (
            f"technique {technique!r} verified in {self.kernel_backend}"
            if verified
            else (
                f"technique {technique!r} declared but NOT verified ({unverified})"
                if technique
                else f"{self.kernel_backend} declares no symbol for this stage"
            )
        )
        return LoweredPlan(
            intent=intent,
            target_key=target.key,
            backend_key=backend.key,
            lowerer_key=self.key,
            kernel_backend=self.kernel_backend,
            kernel_generation=generation,
            technique=technique,
            eff_flops=_backend_default(backend, StageIntent.PREFILL),
            eff_bw=_backend_default(backend, StageIntent.DECODE),
            capabilities=capabilities,
            tile_bytes=target.smem_kb * 1024 if target.smem_kb else None,
            technique_verified=verified,
            provenance=backend.status.value,
            notes=(
                f"{note}{f' ({generation})' if generation else ''}; "
                "efficiency from the backend basis"
            ),
        )


class FlashInferLoweringPlugin(BaseKernelLoweringPlugin):
    """Prices prefill/decode with the real FlashInfer paged-KV wrappers."""

    key = "flashinfer-paged-kv"
    kernel_backend = "flashinfer"
    priority = 1

    def probe_capabilities(self, target: ISATarget, module: ModuleType) -> tuple[str, ...]:
        """Report every declared FlashInfer wrapper this install actually exposes."""
        caps: list[str] = []
        declared = {
            symbol
            for symbols in (
                stage_symbols_for(self.kernel_backend, StageIntent.PREFILL),
                stage_symbols_for(self.kernel_backend, StageIntent.DECODE),
            )
            for symbol in symbols
        }
        for symbol in sorted(declared):
            if hasattr(module, symbol):
                caps.append(f"exposes:{symbol}")
            else:
                caps.append(f"missing:{symbol}")
        version = getattr(module, "__version__", None)
        if version:
            caps.append(f"version:{version}")
        return tuple(caps)


class FlashAttentionLoweringPlugin(BaseKernelLoweringPlugin):
    """Prices prefill/decode with the real FlashAttention entrypoints (FA-2/3 or CuTe FA-4)."""

    key = "flash-attention"
    kernel_backend = "flash-attn"
    priority = 2
    #: ``bert_padding`` is a real pre/postprocess API (ragged pack/unpack), so this plugin serves
    #: four of the five published stages. ETL has no kernel equivalent.
    supported_intents = (
        StageIntent.PREFILL,
        StageIntent.DECODE,
        StageIntent.PREPROCESS,
        StageIntent.POSTPROCESS,
    )

    def probe_capabilities(self, target: ISATarget, module: ModuleType) -> tuple[str, ...]:
        """Report the version and which declared submodules are importable.

        ``hasattr(module, "bert_padding")`` is False even when the module exists, because
        ``flash_attn/__init__.py`` imports only ``flash_attn_interface``. Importability is the
        correct question, so ``find_spec`` answers it.
        """
        caps: list[str] = []
        version = getattr(module, "__version__", None)
        if version:
            caps.append(f"version:{version}")
        finder = self._finder or importlib.util.find_spec
        for submodule in ("flash_attn_interface", "bert_padding", "cute", "modules.mha"):
            caps.append(
                f"importable:{submodule}:{has_submodule(self.kernel_backend, submodule, finder=finder)}"
            )
        generation = kernel_generation_for(self.kernel_backend, target.key)
        if generation:
            caps.append(f"generation:{generation}")
        return tuple(caps)


class FlashAttention4LoweringPlugin(BaseKernelLoweringPlugin):
    """Prices prefill/decode with the Blackwell-first CuTe-DSL FlashAttention-4 kernels."""

    key = "flash-attention-4"
    kernel_backend = "flash-attn-4"
    priority = 0

    def probe_capabilities(self, target: ISATarget, module: ModuleType) -> tuple[str, ...]:
        """Report the CuTe submodules that prove this really is the FA-4 distribution."""
        caps: list[str] = ["generation:fa4"]
        version = getattr(module, "__version__", None)
        if version:
            caps.append(f"version:{version}")
        finder = self._finder or importlib.util.find_spec
        for submodule in ("cute", "cute.interface", "cute.flash_fwd_decode_sm100"):
            caps.append(
                f"importable:{submodule}:{has_submodule(self.kernel_backend, submodule, finder=finder)}"
            )
        return tuple(caps)


class TorchSdpaLoweringPlugin(BaseKernelLoweringPlugin):
    """Prices prefill/decode with torch's SDPA, reading its real backend toggles."""

    key = "torch-sdpa"
    kernel_backend = "torch-sdpa"
    priority = 5

    def probe_capabilities(self, target: ISATarget, module: ModuleType) -> tuple[str, ...]:
        """Read torch's SDPA backend switches and float32 matmul precision, when present."""
        caps: list[str] = [f"version:{getattr(module, '__version__', 'unknown')}"]
        caps.append(
            f"importable:nn.functional:"
            f"{has_submodule(self.kernel_backend, 'nn.functional', finder=self._finder or importlib.util.find_spec)}"
        )
        backends = getattr(module, "backends", None)
        cuda_backends = getattr(backends, "cuda", None)
        for probe in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled"):
            fn = getattr(cuda_backends, probe, None)
            if callable(fn):
                try:
                    caps.append(f"{probe}:{bool(fn())}")
                except Exception:  # noqa: BLE001 - a probe must never break pricing
                    caps.append(f"{probe}:unavailable")
        precision = getattr(module, "get_float32_matmul_precision", None)
        if callable(precision):
            with contextlib.suppress(Exception):
                caps.append(f"float32_matmul_precision:{precision()}")
        return tuple(caps)


class TritonLoweringPlugin(BaseKernelLoweringPlugin):
    """Reports Triton availability; it deliberately prices no stage.

    Triton is a kernel DSL: the stage is chosen by whoever writes the kernel, so declaring it as a
    prefill or decode implementation would be a provenance lie. It therefore declares no supported
    intents and never matches — its value is the recorded version for kernel-level evidence.
    """

    key = "triton-dsl"
    kernel_backend = "triton"
    supported_intents = ()
    priority = 50
    #: A kernel DSL has no stage API. It is registered so :meth:`LoweringRegistry.probe` can report
    #: its version, not so it can price a stage.
    probe_only = True

    def probe_capabilities(self, target: ISATarget, module: ModuleType) -> tuple[str, ...]:
        """Report the installed Triton version."""
        return (f"version:{getattr(module, '__version__', 'unknown')}",)


class LoweringRegistry:
    """Ordered plugin directory; the only object ``simulate/`` talks to.

    Plugins are consulted by ``priority`` then registration order, so a specialised kernel plugin
    always wins over :class:`BackendEfficiencyPlugin` while the fallback still guarantees a priced
    answer for any compatible pair.
    """

    def __init__(self) -> None:
        self._plugins: dict[str, LoweringPlugin] = {}
        self._lock = threading.Lock()

    def register(self, plugin: LoweringPlugin, *, replace: bool = False) -> None:
        """Add a plugin, failing closed on a duplicate or anonymous key."""
        key = getattr(plugin, "key", "")
        if not key or not isinstance(key, str):
            raise ValueError("LoweringPlugin.key must be a non-empty string")
        with self._lock:
            if key in self._plugins and not replace:
                raise ValueError(
                    f"lowering plugin {key!r} already registered; pass replace=True to override"
                )
            self._plugins[key] = plugin

    def unregister(self, key: str) -> None:
        """Remove a plugin by key (test isolation, preview builds)."""
        with self._lock:
            self._plugins.pop(key, None)

    def registered(self) -> tuple[str, ...]:
        """Registered plugin keys, in resolution order."""
        return tuple(p.key for p in self._ordered())

    def candidates_for(self, intent: StageIntent) -> tuple[str, ...]:
        """Plugin keys that declare ``intent`` and can actually price it."""
        return tuple(
            p.key
            for p in self._ordered()
            if not getattr(p, "probe_only", False)
            and intent in getattr(p, "supported_intents", (intent,))
        )

    def plugins_for_all(self) -> tuple[LoweringPlugin, ...]:
        """Every registered plugin object, in resolution order (for listing and audit commands).

        ``registered()`` returns keys for a miss report; this returns the objects, so a CLI can ask each one
        what it binds without re-deriving the registry's ordering rules.
        """
        return tuple(self._ordered())

    def plugins_for(self, intent: StageIntent) -> tuple[LoweringPlugin, ...]:
        """Plugin *objects* that declare ``intent``, in resolution order.

        The key list from :meth:`candidates_for` is what a miss reports; this accessor is for the
        non-ISA seams (the data plane prices ``StageIntent.ETL``, which no ``(target, backend)`` pair
        answers) that need the ordered plugin objects rather than the compatibility-checking
        :meth:`resolve`.
        """
        return tuple(
            p
            for p in self._ordered()
            if not getattr(p, "probe_only", False)
            and intent in getattr(p, "supported_intents", (intent,))
        )

    def probe(self, backend_key: str, target: ISATarget) -> tuple[str, ...]:
        """Ask a probe-only plugin (a kernel DSL) what it can see, without pricing a stage.

        Args:
            backend_key: The plugin's ``kernel_backend`` key, e.g. ``"triton"``.
            target: The silicon to probe against.

        Returns:
            The observed capabilities, or an empty tuple when no plugin owns that backend.

        Raises:
            KeyError: When the plugin exists but is not a kernel plugin (no capability probing).
        """
        for plugin in self._ordered():
            if getattr(plugin, "kernel_backend", None) != backend_key:
                continue
            if not isinstance(plugin, BaseKernelLoweringPlugin):
                raise KeyError(
                    f"plugin {plugin.key!r} owns backend {backend_key!r} but cannot probe capabilities"
                )
            return plugin.probe_capabilities(target, plugin._load(target))
        return ()

    def _ordered(self) -> list[LoweringPlugin]:
        return sorted(
            self._plugins.values(),
            key=lambda p: (getattr(p, "priority", 100), p.key),
        )

    def resolve(
        self,
        target: ISATarget,
        backend: RuntimeBackend,
        intent: StageIntent,
        *,
        quant: Any | None = None,
    ) -> LoweredPlan:
        """Price ``intent`` for ``(target, backend)``, or fail closed with the candidate list.

        Raises:
            LoweringMissError: ``incompatible_triple`` when the pair is physically invalid, or
                ``no_lowering_plugin`` when every candidate declined.
        """
        verdict = resolve_backend(target, backend, quant)
        if not verdict.compatible:
            raise LoweringMissError(
                "incompatible_triple",
                target_key=target.key,
                backend_key=backend.key,
                intent=intent,
                candidates=self.candidates_for(intent),
            )
        for plugin in self._ordered():
            if getattr(plugin, "probe_only", False):
                continue
            if not plugin.supports(target, backend, intent, quant=quant):
                continue
            return plugin.lower(target, backend, intent, quant=quant)
        raise LoweringMissError(
            "no_lowering_plugin",
            target_key=target.key,
            backend_key=backend.key,
            intent=intent,
            candidates=self.candidates_for(intent),
        )


#: Default registry: specialised kernel plugins first, byte-identical fallback last.
DEFAULT_REGISTRY = LoweringRegistry()
for _plugin in (
    FlashAttention4LoweringPlugin(),
    FlashInferLoweringPlugin(),
    FlashAttentionLoweringPlugin(),
    TorchSdpaLoweringPlugin(),
    TritonLoweringPlugin(),
    BackendEfficiencyPlugin(),
):
    DEFAULT_REGISTRY.register(_plugin)


def resolve_lowering(
    target: ISATarget,
    backend: RuntimeBackend,
    intent: StageIntent,
    *,
    quant: Any | None = None,
    registry: LoweringRegistry | None = None,
) -> LoweredPlan:
    """Price ``intent`` through ``registry`` (the default registry unless one is supplied)."""
    return (registry or DEFAULT_REGISTRY).resolve(target, backend, intent, quant=quant)


__all__ = [
    "DEFAULT_DECODE_EFFICIENCY",
    "DEFAULT_PREFILL_EFFICIENCY",
    "DEFAULT_REGISTRY",
    "BackendEfficiencyPlugin",
    "BaseKernelLoweringPlugin",
    "FlashAttention4LoweringPlugin",
    "FlashAttentionLoweringPlugin",
    "FlashInferLoweringPlugin",
    "LoweredPlan",
    "LoweringMissError",
    "LoweringPlugin",
    "LoweringRegistry",
    "TorchSdpaLoweringPlugin",
    "TritonLoweringPlugin",
    "resolve_lowering",
]
