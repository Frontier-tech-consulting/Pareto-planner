"""Kernel-backend conformances and hardware-gated loading (FlashAttention-4/2, FlashInfer, …).

Two jobs, deliberately separated
--------------------------------
1. **Declare** the real stage symbols of each kernel package (:data:`KERNEL_BACKENDS`) and translate
   them into the published :class:`~paretoplanner.standards.StageIntent` vocabulary. The names are
   inherited verbatim from the libraries, not synonyms.
2. **Load** a package only when the *target hardware* and the *host platform* can actually run it
   (:func:`load_kernel_backend`). Loading is gated by ISA and compute capability, so a Blackwell-only
   kernel is never imported for an L4 or a phone.

Why the declaration is not a hard import
----------------------------------------
Verified from PyPI (2026-12): ``flashinfer-python`` requires ``cuda-python>=12.0``/``cuda-tile`` and
publishes no macOS wheels; ``flash-attn`` publishes no wheels at all (source builds CUDA kernels);
``flash-attn-4`` is a beta requiring ``nvidia-cutlass-dsl``; ``triton`` publishes manylinux-only
wheels. Importing any of them at module load would break the macOS developer loop *and* the GPU-less
``ubuntu-latest`` CI job. Declaration is therefore data; availability is probed
(:func:`probe_kernel_backend`); the real import happens only inside :func:`load_kernel_backend`,
which the caller opts into.

Hardware gating
---------------
Each backend declares ``requires_isas`` and ``min_compute_capability``, checked against
:class:`~paretoplanner.targets.ISATarget`, so the same declaration prices a cloud GPU from the
SkyPilot v8 catalogue, a BYOK rack, or an edge device. Examples:

* ``nvidia/blackwell-b200`` (``cc=(10, 0)``) → FlashAttention-4 eligible.
* ``nvidia/hopper-h100-sxm`` (``cc=(9, 0)``) → FlashAttention-2/3 + FlashInfer, **not** FA-4.
* ``nvidia/ada-l4`` (``cc=(8, 9)``) → FlashAttention-2 + FlashInfer + SDPA, **not** FA-3/FA-4.
* ``apple/a18-pro`` / ``qualcomm/snapdragon-*`` (metal/npu) → no CUDA kernel package at all.

Literature anchors (found with the ``alphaxiv`` skill, 2026-12)
--------------------------------------------------------------
* FlashAttention-4 — *Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*
  (arXiv:2603.05451): Blackwell-targeted; 1613 TFLOP/s BF16 on B200 (71% utilisation), 1.3× over
  cuDNN 9.13 and 2.7× over Triton; implemented in CuTe-DSL with 20-30× faster compilation.
* Hardware-Aware FP4 FlashAttention-4 (arXiv:2609.04105): FP4 tensor cores do not by themselves
  speed attention up because softmax conversion and on-chip dependencies dominate; ``Direct-P``
  reaches 2.13× BF16 forward throughput on GB200. This is why block-scaled support is declared as a
  capability rather than assumed.
* FlashInfer — *Efficient and Customizable Attention Engine for LLM Inference Serving*
  (arXiv:2501.01005): the shared paged prefill/decode engine under vLLM, SGLang and MLC.

ZML and TensorRT-LLM are intentionally absent: ZML compiles Zig against CUTLASS/CuTe and XLA with no
Python runtime, and TensorRT-LLM's stage vocabulary is reached through a compiled NVIDIA-only
runtime. Both belong to the lowering-plugin layer (Spec 08), not to a Python kernel backend.
"""

from __future__ import annotations

import importlib
import importlib.util
import platform
import sys
from collections.abc import Callable, Mapping
from types import MappingProxyType, ModuleType

from pydantic import BaseModel, ConfigDict, Field

from paretoplanner.standards.stage_intent import (
    StageIntent,
    register_vendor_mapping,
)
from paretoplanner.targets import ISA
from paretoplanner.targets import get as get_target

#: Platforms a backend's wheels actually publish for (``vendor_claim``, from PyPI file listings).
WheelPlatform = str

#: Preference order when several backends can serve the same target: newest kernel family first.
BACKEND_PREFERENCE: tuple[str, ...] = (
    "flash-attn-4",
    "flash-attn",
    "flashinfer",
    "triton",
    "torch-sdpa",
)

#: Reasons a backend cannot be loaded on this host for this target.
UnavailableReason = str


class KernelBackendUnavailable(RuntimeError):
    """Raised when a kernel backend cannot be loaded here, with a machine-readable reason.

    Attributes:
        reason: One of ``hardware_unsupported``, ``platform_unsupported``, ``not_installed``,
            ``import_failed``.
        backend_key: The backend that was requested.
        detail: Human-readable explanation naming what would make it runnable.
    """

    def __init__(self, reason: UnavailableReason, backend_key: str, detail: str) -> None:
        self.reason = reason
        self.backend_key = backend_key
        self.detail = detail
        super().__init__(f"{reason}: {backend_key}: {detail}")


class KernelBackendSpec(BaseModel):
    """Declared stage conformance and hardware envelope of one GPU kernel package.

    Attributes:
        key: Stable adapter key, e.g. ``"flash-attn-4"``.
        pip_package: Distribution name to probe/install.
        import_name: Top-level module name to probe.
        stage_symbols: Real library symbols, keyed by the standard stage they implement. A stage
            with no entry is genuinely not offered by that library.
        requires_isas: ISAs the package can execute on. Empty means "any".
        min_compute_capability: Minimum ``(major, minor)`` CUDA compute capability, when gated.
        requires_cuda: ``True`` when the package needs a CUDA toolkit to import.
        wheel_platforms: Platforms the distribution publishes wheels for; ``("source-only",)`` when
            it must be compiled.
        paged_kv_cache: ``True`` when decode reads a paged KV cache through a page table.
        block_scaled: ``True`` when the package supports block-scaled (FP4/FP8) attention operands.
        reference: Primary documentation URL used to verify the symbol names.
        notes: Honest caveat, recorded rather than implied.
    """

    model_config = ConfigDict(frozen=True)

    key: str = Field(min_length=1)
    pip_package: str = Field(min_length=1)
    import_name: str = Field(min_length=1)
    stage_symbols: Mapping[StageIntent, tuple[str, ...]] = Field(default_factory=dict)
    requires_isas: tuple[ISA, ...] = ()
    min_compute_capability: tuple[int, int] | None = None
    requires_cuda: bool = True
    wheel_platforms: tuple[WheelPlatform, ...] = ()
    paged_kv_cache: bool = False
    block_scaled: bool = False
    reference: str = ""
    notes: str = ""

    @property
    def covered_intents(self) -> frozenset[StageIntent]:
        """The standard stages this backend actually implements."""
        return frozenset(self.stage_symbols)


_FLASH_ATTN_4 = KernelBackendSpec(
    key="flash-attn-4",
    pip_package="flash-attn-4",
    import_name="flash_attn",
    stage_symbols=MappingProxyType(
        {
            StageIntent.PREFILL: (
                "flash_attn.cute.interface.flash_attn_func",
                "flash_attn.cute.flash_fwd_sm100",
                "flash_attn.cute.flash_fwd_sm120",
            ),
            StageIntent.DECODE: ("flash_attn.cute.flash_fwd_decode_sm100",),
        }
    ),
    requires_isas=(ISA.CUDA,),
    min_compute_capability=(10, 0),
    requires_cuda=True,
    wheel_platforms=("linux_x86_64",),
    paged_kv_cache=True,
    block_scaled=True,
    reference="https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute",
    notes=(
        "Blackwell-first (sm100/sm120). CuTe-DSL kernels: 1613 TFLOP/s BF16 on B200 at 71% "
        "utilisation, 1.3x over cuDNN 9.13 and 2.7x over Triton, 20-30x faster compilation "
        "(arXiv:2603.05451). Dedicated decode kernel flash_fwd_decode_sm100 plus paged_kv support "
        "and block-scaled (FP4/FP8) operands. Currently a beta release."
    ),
)

_FLASH_ATTN = KernelBackendSpec(
    key="flash-attn",
    pip_package="flash-attn",
    import_name="flash_attn",
    stage_symbols=MappingProxyType(
        {
            StageIntent.PREFILL: (
                "flash_attn_interface.flash_attn_varlen_func",
                "flash_attn_interface.flash_attn_func",
            ),
            StageIntent.DECODE: ("flash_attn_interface.flash_attn_with_kvcache",),
        }
    ),
    requires_isas=(ISA.CUDA,),
    min_compute_capability=(8, 0),
    requires_cuda=True,
    wheel_platforms=("source-only",),
    paged_kv_cache=True,
    block_scaled=True,
    reference="https://github.com/Dao-AILab/flash-attention",
    notes=(
        "FlashAttention-2/3 line: ragged prefill (flash_attn_varlen_func) and paged decode "
        "(flash_attn_with_kvcache). Compiles per-architecture kernels from source (no wheels), so "
        "it can never be a core dependency."
    ),
)

_FLASHINFER = KernelBackendSpec(
    key="flashinfer",
    pip_package="flashinfer-python",
    import_name="flashinfer",
    stage_symbols=MappingProxyType(
        {
            StageIntent.PREFILL: (
                "BatchPrefillWithPagedKVCacheWrapper",
                "BatchPrefillWithRaggedKVCacheWrapper",
            ),
            StageIntent.DECODE: (
                "BatchDecodeWithPagedKVCacheWrapper",
                "cudnn_batch_decode_with_kv_cache",
            ),
        }
    ),
    requires_isas=(ISA.CUDA,),
    min_compute_capability=(7, 5),
    requires_cuda=True,
    wheel_platforms=("linux_x86_64",),
    paged_kv_cache=True,
    block_scaled=True,
    reference="https://docs.flashinfer.ai/api/attention.html",
    notes=(
        "Shared paged prefill/decode engine under vLLM, SGLang and MLC-Engine (arXiv:2501.01005); "
        "explicit prefill and decode wrappers over paged KV blocks, CUDA-Graph compatible."
    ),
)

_TRITON = KernelBackendSpec(
    key="triton",
    pip_package="triton",
    import_name="triton",
    stage_symbols=MappingProxyType({}),
    requires_isas=(ISA.CUDA, ISA.ROCM),
    min_compute_capability=None,
    requires_cuda=False,
    wheel_platforms=("linux_x86_64", "linux_aarch64"),
    paged_kv_cache=False,
    block_scaled=False,
    reference="https://triton-lang.org/main/index.html",
    notes=(
        "A Python-embedded GPU compiler, not a stage API: the stage is chosen by the kernel "
        "author, so it declares no stage symbols and covers no StageIntent member."
    ),
)

_TORCH_SDPA = KernelBackendSpec(
    key="torch-sdpa",
    pip_package="torch",
    import_name="torch",
    stage_symbols=MappingProxyType(
        {
            StageIntent.PREFILL: ("nn.functional.scaled_dot_product_attention",),
            StageIntent.DECODE: ("nn.functional.scaled_dot_product_attention",),
        }
    ),
    requires_isas=(ISA.CUDA, ISA.ROCM, ISA.METAL, ISA.CPU, ISA.AVX, ISA.NEON),
    min_compute_capability=None,
    requires_cuda=False,
    wheel_platforms=("linux_x86_64", "linux_aarch64", "macosx_arm64", "macosx_x86_64"),
    paged_kv_cache=False,
    block_scaled=False,
    reference=(
        "https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html"
    ),
    notes=(
        "The baseline execution layer and CUDA Graph capture mechanism. One stage-agnostic symbol "
        "serves both stages, with no paged KV cache, so a PagedAttention scheduler cannot use it "
        "for decode without an external pager."
    ),
)

#: Declared kernel-backend conformances, keyed by adapter key.
KERNEL_BACKENDS: MappingProxyType[str, KernelBackendSpec] = MappingProxyType(
    {spec.key: spec for spec in (_FLASH_ATTN_4, _FLASH_ATTN, _FLASHINFER, _TRITON, _TORCH_SDPA)}
)


class KernelBackendAvailability(BaseModel):
    """Result of probing whether a kernel backend is importable in this environment.

    Attributes:
        key: Adapter key that was probed.
        available: ``True`` when the module is importable here.
        import_name: Module name that was probed.
        requires_cuda: Whether the package needs a CUDA toolkit to import.
        reason: Human-readable explanation when unavailable, empty otherwise.
    """

    model_config = ConfigDict(frozen=True)

    key: str
    available: bool
    import_name: str
    requires_cuda: bool
    reason: str = ""


class KernelHardwareVerdict(BaseModel):
    """Whether a backend can execute on a specific target's silicon.

    Attributes:
        backend_key: Backend that was evaluated.
        target_key: Target preset that was evaluated.
        compatible: ``True`` when ISA and compute capability both satisfy the backend.
        reason: Empty on success, otherwise the named mismatch.
    """

    model_config = ConfigDict(frozen=True)

    backend_key: str
    target_key: str
    compatible: bool
    reason: str = ""


def _spec(key: str) -> KernelBackendSpec:
    try:
        return KERNEL_BACKENDS[key]
    except KeyError as exc:
        raise KeyError(
            f"unknown kernel backend {key!r}; declared: {sorted(KERNEL_BACKENDS)}"
        ) from exc


def hardware_supports_backend(backend_key: str, target: str) -> KernelHardwareVerdict:
    """Check a backend against a target's ISA and CUDA compute capability.

    Args:
        backend_key: A key of :data:`KERNEL_BACKENDS`.
        target: A ``targets`` preset key, e.g. ``"nvidia/blackwell-b200"``.

    Returns:
        A :class:`KernelHardwareVerdict`. Incompatibility is a verdict, not an exception, so a caller
        can rank the remaining candidates.

    Raises:
        KeyError: When ``backend_key`` or ``target`` is unknown.
    """
    spec = _spec(backend_key)
    isa_target = get_target(target)

    if spec.requires_isas and isa_target.isa not in spec.requires_isas:
        return KernelHardwareVerdict(
            backend_key=backend_key,
            target_key=isa_target.key,
            compatible=False,
            reason=(
                f"{backend_key} runs on {sorted(i.value for i in spec.requires_isas)}, "
                f"target is {isa_target.isa.value}"
            ),
        )

    required_cc = spec.min_compute_capability
    if required_cc is not None:
        actual_cc = isa_target.compute_capability
        if actual_cc is None:
            return KernelHardwareVerdict(
                backend_key=backend_key,
                target_key=isa_target.key,
                compatible=False,
                reason=(
                    f"{backend_key} requires compute capability "
                    f"sm_{required_cc[0]}{required_cc[1]}; target declares none"
                ),
            )
        if tuple(actual_cc) < required_cc:
            return KernelHardwareVerdict(
                backend_key=backend_key,
                target_key=isa_target.key,
                compatible=False,
                reason=(
                    f"{backend_key} requires sm_{required_cc[0]}{required_cc[1]}+; target is "
                    f"sm_{actual_cc[0]}{actual_cc[1]}"
                ),
            )

    return KernelHardwareVerdict(
        backend_key=backend_key, target_key=isa_target.key, compatible=True
    )


def rank_backends_for_target(target: str) -> tuple[str, ...]:
    """Backends that can run on ``target``, newest kernel family first.

    Args:
        target: A ``targets`` preset key.

    Returns:
        Compatible backend keys in :data:`BACKEND_PREFERENCE` order. Empty when the target hosts no
        supported kernel package (for example a phone NPU), which is a useful signal rather than an
        error.

    Raises:
        KeyError: When ``target`` is unknown.
    """
    return tuple(
        key for key in BACKEND_PREFERENCE if hardware_supports_backend(key, target).compatible
    )


def host_platform_tag() -> str:
    """Return this host's wheel-platform tag, e.g. ``"linux_x86_64"`` or ``"macosx_arm64"``."""
    machine = platform.machine().lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
    if sys.platform.startswith("linux"):
        return f"linux_{'aarch64' if arch == 'arm64' else 'x86_64'}"
    if sys.platform == "darwin":
        return f"macosx_{arch}"
    return f"{sys.platform}_{arch}"


def platform_supports_backend(backend_key: str, *, platform_tag: str | None = None) -> bool:
    """Whether ``backend_key`` publishes a wheel for this host platform.

    ``("source-only",)`` backends report ``True`` because they can be compiled where a toolchain and
    a GPU exist; the load path then fails on the actual import instead of pretending.
    """
    spec = _spec(backend_key)
    if not spec.wheel_platforms or "source-only" in spec.wheel_platforms:
        return True
    return (platform_tag or host_platform_tag()) in spec.wheel_platforms


def probe_kernel_backend(
    key: str,
    *,
    finder: Callable[[str], object | None] = importlib.util.find_spec,
    platform_tag: str | None = None,
) -> KernelBackendAvailability:
    """Probe whether ``key``'s library is importable here, without importing it.

    Args:
        key: A key of :data:`KERNEL_BACKENDS`.
        finder: Module finder, injectable so the probe is testable without real installs.
        platform_tag: Override the host platform tag (tests).

    Returns:
        A :class:`KernelBackendAvailability`. Absent libraries report ``available=False`` with a
        reason instead of raising, matching the repository's graceful-degradation rule.

    Raises:
        KeyError: When ``key`` is not a declared kernel backend.
    """
    spec = _spec(key)

    if not platform_supports_backend(key, platform_tag=platform_tag):
        platforms = ", ".join(spec.wheel_platforms) or "no published wheels"
        current = platform_tag or host_platform_tag()
        return KernelBackendAvailability(
            key=spec.key,
            available=False,
            import_name=spec.import_name,
            requires_cuda=spec.requires_cuda,
            reason=(
                f"{spec.pip_package} publishes wheels for {platforms}, not {current}; "
                "install from source on a matching host if a toolchain is present"
            ),
        )

    try:
        found = finder(spec.import_name) is not None
    except (ImportError, ValueError):
        found = False

    if found:
        return KernelBackendAvailability(
            key=spec.key,
            available=True,
            import_name=spec.import_name,
            requires_cuda=spec.requires_cuda,
        )

    cuda_note = " (requires a CUDA toolkit to import)" if spec.requires_cuda else ""
    platforms = ", ".join(spec.wheel_platforms) or "no published wheels"
    return KernelBackendAvailability(
        key=spec.key,
        available=False,
        import_name=spec.import_name,
        requires_cuda=spec.requires_cuda,
        reason=(
            f"{spec.pip_package} is not importable here{cuda_note}; published platforms: {platforms}"
        ),
    )


def load_kernel_backend(
    key: str,
    *,
    target: str | None = None,
    finder: Callable[[str], object | None] = importlib.util.find_spec,
    importer: Callable[[str], ModuleType] = importlib.import_module,
    platform_tag: str | None = None,
) -> ModuleType:
    """Import a kernel package, but only when hardware and platform can actually run it.

    This is the opt-in boundary: nothing in this module imports a GPU package at load time, and
    nothing here is called by the simulator. A caller (a lowering plugin, a probe script) asks for a
    specific backend for a specific target, and gets either a module or a named refusal.

    Args:
        key: A key of :data:`KERNEL_BACKENDS`.
        target: Target preset key. When given, ISA and compute capability are enforced first; a
            Blackwell-only kernel is refused for an L4 or a phone.
        finder: Module finder (injectable for tests).
        importer: Module importer (injectable for tests).
        platform_tag: Override the host platform tag (tests).

    Returns:
        The imported module.

    Raises:
        KeyError: When ``key`` or ``target`` is unknown.
        KernelBackendUnavailable: With ``reason`` in ``hardware_unsupported``,
            ``platform_unsupported``, ``not_installed`` or ``import_failed``.
    """
    spec = _spec(key)

    if target is not None:
        verdict = hardware_supports_backend(key, target)
        if not verdict.compatible:
            raise KernelBackendUnavailable("hardware_unsupported", spec.key, verdict.reason)

    if not platform_supports_backend(key, platform_tag=platform_tag):
        raise KernelBackendUnavailable(
            "platform_unsupported",
            spec.key,
            f"{spec.pip_package} publishes wheels for {', '.join(spec.wheel_platforms)}; "
            f"host is {platform_tag or host_platform_tag()}",
        )

    probe = probe_kernel_backend(key, finder=finder, platform_tag=platform_tag)
    if not probe.available:
        raise KernelBackendUnavailable("not_installed", spec.key, probe.reason)

    try:
        return importer(spec.import_name)
    except ImportError as exc:
        raise KernelBackendUnavailable("import_failed", spec.key, str(exc)) from exc


class KernelBackendStageMapping:
    """A :class:`~paretoplanner.standards.VendorStageMapping` backed by a declared spec.

    This is the bridge that lets the standard *inherit a real library's API names* without importing
    the library: the symbol table is declared data, and translation is a lookup.

    A symbol may serve more than one stage (``torch.nn.functional.scaled_dot_product_attention``
    runs in both prefill and decode). Such a symbol is **stage-agnostic**, and
    :meth:`to_stage_intent` refuses to guess: it names every candidate stage so the caller must
    disambiguate from context. Only stage-specific symbols translate directly.
    """

    def __init__(self, spec: KernelBackendSpec) -> None:
        self._spec = spec
        self._by_symbol: dict[str, frozenset[StageIntent]] = {}
        for intent, symbols in spec.stage_symbols.items():
            for symbol in symbols:
                self._by_symbol[symbol] = self._by_symbol.get(symbol, frozenset()) | {intent}

    def stage_intents_of_symbol(self, vendor_symbol: str) -> frozenset[StageIntent]:
        """Every standard stage a library symbol can serve (usually exactly one).

        Args:
            vendor_symbol: The library symbol, e.g. ``"flash_attn_varlen_func"``.

        Returns:
            The stages that symbol implements.

        Raises:
            KeyError: When the symbol is not declared for this backend, naming the declared ones.
        """
        try:
            return self._by_symbol[vendor_symbol]
        except KeyError as exc:
            raise KeyError(
                f"{self.vendor!r} has no declared stage symbol {vendor_symbol!r}; declared: "
                f"{sorted(self._by_symbol)}"
            ) from exc

    @property
    def vendor(self) -> str:
        """Vendor key registered with the stage-intent standard."""
        return self._spec.key

    @property
    def spec(self) -> KernelBackendSpec:
        """The declared backend specification behind this mapping."""
        return self._spec

    def to_stage_intent(self, vendor_symbol: str) -> StageIntent:
        """Translate a *stage-specific* library symbol into its standard stage.

        Args:
            vendor_symbol: The library symbol, e.g. ``"flash_attn_with_kvcache"``.

        Returns:
            The single standard :class:`StageIntent` that symbol implements.

        Raises:
            KeyError: When the symbol is not a declared stage symbol for this backend.
            ValueError: When the symbol is stage-agnostic (for example SDPA). Guessing would
                silently misprice a configuration, so the caller must disambiguate.
        """
        candidates = self.stage_intents_of_symbol(vendor_symbol)
        if len(candidates) > 1:
            raise ValueError(
                f"{self.vendor!r} symbol {vendor_symbol!r} is stage-agnostic: it serves "
                f"{sorted(m.value for m in candidates)}; disambiguate from context via "
                "stage_intents_of_symbol()"
            )
        return next(iter(candidates))

    def covered_intents(self) -> frozenset[StageIntent]:
        """The standard stages this backend implements."""
        return self._spec.covered_intents


def register_kernel_backends() -> tuple[str, ...]:
    """Register every declared kernel backend with the stage-intent conformance kit.

    Idempotent: safe to call repeatedly (for example from a test fixture), because registration
    replaces an existing entry for the same vendor.

    Returns:
        The registered vendor keys, in declaration order.
    """
    keys: list[str] = []
    for spec in KERNEL_BACKENDS.values():
        register_vendor_mapping(KernelBackendStageMapping(spec), replace=True)
        keys.append(spec.key)
    return tuple(keys)


def stage_intent_of_symbol(backend_key: str, symbol: str) -> StageIntent:
    """Resolve a stage-specific library symbol to a standard stage, e.g. FlashInfer → ``DECODE``.

    Args:
        backend_key: A key of :data:`KERNEL_BACKENDS`.
        symbol: The library symbol to translate.

    Returns:
        The matching :class:`StageIntent`.

    Raises:
        KeyError: When the backend or symbol is unknown.
        ValueError: When the symbol is stage-agnostic; use :func:`stage_intents_of_symbol`.
    """
    return KernelBackendStageMapping(_spec(backend_key)).to_stage_intent(symbol)


def stage_intents_of_symbol(backend_key: str, symbol: str) -> frozenset[StageIntent]:
    """Every standard stage a library symbol can serve (the disambiguating query).

    Args:
        backend_key: A key of :data:`KERNEL_BACKENDS`.
        symbol: The library symbol to inspect.

    Returns:
        The set of stages ``symbol`` implements.

    Raises:
        KeyError: When the backend or symbol is unknown.
    """
    return KernelBackendStageMapping(_spec(backend_key)).stage_intents_of_symbol(symbol)


__all__ = [
    "BACKEND_PREFERENCE",
    "KERNEL_BACKENDS",
    "KernelBackendAvailability",
    "KernelBackendSpec",
    "KernelBackendStageMapping",
    "KernelBackendUnavailable",
    "KernelHardwareVerdict",
    "UnavailableReason",
    "WheelPlatform",
    "hardware_supports_backend",
    "host_platform_tag",
    "load_kernel_backend",
    "platform_supports_backend",
    "probe_kernel_backend",
    "rank_backends_for_target",
    "register_kernel_backends",
    "stage_intent_of_symbol",
    "stage_intents_of_symbol",
]
