"""Kernel-backend conformances for the stage-intent standard (FlashInfer, FlashAttention, …).

Why these live here rather than being imported
----------------------------------------------
The GPU kernel ecosystem *does* standardise the prefill/decode split at the Python API level, and
ParetoPlanner inherits those names verbatim instead of inventing synonyms:

* **FlashInfer** — ``BatchPrefillWithPagedKVCacheWrapper`` / ``BatchDecodeWithPagedKVCacheWrapper``.
* **FlashAttention** — ``flash_attn_varlen_func`` (ragged prefill) / ``flash_attn_with_kvcache``
  (paged decode).
* **PyTorch** — ``torch.nn.functional.scaled_dot_product_attention`` (no paged decode).
| **Triton** — a kernel *DSL*, not a stage API: the stage is chosen by the kernel author.

None of them can be a hard dependency of this package. Verified from PyPI (2026-12):
``flashinfer-python`` requires ``cuda-python>=12.0``/``cuda-tile``/``apache-tvm-ffi`` and publishes
**no macOS wheels**; ``flash-attn`` publishes **no wheels at all** (source builds CUDA kernels);
``triton`` publishes manylinux-only wheels. Importing any of them at module load would therefore
break the macOS developer loop *and* the GPU-less ``ubuntu-latest`` CI job, for a two-word
vocabulary.

So this module follows the repository's optional-integration pattern: the library's real symbols are
**declared as data** (:data:`KERNEL_BACKENDS`), availability is **probed with
``importlib.util.find_spec``** (never imported), and the mapping is **registered into the stage-intent
conformance kit** so a vendor that misses a stage fails closed by name.

`triton` is deliberately declared with no stage symbols: it is a compiler/DSL, so claiming it covers
``PREFILL``/``DECODE`` would be a provenance lie. ``covered_intents()`` is therefore empty for it —
which is exactly the kind of honesty the standard exists to enforce.

ZML and TensorRT-LLM are intentionally absent: ZML compiles Zig against CUTLASS/CuTe and XLA with no
Python runtime, and TensorRT-LLM's stage vocabulary (``LlmRequestType.CONTEXT``/``GENERATION``) is
reached through a compiled NVIDIA-only runtime. Both are registered as *lowering plugins*
(Spec 08), not as Python kernel backends.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Mapping
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict, Field

from paretoplanner.standards.stage_intent import (
    StageIntent,
    register_vendor_mapping,
)

#: Platforms a backend's wheels actually publish for (``vendor_claim``, from PyPI file listings).
WheelPlatform = str


class KernelBackendSpec(BaseModel):
    """Declared stage conformance of one GPU kernel package.

    Attributes:
        key: Stable adapter key, e.g. ``"flashinfer"``.
        pip_package: The distribution name to probe/install, e.g. ``"flashinfer-python"``.
        import_name: The module name to probe, e.g. ``"flashinfer"``.
        stage_symbols: Real library symbol names, keyed by the standard stage they implement. A
            stage with no entry is genuinely not offered by that library.
        requires_cuda: ``True`` when the package needs a CUDA toolkit to import.
        wheel_platforms: Platforms the distribution publishes wheels for; ``("source-only",)`` when
            it must be compiled.
        paged_kv_cache: ``True`` when decode reads a paged KV cache through a page table (the
            property that makes a decode kernel usable by a PagedAttention scheduler).
        reference: Primary documentation URL used to verify the symbol names.
        notes: Honest caveat, recorded rather than implied.
    """

    model_config = ConfigDict(frozen=True)

    key: str = Field(min_length=1)
    pip_package: str = Field(min_length=1)
    import_name: str = Field(min_length=1)
    stage_symbols: Mapping[StageIntent, tuple[str, ...]] = Field(default_factory=dict)
    requires_cuda: bool = True
    wheel_platforms: tuple[WheelPlatform, ...] = ()
    paged_kv_cache: bool = False
    reference: str = ""
    notes: str = ""

    @property
    def covered_intents(self) -> frozenset[StageIntent]:
        """The standard stages this backend actually implements."""
        return frozenset(self.stage_symbols)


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
    requires_cuda=True,
    wheel_platforms=("linux_x86_64",),
    paged_kv_cache=True,
    reference="https://docs.flashinfer.ai/api/attention.html",
    notes=(
        "De facto shared prefill/decode kernel layer under vLLM, SGLang and MLC-Engine; splits "
        "execution into explicit prefill and decode wrappers over paged KV blocks and preserves "
        "CUDA Graph compatibility."
    ),
)

_FLASH_ATTN = KernelBackendSpec(
    key="flash-attn",
    pip_package="flash-attn",
    import_name="flash_attn",
    stage_symbols=MappingProxyType(
        {
            StageIntent.PREFILL: ("flash_attn_varlen_func",),
            StageIntent.DECODE: ("flash_attn_with_kvcache",),
        }
    ),
    requires_cuda=True,
    wheel_platforms=("source-only",),
    paged_kv_cache=True,
    reference="https://github.com/Dao-AILab/flash-attention",
    notes=(
        "Handles compute-bound ragged prefill (flash_attn_varlen_func) and paged decode "
        "(flash_attn_with_kvcache). Distributed source-only: a wheel build compiles CUDA kernels "
        "for 30-120 minutes, so it can never be a core dependency."
    ),
)

_TRITON = KernelBackendSpec(
    key="triton",
    pip_package="triton",
    import_name="triton",
    stage_symbols=MappingProxyType({}),
    requires_cuda=False,
    wheel_platforms=("linux_x86_64", "linux_aarch64"),
    paged_kv_cache=False,
    reference="https://triton-lang.org/main/index.html",
    notes=(
        "A Python-embedded GPU compiler, not a stage API: the stage is chosen by the kernel "
        "author, so it declares no stage symbols and covers no StageIntent member. Registered as "
        "a kernel DSL (GpuStackTier.KERNEL_COMPILER_DSL) rather than as a stage conformance."
    ),
)

_TORCH_SDPA = KernelBackendSpec(
    key="torch-sdpa",
    pip_package="torch",
    import_name="torch",
    stage_symbols=MappingProxyType(
        {
            StageIntent.PREFILL: ("torch.nn.functional.scaled_dot_product_attention",),
            StageIntent.DECODE: ("torch.nn.functional.scaled_dot_product_attention",),
        }
    ),
    requires_cuda=False,
    wheel_platforms=("linux_x86_64", "linux_aarch64", "macosx_arm64", "macosx_x86_64"),
    paged_kv_cache=False,
    reference="https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html",
    notes=(
        "The baseline execution layer and CUDA Graph capture mechanism. One symbol serves both "
        "stages, and it has no paged-KV-cache decode, so a PagedAttention scheduler cannot use it "
        "for decode without an external pager."
    ),
)

#: Declared kernel-backend conformances, keyed by adapter key.
KERNEL_BACKENDS: MappingProxyType[str, KernelBackendSpec] = MappingProxyType(
    {spec.key: spec for spec in (_FLASHINFER, _FLASH_ATTN, _TRITON, _TORCH_SDPA)}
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


def probe_kernel_backend(
    key: str,
    *,
    finder: Callable[[str], object | None] = importlib.util.find_spec,
) -> KernelBackendAvailability:
    """Probe whether ``key``'s library is importable here, without importing it.

    Args:
        key: A key of :data:`KERNEL_BACKENDS`.
        finder: Module finder, injectable so the probe is testable without real installs.

    Returns:
        A :class:`KernelBackendAvailability`. Absent libraries report ``available=False`` with a
        reason instead of raising, matching the repository's graceful-degradation rule.

    Raises:
        KeyError: When ``key`` is not a declared kernel backend.
    """
    try:
        spec = KERNEL_BACKENDS[key]
    except KeyError as exc:
        raise KeyError(
            f"unknown kernel backend {key!r}; declared: {sorted(KERNEL_BACKENDS)}"
        ) from exc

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
            f"{spec.pip_package} is not importable here{cuda_note}; published platforms: "
            f"{platforms}"
        ),
    )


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
    """Resolve a real library symbol to a standard stage, e.g. FlashInfer → ``StageIntent.DECODE``.

    Args:
        backend_key: A key of :data:`KERNEL_BACKENDS`.
        symbol: The library symbol to translate.

    Returns:
        The matching :class:`StageIntent`.

    Raises:
        KeyError: When the backend or symbol is unknown.
    """
    try:
        spec = KERNEL_BACKENDS[backend_key]
    except KeyError as exc:
        raise KeyError(
            f"unknown kernel backend {backend_key!r}; declared: {sorted(KERNEL_BACKENDS)}"
        ) from exc
    return KernelBackendStageMapping(spec).to_stage_intent(symbol)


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
    try:
        spec = KERNEL_BACKENDS[backend_key]
    except KeyError as exc:
        raise KeyError(
            f"unknown kernel backend {backend_key!r}; declared: {sorted(KERNEL_BACKENDS)}"
        ) from exc
    return KernelBackendStageMapping(spec).stage_intents_of_symbol(symbol)


__all__ = [
    "KERNEL_BACKENDS",
    "KernelBackendAvailability",
    "KernelBackendSpec",
    "KernelBackendStageMapping",
    "WheelPlatform",
    "probe_kernel_backend",
    "register_kernel_backends",
    "stage_intent_of_symbol",
    "stage_intents_of_symbol",
]
