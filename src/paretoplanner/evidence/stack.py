"""Runtime stack: which SDK actually produced a number.

The gap this closes: a record naming only ``vendor="qualcomm"`` cannot distinguish
a QAIRT/QNN graph running FP16 on the Hexagon HTP from a LiteRT GPU delegate
running the same model on the same Snapdragon. Those are different systems.

**Delegation, not duplication.** The LiteRT backend is taken from
``litert_lm.Backend`` — the real class hierarchy, serialised by the SDK's own
``get_name()`` — rather than restated as a local string enum that could drift.
Qualcomm's compute units are read from the package's protobuf ``ComputeUnit``
descriptor for the same reason.

What stays local is only what no package names: ``EdgeRuntime`` (which SDK
produced the number), ``DeviceKind`` (AI Hub's general/family/similar/proxy
distinction, which is documentation-level rather than an exported enum), and
``NumericsSpec`` (see below).

Three corrections here come from the Gemini-4-Neon edge review (2026-12-02):

* **(a)** A flat backend name discards ``CPU(thread_count)`` and
  ``GPU(gpu_decode_steps_per_sync)``, which change latency by multiples while
  producing identical names. The backend's resolved configuration is now stored.
* **(a)/#3** ``family`` was being treated as an exact target. It is not: a family
  device may be a different OEM SKU with different cooling, RAM and OS build.
  ``is_exact_target`` is now explicit and defaults to False.
* **(e)** ``dtype``/``quant`` strings hid that an NPU and a GPU running "W4A16"
  execute *different numerical functions*. ``NumericsSpec`` makes the difference
  machine-checkable, and a cross-unit speedup comparison requires a match.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from paretoplanner.edge.capabilities import (
    LITERT_LM_AVAILABLE,
    EdgeRuntime,
    backend_name,
    litert_backend_classes,
    qai_hub_compute_units,
)


class DeviceKind(StrEnum):
    """Qualcomm AI Hub device kinds.

    Only ``GENERAL`` is the device under test. ``FAMILY`` runs on some variant of
    the family, so the exact SKU may differ in cooling, RAM and OS build;
    ``SIMILAR`` and ``PROXY`` are stand-ins, and Qualcomm states a proxy's
    performance "will vary from what is published".
    """

    GENERAL = "general"
    FAMILY = "family"
    SIMILAR = "similar"
    PROXY = "proxy"


class ActivationDtype(StrEnum):
    """Explicit activation precision. Never "16-bit": int16 != fp16.

    A Hexagon NPU commonly runs W4A16 as 4-bit weights with **int16** affine
    activations and LUT-approximated transcendentals, whereas a mobile GPU runs
    the same nominal recipe as 4-bit weights dequantised to **fp16**. Those are
    different functions, so the bit-width alone does not identify the computation.
    """

    INT8 = "int8"
    INT16 = "int16"
    FP16 = "fp16"
    BF16 = "bf16"
    FP32 = "fp32"


class QuantMethod(StrEnum):
    RTN = "rtn"
    GPTQ = "gptq"
    AWQ = "awq"
    SPINQUANT = "spinquant"
    QAT = "qat"
    VENDOR = "vendor"
    NONE = "none"


class WeightGranularity(StrEnum):
    PER_TENSOR = "per_tensor"
    PER_CHANNEL = "per_channel"
    BLOCK = "block"


class NumericsSpec(BaseModel):
    """The numerical recipe, structurally. Two recipes are two systems.

    Without this an NPU latency number may be compared against a GPU number that
    ran a *more accurate* model, making the NPU look faster for a reason that has
    nothing to do with the hardware.
    """

    weight_dtype: str | None = None
    weight_granularity: WeightGranularity | None = None
    weight_block_size: int | None = Field(default=None, ge=1)
    weight_symmetric: bool | None = None
    activation_dtype: ActivationDtype | None = None
    accumulator_dtype: str | None = None
    kv_cache_dtype: str | None = None
    #: Layers usually left at higher precision (embed, lm_head, norms).
    embed_dtype: str | None = None
    lm_head_dtype: str | None = None
    norm_dtype: str | None = None
    quant_method: QuantMethod | None = None
    calibration_set_id: str | None = None

    def digest(self) -> str:
        """Every numeric field as one stable string, for measurement identity.

        Enumerated dynamically so a field added later cannot be forgotten here.
        """
        parts = []
        for name in sorted(type(self).model_fields):
            value = getattr(self, name)
            if value is None:
                continue
            parts.append(f"{name}={value.value if isinstance(value, StrEnum) else value}")
        return ";".join(parts)

    def comparable_to(self, other: NumericsSpec) -> bool:
        """Whether a latency ratio between two runs would be meaningful.

        Deliberately conservative: every recorded field must match. A field set
        on one side and unset on the other is *not* a match, because "unknown"
        cannot be shown equal to "int16" and the usual reason a field is missing
        is that it differed.
        """
        compared = (
            "weight_dtype",
            "weight_granularity",
            "weight_block_size",
            "activation_dtype",
            "kv_cache_dtype",
            "accumulator_dtype",
        )
        return all(getattr(self, name) == getattr(other, name) for name in compared)


#: Compute units the installed ``qai_hub`` package actually defines, lowercased.
QNN_COMPUTE_UNITS: tuple[str, ...] = tuple(u.lower() for u in qai_hub_compute_units())


def litert_backend_names() -> tuple[str, ...]:
    """Backend names as the SDK reports them (``get_name``), not as we assume."""
    names = []
    for cls in litert_backend_classes().values():
        try:
            names.append(backend_name(cls()))
        except Exception:
            # NPU raises on unsupported platforms; the name is still well-defined.
            names.append(cls.__name__.lower())
    return tuple(dict.fromkeys(names))


def _serialise_backend(backend: Any) -> dict[str, Any]:
    """All resolved fields of an SDK backend instance, via dataclasses.asdict.

    Discarding these is a real defect: ``CPU(thread_count=1)`` and
    ``CPU(thread_count=4)`` share a name but not a latency.
    """
    import dataclasses

    if backend is None or not dataclasses.is_dataclass(backend):
        return {}
    return {k: v for k, v in dataclasses.asdict(backend).items() if v is not None}


def backend_name_of(backend: Any) -> str:
    """The SDK's own name for a live backend object."""
    if not LITERT_LM_AVAILABLE:
        raise RuntimeError("litert_lm is not installed")
    return backend_name(backend)


def backend_config_of(backend: Any) -> dict[str, Any]:
    """A live SDK backend's resolved configuration, as stored on a record."""
    return _serialise_backend(backend)


def runtime_stack_for(backend: Any, **kwargs: Any) -> RuntimeStack:
    """Build a validated ``RuntimeStack`` from a live SDK backend object.

    A constructor rather than a mutating method: mutating a validated pydantic
    model bypasses its validators, so the coherence checks would not run on the
    backend that was just attached.
    """
    return RuntimeStack(
        runtime=kwargs.pop("runtime", EdgeRuntime.LITERT_LM),
        litert_backend=backend_name_of(backend),
        backend_config=backend_config_of(backend),
        **kwargs,
    )


class RuntimeStack(BaseModel):
    """The SDK path behind a measurement.

    Invariants enforced here, because each is a silent-corruption trap:

    1. A **proxy** device is not the device under test, so a record on one cannot
       claim the target's identity.
    2. A **family** device is not exact either: it may be a different SKU.
    3. A LiteRT **backend** is validated against the SDK's own set of backends.
    4. A **compute unit** is validated against the installed ``qai_hub`` enum.
    """

    runtime: EdgeRuntime

    # --- LiteRT-LM -------------------------------------------------------
    litert_backend: str | None = Field(
        default=None, description="SDK backend name: cpu | gpu | npu (from Backend.get_name)"
    )
    #: The backend's resolved dataclass fields, e.g. thread_count=4 or
    #: gpu_decode_steps_per_sync=1. Stored because they change latency by
    #: multiples while leaving the backend *name* identical.
    backend_config: dict[str, Any] = Field(default_factory=dict)
    vision_backend: str | None = None
    audio_backend: str | None = None
    litert_lm_version: str | None = None

    # --- Qualcomm Workbench ----------------------------------------------
    qai_hub_version: str | None = None
    qnn_runtime: str | None = Field(
        default=None, description="e.g. qnn_dlc, or a QNN context binary"
    )
    device_kind: DeviceKind | None = None
    #: True only for an exact SKU match. A ``family`` device is not exact.
    is_exact_target: bool = False
    compute_unit: str | None = Field(
        default=None, description="From the qai_hub ComputeUnit enum, lowercased"
    )
    qai_hub_job_id: str | None = None
    compile_job_id: str | None = None

    # --- numerics ---------------------------------------------------------
    numerics: NumericsSpec = Field(default_factory=NumericsSpec)

    # --- decoding ---------------------------------------------------------
    #: Draft model id and lookahead when speculative decoding is on. A boolean is
    #: not enough: the gain depends on both, and on the acceptance rate.
    spec_decode_draft: str | None = None
    spec_decode_length: int | None = Field(default=None, ge=0)

    notes: str = ""

    @model_validator(mode="after")
    def _stack_is_coherent(self) -> RuntimeStack:
        if self.runtime is EdgeRuntime.LITERT_LM:
            if self.litert_backend is None:
                raise ValueError("runtime=litert-lm requires litert_backend")
            known = litert_backend_names() if LITERT_LM_AVAILABLE else ()
            if known and self.litert_backend not in known:
                raise ValueError(
                    f"unknown LiteRT backend {self.litert_backend!r}; "
                    f"the installed SDK provides {sorted(known)}"
                )
        elif self.litert_backend is not None:
            raise ValueError(
                f"litert_backend is set but runtime={self.runtime.value}; "
                "the backend belongs to the LiteRT-LM path only"
            )

        if self.runtime is EdgeRuntime.QAI_HUB and self.device_kind is None:
            raise ValueError("runtime=qai-hub requires device_kind (a proxy is not the device)")

        if self.compute_unit is not None and QNN_COMPUTE_UNITS:
            allowed = {u for u in QNN_COMPUTE_UNITS if u != "unspecified"}
            if self.compute_unit not in allowed:
                raise ValueError(
                    f"unknown compute_unit {self.compute_unit!r}; the installed "
                    f"qai_hub package defines {sorted(allowed)}"
                )

        if self.device_kind is DeviceKind.PROXY and self.compute_unit is None:
            # Proxy metrics are always collected on the NPU per Qualcomm's docs;
            # leaving it unset would let a caller imply a CPU/GPU measurement
            # that cannot exist.
            raise ValueError("proxy devices are always profiled on the NPU; set compute_unit='npu'")

        if (
            self.device_kind
            in (
                DeviceKind.PROXY,
                DeviceKind.SIMILAR,
                DeviceKind.FAMILY,
            )
            and self.is_exact_target
        ):
            raise ValueError(
                f"device_kind={self.device_kind.value} is not an exact SKU "
                "match; is_exact_target must be False"
            )
        return self

    @property
    def is_target_measurement(self) -> bool:
        """False when the number describes a stand-in rather than the device."""
        return self.device_kind not in (DeviceKind.PROXY, DeviceKind.SIMILAR)

    @property
    def identity(self) -> str:
        """Stable string for grouping measurements that are comparable.

        Includes the backend's resolved configuration: two runs differing only in
        ``thread_count`` are not the same system.
        """
        config = ",".join(f"{k}={v}" for k, v in sorted(self.backend_config.items()))
        parts = [
            self.runtime.value,
            self.litert_backend or "",
            config,
            self.qnn_runtime or "",
            self.compute_unit or "",
            # The numerics digest, not a hand-picked subset: picking fields here
            # is how kv_cache_dtype and accumulator_dtype get silently dropped,
            # letting two different numerical functions share an identity.
            self.numerics.digest(),
            self.spec_decode_draft or "",
            str(self.spec_decode_length) if self.spec_decode_length else "",
        ]
        return "|".join(p for p in parts if p)


__all__ = [
    "ActivationDtype",
    "backend_config_of",
    "backend_name_of",
    "DeviceKind",
    "EdgeRuntime",
    "NumericsSpec",
    "QNN_COMPUTE_UNITS",
    "QuantMethod",
    "RuntimeStack",
    "WeightGranularity",
    "runtime_stack_for",
    "litert_backend_names",
]
