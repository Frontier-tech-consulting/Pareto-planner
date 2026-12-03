"""Edge layer: capability probing and metric mapping.

Four classes of bug these tests exist to catch, all of which produce numbers that
look fine and are wrong. The first two were in this module's first version; the
last two were found by the Gemini-4-Neon edge review (2026-12-02):

1. **Unit drift** — Qualcomm reports microseconds, our schema is milliseconds.
2. **Metric-kind drift** — a static-graph invocation is not a time-to-first-token,
   and not an inter-token latency either.
3. **Memory-kind drift** — peak runtime RAM is not artifact size on disk.
4. **Fabricated quantiles** — a p95 over a handful of non-stationary decode steps
   is just the maximum sample.

Assertions are against hand arithmetic and against the SDK's own values, never
round-tripped through the code that produced them.
"""

from __future__ import annotations

import pytest

from paretoplanner.edge import (
    DOCUMENTED_BACKENDS,
    LITERT_LM_AVAILABLE,
    QAI_HUB_AVAILABLE,
    EdgeRuntime,
    ExecutionAudit,
    FailureReason,
    GraphRole,
    ProbeLayer,
    bytes_to_mb,
    documented_support,
    litert_backend_classes,
    metrics_from_litert_published,
    metrics_from_litert_session,
    metrics_from_qai_hub,
    probe_host,
    probe_sdk_constructible,
    probe_target_device,
    qai_hub_compute_units,
    us_to_ms,
)
from paretoplanner.evidence import Metrics, RuntimeStack
from paretoplanner.evidence.metrics import MIN_SAMPLES_FOR_P95

# This module asserts behaviour against the SDKs themselves (backend names from
# ``Backend.get_name()``, compute units from the qai_hub protobuf descriptor,
# platform gates raised at construction). Those assertions are meaningless when
# the SDKs are absent, so the suite skips rather than degrading into a weaker
# test that would pass against our own fallbacks.
pytestmark = pytest.mark.skipif(
    not (LITERT_LM_AVAILABLE and QAI_HUB_AVAILABLE),
    reason="edge SDK contract suite: requires the [edge] extra",
)

from paretoplanner.evidence.stack import (  # noqa: E402 - after the module skip mark
    ActivationDtype,
    DeviceKind,
    NumericsSpec,
    WeightGranularity,
)

# Compute units come from the installed qai_hub package, not from us.
QNN_UNITS = qai_hub_compute_units()
NPU = "npu"


# --- unit conversion -------------------------------------------------------


def test_us_to_ms_is_exact_thousandfold():
    assert us_to_ms(1000) == 1.0
    assert us_to_ms(25_000) == 25.0
    assert us_to_ms(0) == 0.0


def test_us_to_ms_preserves_unknown_as_unknown():
    """None must not become 0.0: an unmeasured latency is not an instant one."""
    assert us_to_ms(None) is None


def test_bytes_to_mb_uses_mebibytes():
    assert bytes_to_mb(1024 * 1024) == 1.0
    assert bytes_to_mb(None) is None


# --- Qualcomm execution_summary mapping ------------------------------------


def test_qai_hub_times_convert_from_microseconds():
    """A missed 1000x here understates latency by three orders of magnitude."""
    metrics = metrics_from_qai_hub(
        {
            "estimated_inference_time": 25_000,      # 25 ms
            "first_load_time": 1_200_000,            # 1.2 s
            "warm_load_time": 300_000,               # 0.3 s
            "compile_time": 90_000_000,              # 90 s
        },
        graph_role=GraphRole.DECODE_STEP,
    )
    assert metrics.graph_exec_ms == pytest.approx(25.0)
    assert metrics.first_load_ms == pytest.approx(1_200.0)
    assert metrics.warm_load_ms == pytest.approx(300.0)
    assert metrics.compile_ms == pytest.approx(90_000.0)


def test_qai_hub_graph_time_never_becomes_ttft_or_itl():
    """One static-graph invocation is neither a TTFT nor an inter-token interval.

    An LLM is normally split into several graphs, and a graph run excludes
    sampling and host KV bookkeeping, so assigning this to ``itl_*`` would
    compare a lower bound against an end-to-end measurement. Asserted as an
    absence, because a wrong value would pass any assertion on the number itself.
    """
    metrics = metrics_from_qai_hub(
        {"estimated_inference_time": 25_000}, graph_role=GraphRole.DECODE_STEP
    )
    assert metrics.graph_exec_ms == pytest.approx(25.0)
    assert metrics.ttft_p50_ms is None
    assert metrics.ttft_p95_ms is None
    assert metrics.itl_p50_ms is None
    assert metrics.itl_p95_ms is None


def test_qai_hub_requires_a_graph_role():
    """Without a role the profile number cannot be interpreted.

    Defaulting to 'decode' would silently mislabel every prefill and encoder job,
    so the parameter is mandatory rather than optional.
    """
    with pytest.raises(TypeError):
        metrics_from_qai_hub({"estimated_inference_time": 25_000})  # type: ignore[call-arg]


def test_qai_hub_peak_ram_is_not_artifact_size():
    """Peak runtime RAM drives the OOM kill; bytes on disk do not."""
    metrics = metrics_from_qai_hub(
        {"estimated_inference_peak_memory": 1024**3},
        graph_role=GraphRole.FULL_MODEL,
    )
    assert metrics.peak_ram_mb == pytest.approx(1024.0)
    assert metrics.artifact_size_mb is None


def test_qai_hub_memory_range_keeps_both_bounds():
    """Qualcomm added the range because the point estimate is noisy.

    Collapsing to one number would throw away the reason it exists.
    """
    metrics = metrics_from_qai_hub(
        {"inference_memory_increase_range": (10 * 1024 * 1024, 40 * 1024 * 1024)},
        graph_role=GraphRole.DECODE_STEP,
    )
    assert metrics.ram_increase_low_mb == pytest.approx(10.0)
    assert metrics.ram_increase_high_mb == pytest.approx(40.0)


def test_qai_hub_missing_keys_stay_none():
    metrics = metrics_from_qai_hub({}, graph_role=GraphRole.DECODE_STEP)
    assert metrics.graph_exec_ms is None
    assert metrics.first_load_ms is None
    assert metrics.compile_ms is None


# --- LiteRT-LM mapping -----------------------------------------------------


def test_litert_published_table_maps_ttft_seconds_to_ms():
    metrics = metrics_from_litert_published(
        prefill_tok_s=557, decode_tok_s=47, ttft_s=1.8, peak_cpu_memory_mb=1733
    )
    assert metrics.ttft_p50_ms == pytest.approx(1800.0)
    assert metrics.prefill_tok_s_per_gpu == pytest.approx(557.0)
    assert metrics.tok_s_per_gpu == pytest.approx(47.0)
    assert metrics.peak_ram_mb == pytest.approx(1733.0)


def test_litert_benchmark_info_uses_the_engines_own_numbers():
    """The native C++ BenchmarkInfo path is preferred over client-side timing.

    Verified field names from litert_lm 0.20.0: init_time_in_second,
    time_to_first_token_in_second, last_prefill_token_count,
    last_prefill_tokens_per_second, last_decode_token_count,
    last_decode_tokens_per_second.
    """

    class FakeBenchmarkInfo:
        init_time_in_second = 0.75
        time_to_first_token_in_second = 0.18
        last_prefill_token_count = 128
        last_prefill_tokens_per_second = 711.0
        last_decode_token_count = 64
        last_decode_tokens_per_second = 47.5

    from paretoplanner.edge import metrics_from_litert_benchmark_info

    metrics = metrics_from_litert_benchmark_info(FakeBenchmarkInfo())
    assert metrics.ttft_p50_ms == pytest.approx(180.0)
    assert metrics.prefill_tok_s_per_gpu == pytest.approx(711.0)
    assert metrics.tok_s_per_gpu == pytest.approx(47.5)
    assert metrics.n_samples == 64
    # The engine reports a mean rate, not a distribution, so no quantile is
    # invented from it.
    assert metrics.itl_p50_ms is None


def test_litert_session_computes_quantiles_from_samples_not_assumptions():
    steps = [0.010, 0.011, 0.012, 0.013, 0.050]  # one slow tail step
    metrics = metrics_from_litert_session(
        prefill_s=0.5,
        first_token_s=0.25,
        decode_steps_s=steps,
        prompt_tokens=100,
        output_tokens=5,
    )
    assert metrics.ttft_p50_ms == pytest.approx(250.0)
    assert metrics.itl_p50_ms == pytest.approx(12.0)  # median
    assert metrics.n_samples == 5
    assert metrics.prefill_tok_s_per_gpu == pytest.approx(200.0)
    assert metrics.tok_s_per_gpu == pytest.approx(5 / 0.096)


def test_p95_is_refused_below_the_sample_floor():
    """A p95 over 5 samples is the maximum sample, not a tail estimate.

    Reporting it would dress up a single outlier as a distribution.
    """
    steps = [0.010, 0.011, 0.012, 0.013, 0.050]
    metrics = metrics_from_litert_session(
        prefill_s=None,
        first_token_s=None,
        decode_steps_s=steps,
        prompt_tokens=None,
        output_tokens=None,
    )
    assert metrics.n_samples == len(steps)
    assert metrics.itl_p95_ms is None


def test_p95_is_emitted_once_the_sample_floor_is_met():
    """Nearest-rank p95 = ordered[ceil(0.95*n)-1].

    At n=40 that is index 37, so 3 tail samples are needed for the tail to be
    what p95 reports. One outlier in 40 is *not* a p95 -- which is the whole
    reason a sample floor exists.
    """
    steps = [0.010] * (MIN_SAMPLES_FOR_P95 - 3) + [0.100] * 3
    metrics = metrics_from_litert_session(
        prefill_s=None,
        first_token_s=None,
        decode_steps_s=steps,
        prompt_tokens=None,
        output_tokens=None,
    )
    assert metrics.n_samples == MIN_SAMPLES_FOR_P95
    assert metrics.itl_p95_ms == pytest.approx(100.0)


def test_a_single_outlier_is_not_reported_as_p95():
    """A p95 must summarise a distribution, not promote one outlier."""
    steps = [0.010] * (MIN_SAMPLES_FOR_P95 - 1) + [0.100]
    metrics = metrics_from_litert_session(
        prefill_s=None,
        first_token_s=None,
        decode_steps_s=steps,
        prompt_tokens=None,
        output_tokens=None,
    )
    assert metrics.itl_p95_ms == pytest.approx(10.0)


def test_litert_session_records_the_kv_length_quantiles_were_measured_at():
    """Decode cost rises monotonically with context; a quantile without kv_len is
    uninterpretable."""
    metrics = metrics_from_litert_session(
        prefill_s=None,
        first_token_s=None,
        decode_steps_s=[0.012],
        prompt_tokens=None,
        output_tokens=None,
        kv_len_start=4096,
    )
    assert metrics.kv_len_start == 4096


def test_litert_session_without_decode_samples_leaves_throughput_none():
    metrics = metrics_from_litert_session(
        prefill_s=None,
        first_token_s=None,
        decode_steps_s=None,
        prompt_tokens=None,
        output_tokens=None,
    )
    assert metrics.tok_s_per_gpu is None
    assert metrics.itl_p50_ms is None


# --- capability probing ----------------------------------------------------


def test_probe_reports_every_requested_backend():
    host = probe_host()
    assert len(host.probes) == 3
    # The backend names are the SDK's own (Backend.get_name), so assert against
    # the classes the package reports rather than a list we wrote down.
    expected = {cls.__name__.lower() for cls in litert_backend_classes().values()}
    assert {p.backend for p in host.probes} == expected


def test_cpu_and_gpu_construct_on_any_host_running_this_suite():
    """If either failed here the SDK install is broken, not the machine."""
    host = probe_host()
    assert host.supports("cpu")
    assert host.supports("gpu")


def test_construction_is_reported_as_a_preflight_not_hardware_proof():
    """``GPU()`` constructs with no Metal/Vulkan/OpenCL driver present.

    So a constructible backend must not be reported as verified hardware, or a
    record could claim a GPU measurement that never ran on a GPU.
    """
    probe = probe_sdk_constructible("gpu")
    assert probe.available is True
    assert probe.layer is ProbeLayer.SDK_CONSTRUCTIBLE
    assert probe.proves_hardware is False

    host = probe_host()
    assert "gpu" in host.available_backends
    assert host.verified("gpu") is False
    assert host.hardware_verified_backends == ()


def test_target_probe_refuses_to_claim_verification_without_an_engine():
    """Layer 2 needs a model; until it runs, the honest answer is 'not verified'."""
    probe = probe_target_device("gpu")
    assert probe.available is False
    assert probe.layer is ProbeLayer.TARGET_EXECUTED
    assert "not verified" in probe.detail


def test_npu_probe_reports_the_platform_gate_rather_than_lying():
    """NPU is Android or Windows/OpenVINO only.

    On macOS and Linux the constructor raises, so a static capability table that
    said 'NPU available' would be wrong. The probe must record the refusal and
    the reason code, not swallow it.
    """
    probe = probe_sdk_constructible("npu")
    if probe.available:
        # Only possible on Windows with OpenVINO, or Android.
        assert probe.reason is FailureReason.OK
    else:
        assert probe.reason in {
            FailureReason.PLATFORM_UNSUPPORTED,
            FailureReason.NOT_INSTALLED,
        }
        assert probe.detail  # the vendor's own words are kept


def test_host_profile_captures_versions_for_reproducibility():
    host = probe_host()
    assert host.litert_lm_version is not None
    assert host.qai_hub_version is not None
    assert host.system and host.machine and host.python


def test_documented_matrix_covers_the_platforms_the_sdk_ships_on():
    for system in ("Android", "iOS", "Linux", "Windows"):
        assert system in DOCUMENTED_BACKENDS
    assert documented_support("Darwin", "npu") is False
    assert documented_support("Windows", "npu") is True
    assert documented_support("Plan9", "cpu") is None


# --- execution audit: partial delegation ----------------------------------


def test_partial_delegation_is_detected_and_fails_the_purity_check():
    """Mobile NPU/GPU runtimes silently fall back unsupported ops to the CPU.

    A run labelled ``npu`` whose wall time is 35% CPU fallback is not an NPU
    measurement, so it must not enter a per-unit frontier.
    """
    audit = ExecutionAudit(
        ops_by_unit={"npu": 210, "cpu": 12},
        time_fraction_by_unit={"npu": 0.65, "cpu": 0.35},
        num_partitions=4,
        fallback_ops=("GELU",),
    )
    assert audit.partial_delegation is True
    assert audit.dominant_unit() == "npu"
    assert audit.is_pure("npu") is False


def test_a_clean_run_is_pure():
    audit = ExecutionAudit(
        ops_by_unit={"npu": 222},
        time_fraction_by_unit={"npu": 1.0},
        num_partitions=1,
    )
    assert audit.partial_delegation is False
    assert audit.is_pure("npu") is True


def test_purity_fails_closed_without_audit_data():
    """No audit means we cannot claim purity; assuming it would be a guess."""
    assert ExecutionAudit().is_pure("npu") is False


# --- runtime stack identity ------------------------------------------------


def test_llmd_and_litert_are_different_systems_on_the_same_chip():
    litert = RuntimeStack(
        runtime=EdgeRuntime.LITERT_LM,
        litert_backend="gpu",
        numerics=NumericsSpec(weight_dtype="fp16", activation_dtype=ActivationDtype.FP16),
    )
    qnn = RuntimeStack(
        runtime=EdgeRuntime.QAI_HUB,
        device_kind=DeviceKind.GENERAL,
        qnn_runtime="qnn_dlc",
        compute_unit=NPU,
        numerics=NumericsSpec(weight_dtype="fp16", activation_dtype=ActivationDtype.FP16),
    )
    assert litert.identity != qnn.identity


def test_backend_configuration_changes_identity_even_when_the_name_does_not():
    """CPU(thread_count=1) and CPU(thread_count=4) share a name, not a latency."""
    one = RuntimeStack(
        runtime=EdgeRuntime.LITERT_LM, litert_backend="cpu", backend_config={"thread_count": 1}
    )
    four = RuntimeStack(
        runtime=EdgeRuntime.LITERT_LM, litert_backend="cpu", backend_config={"thread_count": 4}
    )
    assert one.litert_backend == four.litert_backend
    assert one.identity != four.identity


def test_with_backend_records_the_sdks_resolved_configuration():
    """The SDK object itself is the source of the config, not a caller's guess."""
    import dataclasses

    from litert_lm import Backend

    from paretoplanner.evidence.stack import backend_config_of, backend_name

    backend = Backend.CPU(thread_count=4)
    config = backend_config_of(backend)
    assert backend_name(backend) == "cpu"
    assert config.get("thread_count") == 4
    assert set(config) <= {f.name for f in dataclasses.fields(Backend.CPU)}

    stack = RuntimeStack(
        runtime=EdgeRuntime.LITERT_LM, litert_backend=backend_name(backend), backend_config=config
    )
    assert stack.backend_config.get("thread_count") == 4


def test_quantisation_change_alters_stack_identity():
    fp16 = RuntimeStack(
        runtime=EdgeRuntime.LITERT_LM,
        litert_backend="gpu",
        numerics=NumericsSpec(weight_dtype="w4", activation_dtype=ActivationDtype.FP16),
    )
    int16 = RuntimeStack(
        runtime=EdgeRuntime.LITERT_LM,
        litert_backend="gpu",
        numerics=NumericsSpec(weight_dtype="w4", activation_dtype=ActivationDtype.INT16),
    )
    assert fp16.identity != int16.identity


def test_a_cross_unit_speedup_requires_matching_numerics():
    """W4A16 on a Hexagon NPU is int16 activations; on a mobile GPU it is fp16.

    Those are different functions, so a latency ratio between them would compare
    a degraded model against an accurate one.
    """
    npu = NumericsSpec(
        weight_dtype="w4",
        weight_granularity=WeightGranularity.PER_CHANNEL,
        activation_dtype=ActivationDtype.INT16,
        kv_cache_dtype="int8",
        accumulator_dtype="int32",
    )
    gpu = NumericsSpec(
        weight_dtype="w4",
        weight_granularity=WeightGranularity.PER_CHANNEL,
        activation_dtype=ActivationDtype.FP16,
        kv_cache_dtype="int8",
        accumulator_dtype="int32",
    )
    assert npu.comparable_to(npu) is True
    assert npu.comparable_to(gpu) is False


def test_numerics_comparison_treats_unknown_as_incomparable():
    """'Unknown' cannot be shown equal to 'int16', so it fails closed."""
    unknown = NumericsSpec()
    known = NumericsSpec(weight_dtype="w4", activation_dtype=ActivationDtype.INT16)
    assert unknown.comparable_to(known) is False


def test_litert_runtime_requires_a_backend():
    with pytest.raises(ValueError, match="requires litert_backend"):
        RuntimeStack(runtime=EdgeRuntime.LITERT_LM)


def test_backend_rejected_on_a_non_litert_runtime():
    with pytest.raises(ValueError, match="backend belongs to the LiteRT-LM path"):
        RuntimeStack(runtime=EdgeRuntime.QAI_HUB, litert_backend="gpu")


def test_qai_hub_requires_a_device_kind():
    with pytest.raises(ValueError, match="requires device_kind"):
        RuntimeStack(runtime=EdgeRuntime.QAI_HUB)


def test_proxy_devices_are_not_target_measurements():
    """Qualcomm: proxy metrics 'will vary from what is published'."""
    proxy = RuntimeStack(
        runtime=EdgeRuntime.QAI_HUB,
        device_kind=DeviceKind.PROXY,
        compute_unit=NPU,
    )
    assert proxy.is_target_measurement is False

    real = RuntimeStack(
        runtime=EdgeRuntime.QAI_HUB,
        device_kind=DeviceKind.GENERAL,
        compute_unit=NPU,
        is_exact_target=True,
    )
    assert real.is_target_measurement is True


def test_proxy_requires_npu_because_that_is_how_proxy_is_measured():
    with pytest.raises(ValueError, match="always profiled on the NPU"):
        RuntimeStack(runtime=EdgeRuntime.QAI_HUB, device_kind=DeviceKind.PROXY)


def test_similar_device_is_also_not_a_target_measurement():
    similar = RuntimeStack(
        runtime=EdgeRuntime.QAI_HUB, device_kind=DeviceKind.SIMILAR, compute_unit="gpu"
    )
    assert similar.is_target_measurement is False


def test_a_family_device_cannot_claim_to_be_an_exact_target():
    """A family device may be a different OEM SKU: cooling, RAM and OS differ."""
    with pytest.raises(ValueError, match="not an exact SKU match"):
        RuntimeStack(
            runtime=EdgeRuntime.QAI_HUB,
            device_kind=DeviceKind.FAMILY,
            compute_unit=NPU,
            is_exact_target=True,
        )

    family = RuntimeStack(
        runtime=EdgeRuntime.QAI_HUB, device_kind=DeviceKind.FAMILY, compute_unit=NPU
    )
    assert family.is_exact_target is False


def test_backend_names_come_from_the_sdk_not_from_us():
    """The name must match ``Backend.get_name``; a local enum could drift."""
    classes = litert_backend_classes()
    assert classes, "litert_lm should be installed for this suite"
    for name, cls in classes.items():
        assert name.lower() == cls.__name__.lower()


def test_compute_units_are_read_from_the_qai_hub_enum():
    """Reading the descriptor is the only way to stay correct if a unit is added."""
    assert "cpu" in QNN_UNITS and "gpu" in QNN_UNITS and "npu" in QNN_UNITS


def test_unknown_compute_unit_is_rejected_against_the_sdk_enum():
    with pytest.raises(ValueError, match="unknown compute_unit"):
        RuntimeStack(
            runtime=EdgeRuntime.QAI_HUB,
            device_kind=DeviceKind.GENERAL,
            compute_unit="tpu",
        )


def test_unknown_litert_backend_is_rejected_against_the_sdk_set():
    with pytest.raises(ValueError, match="unknown LiteRT backend"):
        RuntimeStack(runtime=EdgeRuntime.LITERT_LM, litert_backend="tensorcore")


def test_backend_naming_is_identical_with_and_without_the_sdk():
    """A backend must not change name depending on whether the package imports.

    Otherwise the same probe result would key differently on a machine without
    the extra installed, and a capability decision could silently miss.
    """
    installed = {p.backend for p in probe_host().probes}
    import builtins
    import sys

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.split(".")[0] == "litert_lm":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    saved = {k: v for k, v in sys.modules.items() if k.startswith("litert_lm")}
    for key in saved:
        del sys.modules[key]
    builtins.__import__ = blocked
    try:
        from importlib import reload

        import paretoplanner.edge.capabilities as caps

        reloaded = reload(caps)
        degraded = {p.backend for p in reloaded.probe_host().probes}
    finally:
        builtins.__import__ = real_import
        sys.modules.update(saved)
        reload(caps)

    assert degraded == installed


def test_metrics_rejects_negative_values():
    """A negative latency is a bug in the adapter, not a fast run."""
    with pytest.raises(ValueError):
        Metrics(itl_p50_ms=-1.0)


def test_identity_covers_every_numeric_field_not_a_hand_picked_subset():
    """A hand-picked identity list silently drops fields added later.

    kv_cache_dtype and accumulator_dtype change latency materially, so two runs
    differing only in those are not the same system and must not share an
    identity.
    """
    base = dict(
        runtime=EdgeRuntime.LITERT_LM,
        litert_backend="gpu",
        numerics=NumericsSpec(
            weight_dtype="w4",
            activation_dtype=ActivationDtype.FP16,
            kv_cache_dtype="fp16",
            accumulator_dtype="fp32",
        ),
    )
    fp16_cache = RuntimeStack(**base)
    int8_cache = RuntimeStack(
        runtime=EdgeRuntime.LITERT_LM,
        litert_backend="gpu",
        numerics=NumericsSpec(
            weight_dtype="w4",
            activation_dtype=ActivationDtype.FP16,
            kv_cache_dtype="int8",
            accumulator_dtype="fp32",
        ),
    )
    assert fp16_cache.identity != int8_cache.identity

    # And the digest must actually enumerate the declared fields.
    digests = fp16_cache.numerics.digest()
    for name in NumericsSpec.model_fields:
        value = getattr(fp16_cache.numerics, name)
        if value is not None:
            assert f"{name}=" in digests
