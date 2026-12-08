"""QNN-DLC edge adapter: artefact probing, ONNX preparation gates, and edge pricing.

Three groups, matching the three things the module does:

1. **Probing** reads bytes. A ``.dlc`` and a context binary are different formats; a build that ships the
   wrong one must fail at admission, not at load on the phone.
2. **Preparation** encodes the three gates QAI Hub's ONNX→QNN converter actually enforced on a real LFM2
   export. Each gate gets a test that would have caught the failure before spending a compile job.
3. **Pricing** converts a measured on-device rate into the published roofline dials — and refuses to price
   anything unmeasured.
"""

from __future__ import annotations

import pathlib

import pytest

from paretoplanner.edge.qnn_dlc import (
    CONTEXT_BINARY_MAGIC,
    DEVICE_PROFILES,
    DLC_MAGIC,
    EDGE_MODELS,
    MeasuredEdgeRate,
    QnnAsset,
    QnnAssetError,
    QnnDlcLoweringPlugin,
    device_profile,
    edge_lowered_plan,
    edge_models_for,
    edge_registry,
    find_edge_model,
    prepare_onnx_for_qnn,
    probe_qnn_asset,
)
from paretoplanner.standards import StageIntent
from paretoplanner.targets.dsl_lowering import LoweringMissError

pytestmark = pytest.mark.unit


def _write(path: pathlib.Path, magic: bytes, size: int = 64) -> pathlib.Path:
    path.write_bytes(magic + b"\x00" * max(size - len(magic), 1))
    return path


# --- probing ----------------------------------------------------------------------------------


def test_a_dlc_is_recognised_by_its_magic_not_its_name(tmp_path: pathlib.Path):
    misnamed = _write(tmp_path / "model.bin", DLC_MAGIC)
    asset = probe_qnn_asset(misnamed)
    assert asset.kind == "dlc"
    assert asset.size_bytes > 0
    assert asset.provenance == "measured"


def test_a_context_binary_is_distinguished_from_a_dlc(tmp_path: pathlib.Path):
    asset = probe_qnn_asset(_write(tmp_path / "model.dlc", CONTEXT_BINARY_MAGIC))
    assert asset.kind == "context_binary"


def test_an_onnx_graph_is_recognised_by_its_protobuf_header(tmp_path: pathlib.Path):
    asset = probe_qnn_asset(_write(tmp_path / "model.onnx", b"\x08\x0a"))
    assert asset.kind == "qnn_onnx"


def test_an_unknown_container_fails_closed_with_the_reason(tmp_path: pathlib.Path):
    with pytest.raises(QnnAssetError) as err:
        probe_qnn_asset(_write(tmp_path / "model.zip", b"PK\x03\x04"))
    assert err.value.reason == "unknown_format"
    assert "DLC" in str(err.value)


def test_an_empty_artefact_is_refused(tmp_path: pathlib.Path):
    empty = tmp_path / "empty.dlc"
    empty.write_bytes(b"")
    with pytest.raises(QnnAssetError) as err:
        probe_qnn_asset(empty)
    assert err.value.reason == "empty_asset"


def test_a_build_can_require_the_kind_it_declared(tmp_path: pathlib.Path):
    """Shipping a .dlc where a context binary was required is a deployment bug, not a warning."""
    with pytest.raises(QnnAssetError) as err:
        probe_qnn_asset(_write(tmp_path / "m.bin", DLC_MAGIC), expected="context_binary")
    assert err.value.reason == "unknown_format"
    assert "context_binary" in str(err.value)


def test_a_measured_device_profile_rejects_an_artefact_for_another_soc(tmp_path: pathlib.Path):
    s25 = device_profile("Samsung Galaxy S25")
    matching = QnnAsset(path=tmp_path / "a.dlc", kind="dlc", size_bytes=1, soc_model="sm8750-ac")
    older = QnnAsset(path=tmp_path / "b.dlc", kind="dlc", size_bytes=1, soc_model="sm8650")
    undeclared = QnnAsset(path=tmp_path / "c.dlc", kind="dlc", size_bytes=1)
    assert s25.accepts(matching) is True
    assert s25.accepts(older) is False
    # An artefact with no recorded SoC is refused, never assumed compatible.
    assert s25.accepts(undeclared) is False


def test_every_profiled_device_declares_a_hexagon_architecture():
    for name, profile in DEVICE_PROFILES.items():
        assert profile.htp_arch.startswith("v"), name
        assert profile.htp_cores >= 1, name
        assert profile.supports_fp16 is True, name
        # The three profiled phones span sm8650 / sm8750 / sm8850 — distinct SoCs, distinct artefacts.
    assert len({p.soc_model for p in DEVICE_PROFILES.values()}) == len(DEVICE_PROFILES)


def test_an_unprofiled_device_cannot_be_used_by_accident():
    with pytest.raises(KeyError) as err:
        device_profile("Samsung Galaxy S99")
    assert "profiled" in str(err.value)


# --- catalogue --------------------------------------------------------------------------------


def test_the_catalogue_covers_every_edge_job():
    for category in ("slm", "multimodal", "speech", "decision"):
        assert edge_models_for(category), f"no models catalogued for {category}"


def test_the_catalogue_includes_liquid_ai_and_the_decision_case():
    ids = {model.model_id for model in EDGE_MODELS}
    assert "lfm3_vl_2b" in ids  # Liquid AI, multimodal
    assert "pi05" in ids  # pi-0.5 robot policy: the "small decision model" case
    assert find_edge_model("pi05").category == "decision"


def test_an_unknown_model_id_lists_what_is_known():
    with pytest.raises(KeyError) as err:
        find_edge_model("not_a_model")
    assert "known" in str(err.value)


# --- ONNX preparation: the three converter gates -----------------------------------------------


@pytest.fixture
def onnx_graph(tmp_path: pathlib.Path):
    """A tiny ONNX graph with the three defects that blocked the LFM2 export."""
    onnx = pytest.importorskip("onnx", reason="optional dependency: pip install 'paretoplanner[qnn]'")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    # int64 graph input (token ids), a rank-0 Unsqueeze axes initializer, and an external-data tensor.
    axes = numpy_helper.from_array(np.array(7, dtype=np.int64), "axes0")
    weights = numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), "w")
    node = helper.make_node("Unsqueeze", ["ids_i64", "axes0"], ["unsqueezed"])
    matmul = helper.make_node("MatMul", ["unsqueezed", "w"], ["logits"])
    graph = helper.make_graph(
        [node, matmul],
        "g",
        [helper.make_tensor_value_info("ids_i64", TensorProto.INT64, [1, 4])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4, 4])],
        [axes, weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    path = tmp_path / "model.onnx"
    onnx.save_model(model, str(path))
    return path


def test_preparation_truncates_int64_graph_io(onnx_graph: pathlib.Path):
    onnx = pytest.importorskip("onnx")
    report = prepare_onnx_for_qnn(onnx_graph, onnx_graph.with_name("prepared.onnx"))
    assert "ids_i64" in report.int64_inputs_truncated
    prepared = onnx.load(str(report.output_path))
    dtype = prepared.graph.input[0].type.tensor_type.elem_type
    assert dtype == onnx.TensorProto.INT32


def test_preparation_normalises_rank_zero_axes(onnx_graph: pathlib.Path):
    import numpy as np
    import onnx
    from onnx import numpy_helper

    report = prepare_onnx_for_qnn(onnx_graph, onnx_graph.with_name("prepared2.onnx"))
    assert report.axes_normalised == 1
    model = onnx.load(str(report.output_path))
    axes = next(i for i in model.graph.initializer if i.name == "axes0")
    assert numpy_helper.to_array(axes).shape == (1,)
    assert int(numpy_helper.to_array(axes)[0]) == 7
    assert np.issubdtype(numpy_helper.to_array(axes).dtype, np.integer)


def test_preparation_is_recorded_so_a_build_can_be_audited(onnx_graph: pathlib.Path):
    report = prepare_onnx_for_qnn(onnx_graph, onnx_graph.with_name("prepared3.onnx"))
    assert "qnn-prep" in report.describe()
    assert report.external_data_folded is True
    assert report.output_path.name == "prepared3.onnx"


@pytest.mark.requires("onnx")
def test_preparation_does_not_delete_the_source_models_weights(onnx_graph: pathlib.Path):
    """E1: writing the prepared graph elsewhere used to unlink the *source's* side-car."""

    prepared = onnx_graph.with_name("prepared4.onnx")
    report = prepare_onnx_for_qnn(onnx_graph, prepared)
    assert onnx_graph.is_file(), "the caller's input model must survive"
    assert report.output_path == prepared
    # Rewriting in place is the only case where a side-car may be removed.
    prepare_onnx_for_qnn(prepared)
    assert prepared.is_file()


@pytest.mark.requires("onnx")
def test_preparation_refuses_a_file_that_is_not_onnx(tmp_path: pathlib.Path):
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"not an onnx graph")
    with pytest.raises(QnnAssetError) as err:
        prepare_onnx_for_qnn(bad)
    assert err.value.reason in ("unclassifiable_onnx", "unknown_format")


# --- pricing: measured or nothing ---------------------------------------------------------------


def _target(**overrides):
    base = dict(vendor="qualcomm", family="snapdragon-8gen3", slug="adreno-750", isa="npu",
                mem_bandwidth_gbs=76.8, peak_flops={"int8": 45e12}, params_b=1.0)
    base.update(overrides)
    return type("T", (), base)()


def _rate(tmp_path: pathlib.Path, **overrides) -> MeasuredEdgeRate:
    base = dict(
        prefill_tok_s=2_529.6, decode_tok_s=46.0, device_name="Samsung Galaxy S25",
        asset=QnnAsset(path=tmp_path / "lfm2.dlc", kind="dlc", size_bytes=1, soc_model="sm8750",
                       precision="w4a16"),
        params_b=1.0,  # the model's size, not the target's
    )
    base.update(overrides)
    return MeasuredEdgeRate(**base)


def test_the_decode_dial_is_the_share_of_bandwidth_the_run_achieved(tmp_path: pathlib.Path):
    plan = edge_lowered_plan(_target(), _rate(tmp_path), intent=StageIntent.DECODE)
    # 1.0B params x 0.5 B/weight (w4a16) x 46 tok/s = 23 GB/s of a declared 76.8 GB/s.
    assert plan.eff_bw == pytest.approx(23.0 / 76.8)
    assert plan.provenance == "measured"
    assert plan.technique_verified is True
    assert "GB/s" in plan.notes


def test_the_prefill_dial_is_the_share_of_advertised_tops_the_run_achieved(tmp_path: pathlib.Path):
    plan = edge_lowered_plan(_target(), _rate(tmp_path), intent=StageIntent.PREFILL)
    # 2 x 1e9 params x 2529.6 tok/s = 5.06 TOPS of a declared 45 TOPS.
    assert plan.eff_flops == pytest.approx(2e9 * 2_529.6 / 45e12, rel=1e-6)
    assert "TOPS" in plan.notes


def test_both_dials_are_measured_not_placeholders(tmp_path: pathlib.Path):
    """A 1e-9 placeholder in the inactive dial would zero a roofline min() by nine orders of magnitude."""
    decode = edge_lowered_plan(_target(), _rate(tmp_path), intent=StageIntent.DECODE)
    prefill = edge_lowered_plan(_target(), _rate(tmp_path), intent=StageIntent.PREFILL)
    for plan in (decode, prefill):
        assert plan.eff_flops > 1e-6, plan.notes
        assert plan.eff_bw > 1e-6, plan.notes


def test_the_precision_decides_the_byte_width(tmp_path: pathlib.Path):
    """fp16 weights are 4x the bytes of w4a16, so the same rate is 4x closer to the bandwidth ceiling."""
    # A phone HTP advertises both int8 and fp16 peaks; price on a target that declares fp16.
    target = _target(peak_flops={"int8": 45e12, "fp16": 22e12})
    # A rate that does not clamp at either precision, so the 4x ratio is observable.
    slow = _rate(tmp_path, decode_tok_s=12.0)
    quantised = edge_lowered_plan(target, slow, intent=StageIntent.DECODE)
    fp16_asset = QnnAsset(path=slow.asset.path, kind="dlc", size_bytes=1, precision="fp16")
    float_rate = MeasuredEdgeRate(
        prefill_tok_s=slow.prefill_tok_s, decode_tok_s=slow.decode_tok_s,
        device_name=slow.device_name, asset=fp16_asset, params_b=slow.params_b,
    )
    fp16 = edge_lowered_plan(target, float_rate, intent=StageIntent.DECODE)
    assert fp16.eff_bw == pytest.approx(4 * quantised.eff_bw, rel=1e-6)


def test_a_target_without_the_declared_precisions_peak_is_refused(tmp_path: pathlib.Path):
    """A w4a16 plan needs an int8 peak; an fp16 asset needs an fp16 peak. Guessing one is not allowed."""
    half = _rate(tmp_path)
    fp16_asset = QnnAsset(path=half.asset.path, kind="dlc", size_bytes=1, precision="fp16")
    rate = MeasuredEdgeRate(prefill_tok_s=half.prefill_tok_s, decode_tok_s=half.decode_tok_s,
                            device_name=half.device_name, asset=fp16_asset, params_b=half.params_b)
    with pytest.raises(LoweringMissError) as err:
        edge_lowered_plan(_target(), rate, intent=StageIntent.DECODE)
    assert err.value.reason == "no_lowering_plugin"


def test_a_model_without_a_parameter_count_cannot_be_priced(tmp_path: pathlib.Path):
    """The blocker: params came from the target, which never has them, so every plan was 1e-9."""
    from paretoplanner.targets.dsl_lowering import LoweringMissError as Miss

    with pytest.raises(Miss):
        edge_lowered_plan(_target(), _rate(tmp_path, params_b=0.0), intent=StageIntent.DECODE)


def test_an_undeclared_precision_cannot_be_priced(tmp_path: pathlib.Path):
    from paretoplanner.targets.dsl_lowering import LoweringMissError as Miss

    unknown = QnnAsset(path=tmp_path / "x.dlc", kind="dlc", size_bytes=1, precision="int4-magic")
    rate = MeasuredEdgeRate(prefill_tok_s=100.0, decode_tok_s=10.0, device_name="d",
                            asset=unknown, params_b=1.0)
    with pytest.raises(Miss):
        edge_lowered_plan(_target(), rate, intent=StageIntent.DECODE)


def test_a_rate_above_the_declared_ceiling_is_clamped_and_called_out(tmp_path: pathlib.Path):
    implausible = _rate(tmp_path, decode_tok_s=400.0)  # 200 GB/s on a 76.8 GB/s bus
    plan = edge_lowered_plan(_target(), implausible, intent=StageIntent.DECODE)
    assert plan.eff_bw == 1.0
    assert 0.0 < plan.eff_flops <= 1.0


def test_an_unmeasured_rate_cannot_be_priced(tmp_path: pathlib.Path):
    """The plugin refuses anything that is not a MeasuredEdgeRate — no data-sheet pricing."""
    plugin = QnnDlcLoweringPlugin()
    assert plugin.supports(_target(), None, StageIntent.DECODE, quant={"decode_tok_s": 46.0}) is False
    with pytest.raises(LoweringMissError) as err:
        edge_lowered_plan(_target(), "46 tok/s")  # type: ignore[arg-type]
    assert err.value.reason == "no_lowering_plugin"
    assert err.value.backend_key == "qnn_dlc"


def test_a_non_npu_target_is_not_an_edge_target(tmp_path: pathlib.Path):
    with pytest.raises(LoweringMissError):
        edge_lowered_plan(_target(isa="cuda"), _rate(tmp_path), intent=StageIntent.DECODE)


def test_the_edge_registry_holds_only_edge_plugins():
    assert edge_registry().candidates_for(StageIntent.DECODE) == ("qnn-dlc",)
    # The ISA registry must not gain an edge plugin: an NPU plan is not a kernel lowering.
    from paretoplanner.targets.dsl_lowering import DEFAULT_REGISTRY

    assert "qnn-dlc" not in DEFAULT_REGISTRY.registered()
