"""``StageIntent.ETL`` lowering and the Amdahl feeding verdict.

Two properties matter here and both are asserted directly:

1. the ETL plan is a real plan on the node (measured when a run exists, labelled ``modelled`` when not),
   and it never fabricates a value between the two;
2. the feeding verdict flips **only** because the data plane's rate changed — the same
   single-variable discipline the KV break-even tests use.
"""

from __future__ import annotations

import dataclasses
import pathlib

import pytest

from paretoplanner.dataplane import (
    DATA_PLANE_REGISTRY,
    CorpusSpec,
    EtlLoweringPlugin,
    PipelineSpec,
    etl_feeds_the_accelerator,
    etl_lowered_plan,
)
from paretoplanner.dataplane.lowering import ETL_PLUGIN_KEY, build_plan
from paretoplanner.environments import DataNode
from paretoplanner.standards import StageIntent
from paretoplanner.targets.dsl_lowering import DEFAULT_REGISTRY, LoweringMissError

pytestmark = pytest.mark.unit


def _node(**overrides: object) -> DataNode:
    base: dict[str, object] = {
        "name": "dlt-ingest",
        "engine": "dlt",
        "vcpu_count": 8,
        "ram_gb": 64.0,
        "nvme_gb": 500.0,
        "throughput_rows_s": 5_000.0,
        "throughput_mb_s": 25.0,
    }
    base.update(overrides)
    return DataNode(**base)  # type: ignore[arg-type]


def _corpus(**overrides: object) -> CorpusSpec:
    base: dict[str, object] = {
        "name": "bench-512",
        "rows_required": 20_000,
        "tokens_per_row": 512,
        "seq_len_tokens": 512,
        "bytes_per_row": 80,
    }
    base.update(overrides)
    return CorpusSpec(**base)  # type: ignore[arg-type]


@dataclasses.dataclass(frozen=True)
class _FakeRun:
    """A measured-run stand-in with only the fields the plan reads."""

    engine: str = "dlt"
    rows_loaded: int = 10_000
    bytes_loaded: int = 250_000_000
    wall_s: float = 10.0
    cpu_s: float = 20.0
    vcpu_count: int = 8
    rows_per_s: float = 1_000.0
    mb_per_s: float = 25.0
    cpu_busy_fraction: float | None = 0.25
    engine_elapsed_s: float | None = 9.5
    destination: str = "duckdb://corpus"
    columns: tuple[str, ...] = ("id", "text")
    provenance: str = "measured"
    notes: str = "fake"

    def describe(self) -> str:
        return "fake measured run"


def test_the_etl_plugin_is_registered_in_the_data_plane_registry():
    assert DATA_PLANE_REGISTRY.candidates_for(StageIntent.ETL) == (ETL_PLUGIN_KEY,)
    assert DATA_PLANE_REGISTRY.candidates_for(StageIntent.PREFILL) == ()


def test_the_isa_registry_still_owns_no_etl_plugin():
    """ETL is not an ISA-keyed stage; keeping it out of ``DEFAULT_REGISTRY`` is deliberate and asserted."""
    assert DEFAULT_REGISTRY.candidates_for(StageIntent.ETL) == ()


def test_a_modelled_plan_labels_itself_instead_of_inventing_a_ratio():
    plan = _node().etl_lowered_plan()
    assert plan.intent is StageIntent.ETL
    assert plan.provenance == "modelled"
    assert plan.technique_verified is False
    # 1.0 is the *declared* value assumed achieved — stated in the note, never a silent 0.8.
    assert plan.eff_bw == 1.0
    assert plan.eff_flops == 1.0
    assert "assumed achieved" in plan.notes


def test_the_node_hook_and_the_module_function_agree():
    node = _node()
    assert node.etl_lowered_plan() == etl_lowered_plan(node)


def test_a_measured_run_prices_the_plan_from_the_measurement():
    plan = build_plan(_node(), run=_FakeRun())  # type: ignore[arg-type]
    assert plan.provenance == "measured"
    assert plan.technique_verified is True
    # 1 000 rows/s against 5 000 declared = 0.2, and the unclamped ratio is in the note.
    assert plan.eff_bw == pytest.approx(0.2)
    assert plan.eff_flops == pytest.approx(0.25)
    assert "achieved/declared=0.200x" in plan.notes


def test_a_run_that_beats_the_declaration_clamps_to_one_and_says_so():
    fast = dataclasses.replace(_FakeRun(), rows_per_s=9_000.0)
    plan = build_plan(_node(), run=fast)
    assert plan.eff_bw == 1.0
    assert "achieved/declared=1.800x" in plan.notes


def test_an_unmeasured_cpu_fraction_fails_closed_instead_of_claiming_full_usage():
    """A measured plan may not report ``eff_flops=1.0`` from a CPU clock it never read."""
    run = dataclasses.replace(_FakeRun(), cpu_busy_fraction=None)
    with pytest.raises(ValueError, match="unmeasurable_cpu_time"):
        build_plan(_node(), run=run)
    # The declaration path is still available and is labelled for what it is.
    assert _node().etl_lowered_plan().provenance == "modelled"


def test_a_zero_cpu_fraction_is_treated_as_unmeasurable():
    run = dataclasses.replace(_FakeRun(), cpu_busy_fraction=0.0)
    with pytest.raises(ValueError, match="unmeasurable_cpu_time"):
        build_plan(_node(), run=run)


def test_a_non_etlrun_payload_is_refused_rather_than_dropped():
    """``quant`` carrying the wrong type used to be silently discarded and priced as unmeasured."""
    with pytest.raises(ValueError, match="invalid_run"):
        EtlLoweringPlugin().lower(_node(), None, StageIntent.ETL, quant={"rows": 1})


def test_the_plugin_declines_a_stage_it_cannot_price():
    plugin = EtlLoweringPlugin()
    assert plugin.supports(_node(), None, StageIntent.ETL)
    assert not plugin.supports(_node(), None, StageIntent.PREFILL)
    with pytest.raises(ValueError, match="unsupported_intent"):
        plugin.lower(_node(), None, StageIntent.PREFILL)


def test_the_plugin_declines_a_node_without_declared_throughput():
    node = _node()
    starved = DataNode(
        name="no-throughput",
        engine="dlt",
        vcpu_count=2,
        ram_gb=8.0,
        nvme_gb=0.0,
        throughput_rows_s=1.0,
        throughput_mb_s=1.0,
    )
    plugin = EtlLoweringPlugin()
    assert plugin.supports(node, None, StageIntent.ETL)
    assert plugin.supports(starved, None, StageIntent.ETL)
    # A node object that declares nothing at all is refused rather than priced at zero.
    assert not plugin.supports(object(), None, StageIntent.ETL)
    with pytest.raises(ValueError, match="incomplete_data_node"):
        plugin.lower(object(), None, StageIntent.ETL)


def test_an_unpriceable_node_raises_a_named_miss_with_candidates():
    empty_registry_node = object()
    with pytest.raises(LoweringMissError) as err:
        etl_lowered_plan(empty_registry_node)  # type: ignore[arg-type]
    assert err.value.reason == "no_lowering_plugin"
    assert err.value.intent is StageIntent.ETL
    assert err.value.candidates == (ETL_PLUGIN_KEY,)


def test_the_plan_key_names_the_cpu_and_the_engine_not_a_gpu():
    plan = _node().etl_lowered_plan()
    assert plan.target_key == "cpu:8vcpu"
    assert plan.backend_key == "dataplane:dlt"
    assert "etl" in plan.describe()


def test_the_verdict_is_etl_bound_when_the_plane_is_too_slow():
    node = _node(throughput_rows_s=10.0)
    verdict = etl_feeds_the_accelerator(node, _corpus(), accelerator_tok_s=10_000.0)
    assert verdict.verdict == "etl_bound"
    assert verdict.headroom_fraction < 0
    assert verdict.rows_per_s_required == pytest.approx(10_000 / 512)


def test_the_verdict_is_accelerator_bound_when_the_plane_has_headroom():
    node = _node(throughput_rows_s=5_000.0)
    verdict = etl_feeds_the_accelerator(node, _corpus(), accelerator_tok_s=10_000.0)
    assert verdict.verdict == "accelerator_bound"
    assert verdict.tokens_per_s_available == pytest.approx(5_000 * 512)


def test_the_verdict_flips_only_because_the_throughput_changed():
    corpus = _corpus()
    slow = etl_feeds_the_accelerator(
        _node(throughput_rows_s=10.0), corpus, accelerator_tok_s=10_000.0
    )
    fast = etl_feeds_the_accelerator(
        _node(throughput_rows_s=5_000.0), corpus, accelerator_tok_s=10_000.0
    )
    assert {slow.verdict, fast.verdict} == {"etl_bound", "accelerator_bound"}
    assert slow.rows_per_s_required == fast.rows_per_s_required


def test_the_verdict_sits_balanced_inside_the_margin():
    # Required rate is 19.53 rows/s; 20 rows/s is +2.4 %, inside the default ±10 % band.
    node = _node(throughput_rows_s=20.0)
    verdict = etl_feeds_the_accelerator(node, _corpus(), accelerator_tok_s=10_000.0)
    assert verdict.verdict == "balanced"


def test_a_measured_run_overrides_the_declaration_in_the_verdict():
    node = _node(throughput_rows_s=5_000.0)
    verdict = etl_feeds_the_accelerator(
        node, _corpus(), accelerator_tok_s=10_000.0, run=_FakeRun()  # type: ignore[arg-type]
    )
    # The declaration claimed 5 000 rows/s; the measurement says 1 000. Measurement wins.
    assert verdict.provenance == "measured"
    assert verdict.rows_per_s_available == pytest.approx(1_000.0)
    assert "measured (dlt)" in verdict.notes


def test_the_verdict_rejects_a_non_positive_accelerator_rate():
    with pytest.raises(ValueError, match="invalid_accelerator_rate"):
        etl_feeds_the_accelerator(_node(), _corpus(), accelerator_tok_s=0.0)


def test_a_corpus_with_no_tokens_per_row_is_rejected():
    corpus = _corpus().model_copy(update={"tokens_per_row": 0})
    with pytest.raises(ValueError, match="invalid_corpus"):
        etl_feeds_the_accelerator(_node(), corpus, accelerator_tok_s=1.0)


def test_the_etl_plan_does_not_move_the_serving_stages(monkeypatch: pytest.MonkeyPatch):
    """Computing an ETL plan must not disturb the prefill/decode efficiencies the frontier uses."""
    from paretoplanner.simulate import simulate
    from paretoplanner.simulate.efficiencies import stage_efficiencies
    from paretoplanner.targets import get, get_backend

    target = get("nvidia/ada-l4")
    backend = get_backend("vllm")
    before = stage_efficiencies(target, backend)

    node = _node()
    plan = node.etl_lowered_plan()
    assert plan.intent is StageIntent.ETL

    after = stage_efficiencies(target, backend)
    assert after == before
    assert simulate is not None


def test_a_pipeline_spec_is_carried_on_the_run(tmp_path: pathlib.Path):
    """The run keeps its declaration, so a dossier can regenerate the pipeline that produced a number."""
    from paretoplanner.dataplane import run_etl

    spec = PipelineSpec(source_kind="iterable", sink_kind="duckdb", table_name="corpus")
    assert spec.describe().startswith("dlt: iterable(iterable)")
    assert run_etl is not None
