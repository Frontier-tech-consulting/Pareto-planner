"""Unit and SDK-integration tests for ``PipelineBuilder`` — Spec 16 §4 (gates ``G-ir-edges``, ``G-ir-federation``)."""

from __future__ import annotations

import subprocess
import sys

import pytest
from pydantic import ValidationError

from paretoplanner.evidence import EvidenceStatus as E
from paretoplanner.pipeline import (
    MAX_GRAPH_AVAILABLE,
    MLIR_SDK_AVAILABLE,
    TORCH_FX_AVAILABLE,
    Arbitration,
    FederationMember,
    PipelineBuilder,
    PipelineFxGraph,
    PipelineValueMeta,
    PortContractError,
    PortKind,
    RangeConstraint,
    TopologyError,
    compile_workload,
    reason_of,
)
from paretoplanner.standards import StageIntent
from paretoplanner.workload import WorkloadProfile


@pytest.mark.unit
def test_fluent_builder_wires_canonical_chain_and_decode_slots() -> None:
    """Sequential .data/.preprocess/.prefill/.decode/.postprocess wires dual decode slots cleanly."""
    seq_rc = {"seq_len": RangeConstraint(lower=1, upper=4096, provenance=E.MODELLED)}
    chain = (
        PipelineBuilder("rag-pipeline")
        .data()
        .preprocess(
            result_meta=PipelineValueMeta(
                size=(1, "seq_len"), dtype="int64", port_kind=PortKind.TOKEN_IDS
            ),
            range_constraints=seq_rc,
        )
        .prefill()
        .decode()
        .postprocess()
        .build()
    )

    assert [s.id for s in chain] == ["etl", "preprocess", "prefill", "decode", "postprocess"]
    assert chain[1].upstream_ids == ("etl",)
    assert chain[2].upstream_ids == ("preprocess",)
    decode = chain[3]
    assert [(op.producer_id, op.port_name, op.kind) for op in decode.operands] == [
        ("prefill", "kv", PortKind.KV_CACHE),
        ("preprocess", "tokens", PortKind.TOKEN_IDS),
    ]
    assert chain[4].upstream_ids == ("decode",)
    assert all("test_builder.py" in s.meta.stack_trace for s in chain)
    assert all(s.expected_ms is None for s in chain)


@pytest.mark.unit
def test_builder_infer_builds_federated_prefill_and_folds_trust() -> None:
    """Single .infer() node federates Apple MLX + AMD MI355X with min_trust provenance."""
    members = (
        FederationMember(
            domain_id="edge-mlx",
            target_key="apple/m4-pro",
            share_pct=40.0,
            expected_ms=0.402,
            provenance=E.MEASURED,
        ),
        FederationMember(
            domain_id="cloud-amd",
            target_key="amd/cdna4-mi355x",
            share_pct=60.0,
            expected_ms=0.045,
            provenance=E.VENDOR_CLAIM,
        ),
    )
    chain = (
        PipelineBuilder("federated")
        .preprocess()
        .infer(
            id="edge-prefill",
            intent=StageIntent.PREFILL,
            members=members,
            arbitration=Arbitration.STATIC_SPLIT,
            derived_ms=0.402,
        )
        .decode()
        .postprocess()
        .build()
    )

    infer_op = next(s for s in chain if s.id == "edge-prefill")
    assert infer_op.op == "pipeline.infer"
    assert infer_op.effective_provenance is E.VENDOR_CLAIM
    assert infer_op.effective_ms == pytest.approx(0.402)
    decode = next(s for s in chain if s.id == "decode")
    assert decode.operands[0].producer_id == "edge-prefill"

    # Invalid federation intent (preprocess) fails with federation_intent_not_infer.
    with pytest.raises(ValidationError) as exc:
        (
            PipelineBuilder("bad-infer")
            .infer(
                intent=StageIntent.PREPROCESS,
                members=members,
                arbitration=Arbitration.STATIC_SPLIT,
                derived_ms=0.402,
            )
            .build()
        )
    assert reason_of(exc.value) == "federation_intent_not_infer"


@pytest.mark.unit
def test_depends_on_overrides_and_named_failure_checks() -> None:
    """.depends_on() overrides slots and rejects dangling IDs, duplicates, cycles, and bad ports."""
    chain = (
        PipelineBuilder("custom-edges")
        .preprocess("tok")
        .prefill("pf_a")
        .prefill("pf_b")
        .decode("dec")
        .depends_on("pf_b", ["tok"])
        .depends_on("dec", [("pf_b", "kv"), ("tok", "tokens")])
        .build()
    )
    dec = next(s for s in chain if s.id == "dec")
    assert [(op.producer_id, op.port_name) for op in dec.operands] == [
        ("pf_b", "kv"),
        ("tok", "tokens"),
    ]

    # Dangling stage or producer -> TopologyError("dangling_edge")
    with pytest.raises(TopologyError) as exc_dangling:
        PipelineBuilder().preprocess().depends_on("ghost", ["preprocess"]).build()
    assert reason_of(exc_dangling.value) == "dangling_edge"

    with pytest.raises(TopologyError) as exc_missing_prod:
        PipelineBuilder().preprocess().depends_on("preprocess", ["ghost"]).build()
    assert reason_of(exc_missing_prod.value) == "dangling_edge"

    # Duplicate stage id -> TopologyError("duplicate_stage_id")
    with pytest.raises(TopologyError) as exc_dup:
        PipelineBuilder().preprocess("dup").prefill("dup").build()
    assert reason_of(exc_dup.value) == "duplicate_stage_id"

    # Cycle via depends_on -> TopologyError("cycle_detected")
    with pytest.raises(TopologyError) as exc_cyc:
        (
            PipelineBuilder()
            .preprocess("a", input_kind=PortKind.TOKEN_IDS, output_kind=PortKind.TOKEN_IDS)
            .prefill("b", input_kind=PortKind.TOKEN_IDS, output_kind=PortKind.TOKEN_IDS)
            .depends_on("a", ["b"])
            .build()
        )
    assert reason_of(exc_cyc.value) == "cycle_detected"

    # Wrong payload routed into prefill -> ValidationError / PortContractError("port_kind_mismatch")
    with pytest.raises((ValidationError, PortContractError)) as exc_port:
        PipelineBuilder().data("raw").prefill("pf").depends_on("pf", ["raw"]).build()
    assert reason_of(exc_port.value) == "port_kind_mismatch"


@pytest.mark.unit
def test_to_workload_spec_exports_valid_dag_and_roundtrips_compile_workload() -> None:
    """.to_workload_spec() produces a valid WorkloadSpec that compiles back cleanly."""
    builder = PipelineBuilder("hybrid-rag").data().preprocess().prefill().decode().postprocess()
    wl = builder.to_workload_spec()
    assert wl.name == "hybrid-rag"
    assert wl.profile is WorkloadProfile.AGENT_DAG
    assert [s.name for s in wl.stages] == ["etl", "preprocess", "prefill", "decode", "postprocess"]
    assert wl.stages[0].config["etl"] is True

    recompiled = compile_workload(wl)
    assert [s.id for s in recompiled] == ["etl", "preprocess", "prefill", "decode", "postprocess"]


@pytest.mark.integration
@pytest.mark.skipif(not MLIR_SDK_AVAILABLE, reason="optional [mlir] extra (xdsl) not installed")
def test_builder_inherits_xdsl_builder_and_emits_mlir_module() -> None:
    """When [mlir] is installed, PipelineBuilder inherits xdsl.builder.Builder."""
    from xdsl.builder import Builder as XdslBuilder

    builder = PipelineBuilder("mlir-pipe").preprocess().prefill().decode().postprocess()
    assert isinstance(builder, XdslBuilder)
    module = builder.to_mlir_module()
    assert module.name == "pipeline.module"


@pytest.mark.integration
@pytest.mark.skipif(not TORCH_FX_AVAILABLE, reason="optional [ir-vendors] extra (torch) not installed")
def test_builder_exports_real_torch_fx_graph_with_guaranteed_meta() -> None:
    """When torch is installed, .to_fx_graph() returns a linted torch.fx.Graph subclass."""
    import torch.fx as tfx

    graph = PipelineBuilder("fx-pipe").preprocess().prefill().decode().postprocess().to_fx_graph()
    assert isinstance(graph, PipelineFxGraph)
    assert isinstance(graph, tfx.Graph)
    names = [node.name for node in graph.nodes]
    assert names == ["preprocess", "prefill", "decode", "postprocess", "output"]
    for node in graph.nodes:
        if node.op != "output":
            assert {"stack_trace", "val", "nn_module_stack", "provenance", "expected_ms", "source_ref"} <= set(
                node.meta
            )


@pytest.mark.integration
@pytest.mark.skipif(not MAX_GRAPH_AVAILABLE, reason="optional [graph-max] extra (max) not installed")
def test_builder_exports_real_max_graph_with_symbolic_tensor_types() -> None:
    """When Modular MAX is installed, .to_max_graph() returns a real max.graph.Graph subclass.

    Executed in a clean subprocess because Modular's C++ MLIR context (``libmax``) shares
    process-global LLVM state that conflicts with ``pyarrow``/``duckdb`` when run in the same
    pytest worker.
    """
    script = (
        "import max.graph as mg\n"
        "from paretoplanner.evidence import EvidenceStatus as E\n"
        "from paretoplanner.pipeline import PipelineBuilder, PipelineValueMeta, PortKind, RangeConstraint\n"
        "seq_rc = {'seq_len': RangeConstraint(lower=1, upper=4096, provenance=E.MODELLED)}\n"
        "graph = (\n"
        "    PipelineBuilder('max-pipe')\n"
        "    .preprocess(result_meta=PipelineValueMeta(size=(1, 'seq_len'), dtype='int64', port_kind=PortKind.TOKEN_IDS), range_constraints=seq_rc)\n"
        "    .prefill().decode().postprocess().to_max_graph()\n"
        ")\n"
        "assert isinstance(graph, mg.Graph)\n"
        "assert graph.name == 'max-pipe'\n"
        "assert len(graph.inputs) == 1\n"
        "assert graph.inputs[0].type.shape == [mg.Dim(1), mg.Dim('seq_len')]\n"
        "mlir = str(graph)\n"
        "assert 'rmo.mo.transfer' in mlir\n"
        "assert mlir.count('rmo.mo.transfer') >= 2\n"
        "assert 'gpu' in mlir\n"
        "try:\n"
        "    PipelineBuilder('empty').to_max_graph()\n"
        "    raise AssertionError('expected TopologyError on empty builder')\n"
        "except Exception as exc:\n"
        "    from paretoplanner.pipeline import TopologyError, reason_of\n"
        "    assert isinstance(exc, TopologyError)\n"
        "    assert reason_of(exc) == 'dangling_edge'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
