"""`plan --environment --plot --render`: simulate in-process, merge, gate, and present.

Three properties are load-bearing and each is asserted by exit code or by reading the artifact:

1. `--environment` **merges** the projection with the store, and a modelled record never displaces a measured one
   with the same id;
2. the **gate** refuses a modelled-only recommendation (`exit 3`), and `--allow-modelled` opens it (`exit 0`);
3. `--plot` and `--render` write valid files that say which points are projections.
"""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from paretoplanner.evidence import EvidenceStatus
from paretoplanner.planner.cli import main
from paretoplanner.planner.cli_support import CliError, ExitCode
from paretoplanner.planner.cmd_plan import build_document, merge_records, run_plan
from paretoplanner.planner.render import plot_frontier_svg, render_dossier_markdown
from tests._helpers.records import record_factory

pytestmark = pytest.mark.integration

WORKLOAD = """name: demo-512-128
stages:
  - name: serve
    kind: serving
    model: Qwen/Qwen2.5-7B
traffic:
  input_tokens_min: 512
  input_tokens_max: 512
  output_tokens: 128
  concurrency: 1
  arrival_rate_rps: 0.05
"""
FLEET = "fleet-qualcomm-edge-cloud.yaml"


@pytest.fixture
def workload(tmp_path: Path) -> Path:
    path = tmp_path / "w.yaml"
    path.write_text(WORKLOAD)
    return path


@pytest.fixture
def empty_store(tmp_path: Path) -> Path:
    path = tmp_path / "empty.jsonl"
    path.touch()
    return path


def _document() -> dict:
    point = {"record_id": "abc123", "provenance": "modelled", "cost_usd_per_1m": 2.5,
             "latency_p95_ms": 900.0, "bound": "memory", "quality": 0.99, "config": {}}
    return {"workload": "demo", "records_considered": 1, "provenance_counts": {"modelled": 1},
            "measured_frontier": [], "modelled_frontier": [point], "recommendation": None,
            "recommendation_reason": "no measured evidence"}


# --- merging --------------------------------------------------------------------------------------


def test_a_modelled_record_never_displaces_a_measured_one_with_the_same_id():
    """The merge is by id, and trust decides: a projection must not shadow a measurement."""
    measured = record_factory(provenance="measured")
    projected = measured.model_copy(update={"provenance": EvidenceStatus.MODELLED})
    merged = merge_records([measured], [projected])
    assert len(merged) == 1
    assert merged[0].provenance is EvidenceStatus.MEASURED


def test_the_merge_keeps_records_that_only_one_side_has():
    stored = record_factory(provenance="measured")
    simulated = record_factory(provenance="modelled")
    merged = merge_records([stored], [simulated])
    assert {record.id for record in merged} == {stored.id, simulated.id}


# --- the command ----------------------------------------------------------------------------------


def test_plan_with_an_environment_merges_and_gates(workload: Path, empty_store: Path, tmp_path: Path):
    out = tmp_path / "d.json"
    code = run_plan(
        workload_path=str(workload),
        evidence_path=str(empty_store),
        environment_path=str(Path("examples") / FLEET),
        out_path=str(out),
        stdout=io.StringIO(), stderr=io.StringIO(),
    )
    assert code is ExitCode.GATE, "a modelled-only recommendation must be refused with exit 3"
    payload = json.loads(out.read_text())
    assert payload["records_considered"] >= 2
    assert payload["recommendation"] is None
    assert "allow_modelled" in payload["recommendation_reason"]


def test_allow_modelled_opens_the_gate(workload: Path, empty_store: Path, tmp_path: Path):
    out = tmp_path / "d.json"
    code = run_plan(
        workload_path=str(workload), evidence_path=str(empty_store),
        environment_path=str(Path("examples") / FLEET), allow_modelled=True,
        out_path=str(out), stdout=io.StringIO(), stderr=io.StringIO(),
    )
    assert code is ExitCode.OK
    assert json.loads(out.read_text())["recommendation"] is not None


def test_an_empty_pool_is_a_named_usage_error(workload: Path, empty_store: Path):
    buffer = io.StringIO()
    code = run_plan(
        workload_path=str(workload), evidence_path=str(empty_store),
        stdout=io.StringIO(), stderr=buffer,
    )
    assert code is ExitCode.USAGE
    assert "--environment" in buffer.getvalue(), "the message must say how to get records"


def test_an_unreadable_environment_is_a_named_error(workload: Path, empty_store: Path):
    with pytest.raises(CliError) as err:
        run_plan(
            workload_path=str(workload), evidence_path=str(empty_store),
            environment_path="examples/does-not-exist.yaml",
        )
    assert err.value.reason == "invalid_environment"


def test_the_cli_wires_the_flags(workload: Path, empty_store: Path, tmp_path: Path):
    out, svg, md = tmp_path / "d.json", tmp_path / "f.svg", tmp_path / "d.md"
    code = main([
        "plan", "--workload", str(workload), "--evidence", str(empty_store),
        "--environment", str(Path("examples") / FLEET), "--allow-modelled",
        "--out", str(out), "--plot", str(svg), "--render", str(md),
    ])
    assert code == ExitCode.OK
    assert out.exists() and svg.exists() and md.exists()


# --- the artifacts --------------------------------------------------------------------------------


def test_the_svg_is_valid_xml_and_marks_projections_differently(tmp_path: Path):
    path = plot_frontier_svg(_document(), tmp_path / "f.svg")
    root = ET.parse(path).getroot()
    names = "{http://www.w3.org/2000/svg}"
    assert root.tag == f"{names}svg"
    # Data markers carry r="6"; the legend circles are r="5" and are filled on purpose (they are the key).
    markers = [m for m in root.iter(f"{names}circle") if m.get("r") == "6"]
    assert markers, "the frontier must be drawn"
    filled = [m for m in markers if m.get("fill") not in (None, "none")]
    assert not filled, "a modelled point must be hollow, not filled"
    text = path.read_text()
    assert "hollow = projection, solid = measured" in text


def test_a_filled_marker_means_measured(tmp_path: Path):
    document = _document()
    document["modelled_frontier"] = []
    document["measured_frontier"] = [{
        "record_id": "m1", "provenance": "measured", "cost_usd_per_1m": 1.0,
        "latency_p95_ms": 100.0, "bound": "memory", "quality": 0.99, "config": {},
    }]
    root = ET.parse(plot_frontier_svg(document, tmp_path / "m.svg")).getroot()
    markers = [m for m in root.iter("{http://www.w3.org/2000/svg}circle")
               if m.get("r") == "6"]
    assert markers and markers[0].get("fill") == "#1b5e20"


def test_plotting_an_empty_frontier_is_refused(tmp_path: Path):
    document = _document()
    document["modelled_frontier"] = []
    with pytest.raises(CliError) as err:
        plot_frontier_svg(document, tmp_path / "empty.svg")
    assert err.value.reason == "empty_frontier_plot"
    assert err.value.exit_code is ExitCode.INFEASIBLE


def test_the_memo_states_the_provenance_and_the_refusal(tmp_path: Path):
    path = render_dossier_markdown(_document(), tmp_path / "d.md")
    text = path.read_text()
    assert "# Pareto plan" in text
    assert "No recommendation" in text
    assert "modelled" in text
    assert "not a measurement" in text


def test_the_memo_lists_a_recommendation_when_there_is_one(tmp_path: Path):
    document = _document()
    document["recommendation"] = document["modelled_frontier"][0]
    document["recommendation_reason"] = None
    text = render_dossier_markdown(document, tmp_path / "d.md").read_text()
    assert "## Recommendation" in text and "abc123" in text


def test_build_document_carries_the_environment_when_it_was_simulated():
    from paretoplanner.planner.core import build_plan_dossier

    records = [record_factory(provenance="modelled")]
    dossier = build_plan_dossier(records, workload_name="w", allow_modelled=True)
    document = build_document(
        workload_name="w", records=records, dossier=dossier, amdahl=None, environment_name="fleet"
    )
    assert document["environment"] == "fleet"
    assert "recommendation" in document
