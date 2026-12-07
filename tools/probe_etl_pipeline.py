#!/usr/bin/env python3
"""Data-plane probe: run a declared ETL pipeline and emit the measured ``EtlRun`` as JSON.

Mirrors the other probes (``probe_host``, ``probe_wan_gateway``, ``probe_vllm_endpoint``): it measures,
it prints a record with ``provenance="measured"``, and it refuses to report a run that moved nothing.

It is also the fastest way to answer "can this node feed this model?" without provisioning anything:

    uv run python tools/probe_etl_pipeline.py \
        --environment examples/hybrid-edge-cloud.yaml \
        --table benchmark_512 --rows 20000 --tokens-per-row 512 \
        --accelerator-tok-s 12000

Exit codes: ``0`` measured, ``1`` the run was refused (nothing moved, missing columns, no adapter).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from paretoplanner.dataplane import (
    CorpusSpec,
    DataPlaneAdapterUnavailable,
    EtlNotEngaged,
    PipelineSpec,
    etl_feeds_the_accelerator,
    run_etl,
)
from paretoplanner.environments import load_environment


def _synthetic_rows(count: int, tokens_per_row: int, text_bytes: int) -> list[dict[str, Any]]:
    """Deterministic rows so two probes on the same host are comparable."""
    return [
        {"id": i, "text": "x" * text_bytes, "tokens": tokens_per_row}
        for i in range(count)
    ]


def main(argv: list[str] | None = None) -> int:
    """Run the probe and print the measured record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, default=None,
                        help="environment YAML whose data_plane declares the pipelines")
    parser.add_argument("--table", default="", help="declared table name to run (default: first)")
    parser.add_argument("--engine", default="dlt", help="adapter to use when no declaration exists")
    parser.add_argument("--sink-kind", default="duckdb", choices=("duckdb", "filesystem"))
    parser.add_argument(
        "--file-format",
        default="",
        choices=("", "insert_values", "parquet", "jsonl", "csv"),
        help="filesystem sink format; leave blank for the sink's default",
    )
    parser.add_argument("--rows", type=int, default=20_000, help="rows to load")
    parser.add_argument("--tokens-per-row", type=int, default=512)
    parser.add_argument("--text-bytes", type=int, default=64, help="payload size of one row's text")
    parser.add_argument("--accelerator-tok-s", type=float, default=0.0,
                        help="optional accelerator token rate, to also report the feeding verdict")
    args = parser.parse_args(argv)

    spec: PipelineSpec | None = None
    node = None
    if args.environment is not None:
        node = load_environment(args.environment).data_plane
        declared = list(node.pipeline_specs())
        if args.table:
            declared = [s for s in declared if s.table_name == args.table]
        if declared:
            spec = declared[0]
        elif node.pipelines:
            print(
                f"no declared pipeline named {args.table!r}; declared: "
                f"{[s.table_name for s in node.pipeline_specs()]}",
                file=sys.stderr,
            )
            return 1
    if spec is None:
        sink_kind = args.sink_kind
        default_format = "parquet" if sink_kind == "filesystem" else "insert_values"
        spec = PipelineSpec(
            engine=args.engine,
            source_kind="iterable",
            sink_kind=sink_kind,  # type: ignore[arg-type]
            table_name=args.table or "probe_corpus",
            file_format=(args.file_format or default_format),  # type: ignore[arg-type]
        )
    if spec.source_kind != "iterable":
        print(
            f"declared source {spec.source_kind!r} needs a real corpus; "
            "probe with an iterable sink declaration or run it in the deployment",
            file=sys.stderr,
        )
        return 1

    rows = _synthetic_rows(args.rows, args.tokens_per_row, args.text_bytes)
    corpus = CorpusSpec(
        name=f"probe-{args.tokens_per_row}",
        rows_required=args.rows,
        tokens_per_row=args.tokens_per_row,
        seq_len_tokens=args.tokens_per_row,
        bytes_per_row=args.text_bytes,
        required_columns=("id", "text", "tokens"),
    )
    workdir = Path(tempfile.mkdtemp(prefix="pareto-etl-"))
    try:
        run = run_etl(
            spec,
            rows,
            workdir=workdir,
            vcpu_count=os.cpu_count() or 1,
            corpus=corpus,
        )
    except EtlNotEngaged as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    except DataPlaneAdapterUnavailable as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1

    record: dict[str, Any] = {
        "etl_run": {
            key: value
            for key, value in asdict(run).items()
            if key not in {"spec"}
        },
        "pipeline": spec.describe(),
        "workdir": str(workdir),
    }
    record["etl_run"]["spec"] = spec.model_dump(mode="json")
    if node is not None:
        record["lowered_plan"] = node.etl_lowered_plan(run=run).model_dump(mode="json")
    if args.accelerator_tok_s > 0:
        if node is None:
            print("--accelerator-tok-s needs --environment (the node is the data plane)", file=sys.stderr)
            return 1
        verdict = etl_feeds_the_accelerator(
            node, corpus, args.accelerator_tok_s, run=run
        )
        record["feeding_verdict"] = asdict(verdict)
    print(json.dumps(record, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
