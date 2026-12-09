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
    parser.add_argument(
        "--text-bytes",
        type=int,
        default=0,
        help="payload bytes per row; 0 derives it from --tokens-per-row (4 bytes/token). A payload "
        "smaller than its token count cannot exist, and the probe refuses it",
    )
    parser.add_argument("--accelerator-tok-s", type=float, default=0.0,
                        help="optional accelerator token rate, to also report the feeding verdict")
    args = parser.parse_args(argv)

    spec: PipelineSpec | None = None
    node = None
    if args.environment is not None:
        node = load_environment(args.environment).data_plane
        if node is None:
            print(f"refused: {args.environment} declares no data_plane", file=sys.stderr)
            return 1
        declared = list(node.pipeline_specs())
        if args.table:
            declared = [s for s in declared if s.table_name == args.table]
        if not declared:
            # Falling through to a synthetic declaration here would measure something the environment
            # never declared, which is worse than refusing.
            print(
                f"refused: {args.environment} declares no pipeline"
                f"{f' named {args.table!r}' if args.table else ''}; declared: "
                f"{[s.table_name for s in node.pipeline_specs()]}",
                file=sys.stderr,
            )
            return 1
        spec = declared[0]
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

    if args.accelerator_tok_s < 0:
        print(
            f"refused: --accelerator-tok-s must be >= 0, got {args.accelerator_tok_s}",
            file=sys.stderr,
        )
        return 1
    if args.accelerator_tok_s > 0 and node is None:
        print(
            "refused: --accelerator-tok-s needs --environment (the node is the data plane)",
            file=sys.stderr,
        )
        return 1
    cpus = os.cpu_count()
    if not cpus:
        # Per-vCPU figures are meaningless without the count; assuming 1 would silently distort them.
        print("refused: os.cpu_count() returned None; cannot normalise CPU time", file=sys.stderr)
        return 1
    text_bytes = args.text_bytes or args.tokens_per_row * 4  # 4 bytes/token is the usual UTF-8 ratio
    if text_bytes < args.tokens_per_row:
        print(
            f"refused: --text-bytes {text_bytes} cannot hold {args.tokens_per_row} tokens "
            "(a payload smaller than its token count would inflate the measured token rate)",
            file=sys.stderr,
        )
        return 1

    rows = _synthetic_rows(args.rows, args.tokens_per_row, text_bytes)
    corpus = CorpusSpec(
        name=f"probe-{args.tokens_per_row}",
        rows_required=args.rows,
        tokens_per_row=args.tokens_per_row,
        seq_len_tokens=args.tokens_per_row,
        bytes_per_row=text_bytes,
        required_columns=("id", "text", "tokens"),
    )
    with tempfile.TemporaryDirectory(prefix="pareto-etl-") as tmpdir:
        workdir = Path(tmpdir)
        return _run_and_report(args, spec, node, rows, corpus, workdir, cpus)


def _run_and_report(
    args: Any,
    spec: PipelineSpec,
    node: Any,
    rows: list[dict[str, Any]],
    corpus: CorpusSpec,
    workdir: Path,
    cpus: int,
) -> int:
    """Run the pipeline, print the measured record, and clean up with the temporary directory."""
    try:
        run = run_etl(spec, rows, workdir=workdir, vcpu_count=cpus, corpus=corpus)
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
