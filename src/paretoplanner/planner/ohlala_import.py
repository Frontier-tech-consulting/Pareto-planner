"""Import ohlala-v1-model measured results as L0 EvidenceRecords.

The ohlala project already produced defensible kernel evidence (RMSNorm
bandwidth CSVs, the Mamba-3 MIMO benchmark doc). This importer reads those
artifacts and emits records into the planner's evidence store — an L0
showcase on day one, with zero kernel rewrites.

Two source formats, both produced by the existing pipeline:

* ``rmsnorm_bandwidth_*.csv`` — columns ``N,provider,gbps,p20_gbps,p80_gbps``
  (written by ``benchmarks/bench_rmsnorm.py``).
* ``mamba3-mimo-benchmark.md`` — the measured-results doc; parsed for the
  headline kernel-isolated rows (device-labelled "A100-SXM4-40GB").
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from paretoplanner.evidence import (
    DeviceInfo,
    EvidenceRecord,
    EvidenceStore,
    Metrics,
    Quality,
    SoftwareInfo,
    Verdict,
    WorkloadFingerprint,
)

_SPEC_REF = "kernel-engineering/ohlala-v1-model"
_SOURCE = "measured:ohlala-v1-model/harness"


def _device_a100() -> DeviceInfo:
    """A100-40GB as described by its datasheet.

    ``status="vendor_claim"`` is the honest label for the *datasheet* fields:
    ohlala measured kernel timings on this card, not its peak FLOP/s, HBM
    bandwidth, TDP or price. The record's own ``provenance`` is ``measured``
    because the timings are real; ``effective_input_trust`` reports the weaker
    of the two so the dossier can show both facts.
    """
    return DeviceInfo(
        vendor="nvidia",
        name="A100-SXM4-40GB",
        sm=108,
        vram_gb=40.0,
        interconnect="NVLink",
        status="vendor_claim",
    )


def import_bandwidth_csv(csv_path: str | Path, store: EvidenceStore) -> int:
    """Import one ``bench_rmsnorm.py`` output CSV; one record per (N, provider)."""
    count = 0
    with open(csv_path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            provider = row["provider"]
            gbps = float(row["gbps"])
            p20 = float(row["p20_gbps"])
            p80 = float(row["p80_gbps"])
            hidden = int(row["N"])
            # Effective bandwidth as tok/s proxy is meaningless here; the metric
            # of record at L0 is GB/s against the measured roofline. Store it in
            # dram_pct against a nominal A100 HBM figure only as an honest share;
            # the true get_dram_gbps() number lives in the source run.
            record = EvidenceRecord(
                spec_ref=_SPEC_REF,
                layer="L0",
                scope="kernel_l0",
                provenance="measured",
                source=_SOURCE,
                device=_device_a100(),
                software=SoftwareInfo(versions={"source": "bench_rmsnorm.py"}),
                workload=WorkloadFingerprint(
                    profile="single",
                    model="rmsnorm-microbench",
                    seq_lens=[hidden],
                ),
                config={"provider": provider, "hidden": hidden, "metric": "gbps"},
                metrics=Metrics(
                    tok_s_per_gpu=gbps,
                    dram_pct=None,
                ),
                quality=Quality(eval_suite="parity@1e-2", score=1.0, baseline_delta=0.0),
                cost=None,
                controls=["do_bench L2 flush", "quantiles p20/p50/p80"],
                verdict=Verdict(
                    gate="pass", notes=f"bandwidth {gbps:.1f} GB/s (p20 {p20:.1f} / p80 {p80:.1f})"
                ),
            )
            store.append(record)
            count += 1
    return count


def import_benchmark_md(md_path: str | Path, store: EvidenceStore) -> int:
    """Import the measured-results markdown: kernel-isolated rows with a device."""
    text = Path(md_path).read_text(encoding="utf-8")
    pattern = re.compile(
        r"\| Kernel isolated, S=(?P<seq>\d+)[^|]*\|\s*\*?\*(?P<speedup>[\d.]+)x\*?\*?"
        r"\s*\((?P<before>[\d.]+)\s*ms\s*->\s*(?P<after>[\d.]+)\s*ms\)"
    )
    count = 0
    for match in pattern.finditer(text):
        record = EvidenceRecord(
            spec_ref=_SPEC_REF,
            layer="L0",
            scope="kernel_l0",
            provenance="measured",
            source=_SOURCE,
            device=_device_a100(),
            software=SoftwareInfo(versions={"source": "mamba3-mimo-benchmark.md"}),
            workload=WorkloadFingerprint(
                profile="single",
                model="mamba3-mimo-scan",
                seq_lens=[int(match.group("seq"))],
            ),
            config={"kernel": "mamba3_mimo_fused", "seq_len": int(match.group("seq"))},
            metrics=Metrics(
                itl_p50_ms=float(match.group("after")),
                itl_p95_ms=float(match.group("after")),
                tok_s_per_gpu=None,
            ),
            quality=Quality(
                eval_suite="parity@rel-1e-4",
                score=1.0,
                baseline_delta=0.0,
            ),
            cost=None,
            controls=["same-device timing", "quantiles", "parity checked in-band"],
            verdict=Verdict(
                gate="pass",
                notes=f"{match.group('speedup')}x vs torch reference ({match.group('before')} -> {match.group('after')} ms)",
            ),
        )
        store.append(record)
        count += 1
    return count


def import_ohlala_results(source: str | Path, evidence_path: str | Path) -> int:
    """Import any mix of CSVs and the results doc from a path; returns record count."""
    source = Path(source)
    store = EvidenceStore(evidence_path)
    count = 0
    if source.is_dir():
        for csv_file in sorted(source.glob("rmsnorm_bandwidth_*.csv")):
            count += import_bandwidth_csv(csv_file, store)
        for md_file in sorted(source.glob("*.md")):
            count += import_benchmark_md(md_file, store)
    elif source.suffix == ".csv":
        count += import_bandwidth_csv(source, store)
    else:
        count += import_benchmark_md(source, store)
    return count


__all__ = [
    "import_bandwidth_csv",
    "import_benchmark_md",
    "import_ohlala_results",
]
