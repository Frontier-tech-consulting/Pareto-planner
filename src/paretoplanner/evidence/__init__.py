"""Evidence plane: the append-only spine connecting every layer.

One record per (spec, device, workload, config) measurement. Quantiles, not
best-of-N. Hardware and software provenance mandatory. Cost under both cost
models. Quality as a first-class axis, not a verdict footnote.

**Provenance is the load-bearing invariant.** A record states what it is —
``measured`` by our harness on a pinned card, computed by our simulation
(``modelled``), cited from a vendor datasheet (``vendor_claim``), declared
architecture with no silicon behind it (``arch_ready``), or unknown
(``unverified``, the only status legacy rows may migrate to). The planner builds
its headline frontier from ``measured`` rows alone, so an unlabelled number can
never be presented as a measurement. This is enforced by type, by validator, and
by test — not by prose.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import pydantic
from pydantic import BaseModel, Field, field_validator, model_validator

from paretoplanner.evidence.metrics import (
    FlashAttnL0Metrics,
    L0Controls,
    L0KernelMetrics,
    Metrics,
    RMSNormL0Metrics,
)
from paretoplanner.evidence.stack import RuntimeStack

CostModelType = Literal["cloud_opex", "sovereign_capex"]
Layer = Literal["L0", "L1", "L2", "L3", "L4", "X1"]
# What a record describes. Serving records feed the 3D frontier; kernel rows feed
# the Amdahl ceiling and must never be plotted as if they were end-to-end
# serving points (a kernel has no serving cost and no task quality).
Scope = Literal["serving_e2e", "kernel_l0"]

SCHEMA_VERSION = "0.2"


class EvidenceStatus(StrEnum):
    """How strongly a claim is backed.

    One enum for the whole system — target datasheets, backend capabilities,
    quant formats, and evidence records all speak it, so there is no second
    vocabulary to drift out of sync.
    """

    UNVERIFIED = "unverified"
    ARCH_READY = "arch_ready"
    MODELLED = "modelled"
    VENDOR_CLAIM = "vendor_claim"
    MEASURED = "measured"


# Ordered weakest -> strongest. Used by :func:`min_trust`, which keeps a claim
# from being stronger than its weakest input.
_TRUST_RANK: dict[EvidenceStatus, int] = {
    EvidenceStatus.UNVERIFIED: 0,
    EvidenceStatus.ARCH_READY: 1,
    EvidenceStatus.MODELLED: 2,
    EvidenceStatus.VENDOR_CLAIM: 3,
    EvidenceStatus.MEASURED: 4,
}

#: Statuses a claim may be built from. ``arch_ready`` is excluded because there
#: is no silicon to measure on or reason from.
SILICON_STATUSES: frozenset[EvidenceStatus] = frozenset(
    {EvidenceStatus.VENDOR_CLAIM, EvidenceStatus.MODELLED, EvidenceStatus.MEASURED}
)

#: Only these may enter the headline frontier.
FRONTIER_STATUSES: frozenset[EvidenceStatus] = frozenset({EvidenceStatus.MEASURED})


def min_trust(*statuses: EvidenceStatus) -> EvidenceStatus:
    """The weakest of the inputs: a claim is only as strong as its worst input."""
    if not statuses:
        return EvidenceStatus.UNVERIFIED
    return min(statuses, key=lambda status: _TRUST_RANK[status])


def deterministic_id(*parts: Any) -> str:
    """A stable id from canonical inputs — so a modelled rerun is byte-identical.

    Wall-clock timestamps would make reruns differ; simulation uses this instead.
    """
    payload = json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


class DeviceInfo(BaseModel):
    """The silicon a record ran on, plus the provenance of that silicon's numbers.

    ``status`` describes the *datasheet* fields (peak FLOP/s, bandwidth, TDP,
    price), not the run: a harness measuring on an A100 produces ``measured``
    record metrics against a ``vendor_claim`` datasheet — both statements are
    true and neither is inflated into the other.
    """

    vendor: Literal["nvidia", "amd", "intel", "apple", "qualcomm", "generic", "cpu"]
    name: str
    sm: int = 0
    vram_gb: float = 0.0
    interconnect: str = ""
    status: EvidenceStatus = EvidenceStatus.VENDOR_CLAIM


class SoftwareInfo(BaseModel):
    versions: dict[str, str] = Field(default_factory=dict)
    git_sha: str = ""
    image: str = ""


class WorkloadFingerprint(BaseModel):
    profile: Literal["single", "dag"] = "single"
    model: str = ""
    seq_lens: list[int] = Field(default_factory=list)
    batch: int = 1
    decode_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    unique_prefix_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    context_profile: str = ""
    stages: list[str] = Field(default_factory=list)


class Quality(BaseModel):
    """The third Pareto axis. Mandatory for any record that feeds a frontier.

    ``score`` is *retention* against the unquantised baseline: 1.0 means no
    degradation. A format whose quality impact is uncited gets no score at all
    (``quality=None``) and lands in the dossier's ``unscored`` bucket rather than
    being given an invented number.
    """

    eval_suite: str = Field(min_length=1)
    score: float = Field(ge=0, le=1)
    baseline_delta: float | None = None
    grammar_valid_rate: float | None = Field(default=None, ge=0, le=1)

    @field_validator("score")
    @classmethod
    def _bounded(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("quality score must be in [0, 1]")
        return value


class CloudOpexCost(BaseModel):
    usd_per_hour: float = Field(ge=0)
    usd_per_1m_tokens: float = Field(ge=0)
    price_table_version: str = Field(min_length=1)


class SovereignCapexCost(BaseModel):
    capex_usd: float = Field(ge=0)
    amortization_months: int = Field(ge=1)
    power_kw: float = Field(ge=0)
    pue: float = Field(default=1.2, ge=1.0)
    utilization_pct: float = Field(ge=0, le=100)
    usd_per_1m_tokens: float = Field(ge=0)


class Cost(BaseModel):
    model: CostModelType
    cloud_opex: CloudOpexCost | None = None
    sovereign_capex: SovereignCapexCost | None = None

    @pydantic.model_validator(mode="after")
    def _cost_block_matches_model(self) -> Cost:
        # model_validator(mode="after") rather than field_validator: field
        # validators do not run on omitted defaults, so `Cost(model="cloud_opex")`
        # alone would silently pass — the exact silent-drift this schema exists
        # to prevent.
        if self.model == "cloud_opex" and self.cloud_opex is None:
            raise ValueError("cost.model=cloud_opex requires cloud_opex block")
        if self.model == "sovereign_capex" and self.sovereign_capex is None:
            raise ValueError("cost.model=sovereign_capex requires sovereign_capex block")
        return self

    def usd_per_1m_tokens(self) -> float:
        if self.model == "cloud_opex" and self.cloud_opex is not None:
            return self.cloud_opex.usd_per_1m_tokens
        if self.model == "sovereign_capex" and self.sovereign_capex is not None:
            return self.sovereign_capex.usd_per_1m_tokens
        raise ValueError(f"cost block missing for model {self.model!r}")


class Verdict(BaseModel):
    gate: Literal["pass", "fail"]
    notes: str = ""


class EvidenceRecord(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = Field(default_factory=time.time)
    schema_version: str = SCHEMA_VERSION
    spec_ref: str = Field(min_length=1)
    layer: Layer
    scope: Scope = "serving_e2e"
    provenance: EvidenceStatus
    source: str = ""
    device: DeviceInfo
    # The SDK path behind the number. A device alone does not identify a
    # measurement: QNN/HTP-FP16 and LiteRT-GPU on one Snapdragon are different
    # systems. ``None`` is allowed for datacenter records that predate this
    # field, but an edge record without it cannot be reproduced.
    runtime_stack: RuntimeStack | None = None
    software: SoftwareInfo
    workload: WorkloadFingerprint
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: Metrics
    quality: Quality | None = None
    cost: Cost | None = None
    controls: list[str] = Field(default_factory=list)
    l0_controls: L0Controls | None = None
    migration_flags: list[str] = Field(default_factory=list)
    verdict: Verdict

    @model_validator(mode="after")
    def _measured_needs_silicon(self) -> EvidenceRecord:
        """A measurement cannot come from hardware that does not exist, and an
        edge measurement must name the SDK that produced it.

        The second half matters because an edge number without its runtime stack
        is not reproducible: the same mobile chip gives materially different
        results through QNN/HTP and through a LiteRT GPU delegate, so a record
        that omits the stack cannot be re-run or compared.
        """
        if (
            self.provenance == EvidenceStatus.MEASURED
            and self.device.status == EvidenceStatus.ARCH_READY
        ):
            raise ValueError(
                f"measured record on an arch_ready device ({self.device.name!r}): "
                "no silicon exists to measure on"
            )
        if self.provenance == EvidenceStatus.MEASURED and not self.source:
            raise ValueError("measured record requires a non-empty source")
        if (
            self.provenance == EvidenceStatus.MEASURED
            and self.layer == "L4"
            and self.runtime_stack is None
        ):
            raise ValueError(
                "measured L4 (edge) record requires runtime_stack: the SDK path is "
                "part of the measurement identity, not metadata"
            )
        return self

    @property
    def is_frontier_eligible(self) -> bool:
        return self.provenance in FRONTIER_STATUSES

    @property
    def effective_input_trust(self) -> EvidenceStatus:
        """The weakest link across device/emitter — reported, never silently raised."""
        return min_trust(self.provenance, self.device.status)


_LEGACY_INFERRED = "inferred_provenance"


def _infer_legacy_provenance(data: dict[str, Any]) -> EvidenceStatus:
    """Classify a v0.1 row. Fail closed: promote nothing.

    ``"mock"`` in ``software.versions`` is positive evidence of a synthetic run,
    so that row is ``modelled``. Everything else is ``unverified`` — a v0.1 row
    carries no provenance field, so its status is genuinely unknown, and
    guessing "measured" is precisely the failure this field exists to prevent.
    """
    versions = (data.get("software") or {}).get("versions") or {}
    if isinstance(versions, dict) and "mock" in versions:
        return EvidenceStatus.MODELLED
    return EvidenceStatus.UNVERIFIED


def record_from_dict(data: dict[str, Any]) -> EvidenceRecord:
    """Validate a stored row, migrating legacy v0.1 rows fail-closed.

    Migrated rows are tagged ``migration_flags=["inferred_provenance"]`` so a
    later audit can find every one, and ``plan --strict`` can exclude them.
    """
    if "provenance" in data and data.get("schema_version") == SCHEMA_VERSION:
        return EvidenceRecord.model_validate(data)

    inferred = data.get("provenance") or _infer_legacy_provenance(data)
    flags = list(data.get("migration_flags") or [])
    if _LEGACY_INFERRED not in flags:
        flags.append(_LEGACY_INFERRED)

    migrated = {
        **data,
        "provenance": inferred,
        "schema_version": SCHEMA_VERSION,
        "migration_flags": flags,
    }
    migrated.setdefault("scope", "serving_e2e")
    return EvidenceRecord.model_validate(migrated)


def migrate_v01(
    source: str | Path,
    destination: str | Path,
    *,
    trust: EvidenceStatus | None = None,
) -> dict[str, int]:
    """Rewrite a v0.1 store as v0.2. The only path that may promote a row.

    Without ``trust`` every row keeps its inferred (fail-closed) status. With
    ``trust=measured`` the caller asserts out-of-band that the file came from a
    pinned harness — an explicit human decision, never a default.
    """
    rows: list[EvidenceRecord] = []
    counts: dict[str, int] = {}
    with Path(source).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = record_from_dict(json.loads(line))
            if trust is not None:
                record = record.model_copy(
                    update={
                        "provenance": trust,
                        "source": record.source or f"migrate-v01:trust={trust}",
                    }
                )
            rows.append(record)
            counts[str(record.provenance)] = counts.get(str(record.provenance), 0) + 1

    out = EvidenceStore(destination)
    for record in rows:
        out.append(record)
    return counts


def record_to_json(record: EvidenceRecord) -> str:
    return record.model_dump_json(exclude_none=True)


def estimate_capex_cost(
    capex_usd: float,
    amortization_months: int,
    power_kw: float,
    *,
    electricity_usd_per_kwh: float = 0.12,
    pue: float = 1.2,
    utilization_pct: float = 70.0,
    tokens_per_second: float,
) -> SovereignCapexCost:
    """Amortized-cost arithmetic for sovereign clusters (36-month default framing).

    usd_per_1m_tokens = (monthly hardware + monthly power) / (monthly tokens).
    ``tokens_per_second`` is the *measured* sustained throughput at the stated
    utilization; monthly tokens = tps x utilization x hours/month.
    """
    if tokens_per_second <= 0:
        raise ValueError("tokens_per_second must be positive")
    monthly_hardware = capex_usd / amortization_months
    monthly_power = power_kw * pue * 24 * 30.44 * electricity_usd_per_kwh
    # 3600 s/h x 24 h/d x 30.44 d/mo: the seconds factor is the one that turns
    # tps into monthly volume; dropping it overstates $/1M by 3600x (caught by
    # the physical-sanity test in tests/test_evidence.py).
    monthly_tokens = tokens_per_second * 3600 * (utilization_pct / 100.0) * 24 * 30.44
    per_1m = (monthly_hardware + monthly_power) / monthly_tokens * 1_000_000
    return SovereignCapexCost(
        capex_usd=capex_usd,
        amortization_months=amortization_months,
        power_kw=power_kw,
        pue=pue,
        utilization_pct=utilization_pct,
        # Keep full precision: per-token costs are small and rounding to 6
        # decimals destroys the signal (2e-06 vs 3e-06 is a 50% difference).
        usd_per_1m_tokens=per_1m,
    )


def estimate_opex_cost(
    usd_per_hour: float,
    tokens_per_second: float,
    *,
    price_table_version: str,
) -> CloudOpexCost:
    """Convert a pinned hourly rate and measured throughput into $/1M tokens."""
    if usd_per_hour < 0 or tokens_per_second <= 0:
        raise ValueError("tokens_per_second must be positive")
    per_1m = usd_per_hour / (tokens_per_second * 3600.0) * 1_000_000
    return CloudOpexCost(
        usd_per_hour=usd_per_hour,
        usd_per_1m_tokens=round(per_1m, 6),
        price_table_version=price_table_version,
    )


class EvidenceStore:
    """Append-only JSONL store. One file per source; records never mutate."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: EvidenceRecord) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(record_to_json(record) + "\n")

    def load_all(self) -> list[EvidenceRecord]:
        if not self.path.exists():
            return []
        records: list[EvidenceRecord] = []
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(record_from_dict(json.loads(line)))
        return records

    def filter(
        self,
        *,
        layer: Layer | None = None,
        spec_ref: str | None = None,
        device_name: str | None = None,
        provenance: EvidenceStatus | None = None,
        scope: Scope | None = None,
    ) -> list[EvidenceRecord]:
        return [
            record
            for record in self.load_all()
            if (layer is None or record.layer == layer)
            and (spec_ref is None or record.spec_ref == spec_ref)
            and (device_name is None or record.device.name == device_name)
            and (provenance is None or record.provenance == provenance)
            and (scope is None or record.scope == scope)
        ]


def env_git_sha(env: dict[str, str] | None = None) -> str:
    env = env if env is not None else dict(os.environ)
    return env.get("PARETO_GIT_SHA", "")


from paretoplanner.evidence.l0_import import (  # noqa: E402 - avoids circular import with EvidenceRecord
    L0EvidenceKey,
    L0EvidenceRow,
    import_l0_jsonl,
    l0_row_to_record,
    validate_l0_evidence_gate,
)

__all__ = [
    "CloudOpexCost",
    "Cost",
    "CostModelType",
    "DeviceInfo",
    "EvidenceRecord",
    "EvidenceStatus",
    "EvidenceStore",
    "FRONTIER_STATUSES",
    "FlashAttnL0Metrics",
    "L0Controls",
    "L0EvidenceKey",
    "L0EvidenceRow",
    "L0KernelMetrics",
    "Layer",
    "Metrics",
    "Quality",
    "RMSNormL0Metrics",
    "RuntimeStack",
    "SCHEMA_VERSION",
    "SILICON_STATUSES",
    "Scope",
    "SovereignCapexCost",
    "SoftwareInfo",
    "Verdict",
    "WorkloadFingerprint",
    "deterministic_id",
    "env_git_sha",
    "estimate_capex_cost",
    "estimate_opex_cost",
    "import_l0_jsonl",
    "l0_row_to_record",
    "migrate_v01",
    "min_trust",
    "record_from_dict",
    "record_to_json",
    "validate_l0_evidence_gate",
]
