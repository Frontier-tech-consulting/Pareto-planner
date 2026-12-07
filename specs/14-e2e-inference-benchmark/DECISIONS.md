# DECISIONS — Spec 14, end-to-end inference benchmark

Append-only. Each entry: date, decision, rationale, alternatives rejected.

## 2026-12-07 — benchmark plan adopts four vendor methodologies, diverges deliberately on cross-tier scope

**Decision.** The benchmark matrix adopts, in this order of influence:

1. **MLPerf Inference v6.1** — the scenario taxonomy (Offline / Server / Interactive / SingleStream /
   MultiStream), the Datacenter-vs-Edge separation whose bars are never compared, and the Closed-vs-Open
   division discipline. Adopted as vocabulary, not as a submission target.
2. **Modular MAX** — separate the asynchronous all-at-once burst (throughput primary) from rate-controlled
   stages (latency primary), because latency under burst load becomes an obfuscated throughput metric; and
   report GPU utilisation alongside QPS so a scheduler concurrency cap is visible rather than misread as a
   kernel regression.
3. **llm-d** — `inference-perf` as the load generator and its per-stage metric set, the prefill-bound and
   decode-bound workload split, the 2K–48K prefix crossover sweep calibrated on a **warmed** pod pair, and
   the rule that *a run whose mechanism is not provably engaged measures nothing*.
4. **Qualcomm AI Hub Workbench + `geniex-bench`** — First-App-Load / Subsequent-App-Load / ~100-iteration
   steady-state split, memory reported as **range** (peak vs increase) rather than a scalar, per-layer
   compute-unit and HTP delegation proof, and the Snapdragon defaults (512 prompt / 128 generated / seed 42 /
   1 warmup + 5 measured).

**Rationale.** Each vendor answers a different question: MLPerf defines *what to report*, MAX defines *how
to separate throughput from latency*, llm-d defines *how to prove a KV mechanism engaged*, Qualcomm defines
*how to measure a phone honestly*. ParetoPlanner's question is none of theirs — it is *which cross-tier
configuration wins for a given workload and budget* — so the plan composes their disciplines and adds the
parts none of them have: stage-intent keyed records, provenance partitioning, and a cost-normalised
comparison across GPU, CPU, WAN and edge.

**Alternatives rejected.**
- *Submit to MLPerf Closed.* Requires reference-equivalent models and an audit trail; neither helps a
  customer choose a topology.
- *Adopt MAX's ShareGPTv3/Sonnet datasets wholesale.* GPU-serving shaped; no prefix-sharing workload that can
  prove a cache mechanism engaged, and no edge tier.
- *Adopt llm-d's Kubernetes-only harness unchanged.* It presumes a homogeneous GPU cluster; the CPU data
  plane, the WAN hop and the phone are outside it.
- *Report single-number memory from Workbench.* The vendor itself reports ranges because malloc pages may be
  reused; a scalar would overstate precision.

---

## 2026-12-07 — engagement proof precedes measurement, and precedes spend

**Decision.** Every scenario carries an `engagement.json` and no measurement window is admissible until every
required proof in it passes. A scenario whose proof fails is recorded as `skipped_unengaged` and costs
`$0.00`; nothing is provisioned to discover that it would not have measured anything.

**Rationale.** The llm-d P2P KV guide states the rule directly, and our own history shows the failure mode:
an FA-3 "validation" that could not distinguish Hopper kernels from an Ampere fallback reported a generation
string as if it were evidence (fixed in `5e3db7e` by checking the sm90 kernel modules actually installed).
Proof-first is the only discipline that makes a `measured` label mean something.

**Alternatives rejected.** *Trust the harness configuration* (a config file is a claim, not a proof);
*post-hoc detection* (a run already paid for is not recoverable); *skip proof for cheap scenarios* (cheap
scenarios still produce numbers that enter a dossier).

---

## 2026-12-07 — statistics are tier-dependent, and a p95 needs 100 samples

**Decision.** Low-sample tiers (`geniex-bench`, 5 measured repetitions) report **median ± stdev** only.
Server, CPU, WAN and Workbench runs report p50/p95/p99. A p95 is admissible **only** with `N >= 100`
independent samples in the steady-state window; the normaliser rejects and omits any p95 computed below that.

**Rationale.** A p95 over five samples is the maximum sample wearing a percentile's clothes. The engine
already refuses to fabricate a p95 from a small sample count (`MIN_SAMPLES_FOR_P95 = 40` in
`evidence/metrics.py`); this spec aligns the benchmark tier with that rule and raises the bar to 100 because
live runs have a long tail (peer-to-peer session establishment, TCP slow start) that a 40-sample window
would hide.

**Alternatives rejected.** *Report p95 everywhere for uniformity* (uniformly wrong); *report mean and stdev
only* (hides the tail an SLO is actually about).

---

## 2026-12-07 — the daily AI/cloud budget is a hard cap, and premium models run on discounted tiers only

**Decision.** Any benchmark session sums its enabled `LIVE_GATES` costs plus same-day spend and aborts before
provisioning if the total would exceed **$25.00/day**. Separately, LLM-assisted steps (plan drafting, review)
use the **Flex** service tier (50 % discount, sheddable) rather than the standard tier, and the most capable
model is reserved for deep audits rather than routine work.

**Rationale.** Two failure modes are both plausible and both expensive: a forgotten GPU session, and a
large-context prompt sent to a premium model on the standard tier. Making the cap and the tier explicit turns
both into a refusal rather than an invoice. Observed today: a premium-tier audit of a 112 k-token prompt cost
≈ $1.10 standard versus ≈ $0.55 flex, and a hydrogen audit of the same work cost $0.33 standard.

**Alternatives rejected.** *Rely on provider budget alerts* (they notify after the spend); *cap per scenario
only* (several cheap scenarios sum to a large day); *always use the premium model* (2.7–3× the cost for the
same structural review).

---

## 2026-12-07 — benchmark outputs are stage-keyed, provenance-partitioned, and digest-pinned

**Decision.** Every run emits `stage_record.json` keyed by the five published `StageIntent` members, plus
`engagement.json`, plus a `manifest.sha256` over the run directory. Every numeric field carries
`provenance` (`measured` / `modelled` / `vendor_claim`), `efficiency_basis` (`calibrated` / `plugin` /
`backend`) and the probe path + commit that produced it. Dossiers refuse to render a scenario whose
engagement verdict is `false`.

**Rationale.** This is the same discipline the evidence plane already enforces for records, applied to a
benchmark artifact: a number without a source cannot enter a frontier, and a stage without a proof cannot
enter a comparison. Keying by `StageIntent` means a new stage (or a new kernel generation) needs no new
schema.

**Alternatives rejected.** *Free-form JSON per scenario* (each probe invents its own field names, and the
dossier cannot compare); *a single flat metrics blob* (loses which stage a latency belongs to, which is what
makes the cascade breakdown possible).
