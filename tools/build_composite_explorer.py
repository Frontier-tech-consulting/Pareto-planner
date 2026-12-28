#!/usr/bin/env python3
"""Deterministic data-pipeline builder for whole-enterprise composite Pareto curves.

Cross-references versioned workload YAMLs (``examples/quickscale-rag.yaml``) and
enterprise environment YAMLs (``examples/sme-profiles/sme-01..05*.yaml``) against
L0 hardware datasheets in ``paretoplanner.targets``, computes an itemized
regional datacenter operational cost ledger (CapEx amortization, PUE-adjusted
energy, WAN egress), runs ``simulate_enterprise_curve()``, and emits:

- ``<out_dir>/composite_data.json`` (strict RFC-8259 JSON with datasheet audit & cost ledger)
- ``<out_dir>/enterprise_sme_baselines_interactivity_vs_tco.{svg,png}`` (byte-stable)
- ``<out_dir>/index.html`` (InferenceX-workflow interactive explorer + reproducibility modal)
- ``<out_dir>/vercel.json`` (ready for ``vercel deploy <out_dir> --prod``)

Usage:
    uv run --extra plot python tools/build_composite_explorer.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from paretoplanner.environments import (
    EdgeEnvironment,
    Environment,
    HybridEnvironment,
    RackEnvironment,
    load_environment,
)
from paretoplanner.planner.plot import plot_composite_curves
from paretoplanner.simulate.composite import (
    EnterpriseCompositeCurve,
    simulate_enterprise_curve,
)
from paretoplanner.targets import get as get_target
from paretoplanner.workload import WorkloadSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKLOAD = REPO_ROOT / "examples" / "quickscale-rag.yaml"
DEFAULT_PROFILES_DIR = REPO_ROOT / "examples" / "sme-profiles"
DEFAULT_OUT_DIR = REPO_ROOT / "dist" / "s4.2-pareto-plots"
HOURS_PER_MONTH = 730.0
HOURS_PER_YEAR = 8760.0
DEFAULT_CONCURRENCIES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)

#: Human-readable display metadata keyed by versioned environment YAML name.
PROFILE_DISPLAY_META: dict[str, dict[str, str]] = {
    "sme-01-sota-disaggregated-edge-cloud": {
        "short_name": "B200 + H100 + 80× SD8Gen3 (vLLM · QNN)",
        "archetype": "Legal & FinTech Copilot (Disagg Cloud + Edge)",
        "region": "US (Commercial Colocation · $0.14/kWh)",
    },
    "sme-02-cost-optimized-midtier-fp8": {
        "short_name": "4× L4 + A100 + 120× SD8Gen2 (vLLM · QNN)",
        "archetype": "Cost-Optimized Mid-Tier SaaS",
        "region": "US (Mid-Tier Colocation · $0.14/kWh)",
    },
    "sme-03-sovereign-eu-regulated-hybrid": {
        "short_name": "H100 + A100 + 100× SD8Gen2/3 (EU Hybrid)",
        "archetype": "Sovereign EU Regulated Hybrid (GDPR/DORA)",
        "region": "EU On-Prem Sovereign ($0.22/kWh · $0/GB Egress)",
    },
    "sme-04-offline-edge-first-field-ops": {
        "short_name": "100× SD8Gen2/3 Edge-Only (QNN · Offline)",
        "archetype": "Air-Gapped Offline Field Ops",
        "region": "On-Device Field Fleet ($0.14/kWh · Air-Gapped)",
    },
    "sme-05-agentic-multiturn-kv-tiered-rack": {
        "short_name": "B200 + 2× H100 + 4× L4 (KV-Tiered Rack)",
        "archetype": "Multi-Turn Agentic Cloud Rack (40 GPUs)",
        "region": "US Sovereign Rack ($0.14/kWh · PUE 1.30)",
    },
}


def _tier_cost_breakdown(tier_env: EdgeEnvironment | RackEnvironment) -> dict[str, Any]:
    """Extract exact CapEx amortization + PUE-adjusted energy breakdown from a tier YAML."""
    cost = tier_env.cost
    if cost is None or cost.model != "sovereign_capex":
        return {
            "model": cost.model if cost else "undeclared",
            "capex_usd": 0.0,
            "amortization_months": 0,
            "utilization_pct": 0.0,
            "power_kw": 0.0,
            "pue": 1.0,
            "electricity_usd_per_kwh": 0.0,
            "capex_amort_usd_hr": 0.0,
            "energy_usd_hr": 0.0,
            "total_usd_hr": 0.0,
        }
    capex = float(cost.capex_usd or 0.0)
    amort_mo = int(cost.amortization_months or 36)
    util = max(0.01, float(cost.utilization_pct) / 100.0)
    power_kw = (
        float(tier_env.effective_power_kw)
        if isinstance(tier_env, RackEnvironment)
        else float(cost.power_kw or 0.0)
    )
    pue = float(cost.pue)
    elec = 0.12 if cost.electricity_usd_per_kwh is None else float(cost.electricity_usd_per_kwh)
    capex_hr = capex / (amort_mo * HOURS_PER_MONTH * util)
    energy_hr = power_kw * pue * elec
    return {
        "model": cost.model,
        "capex_usd": round(capex, 2),
        "amortization_months": amort_mo,
        "utilization_pct": round(float(cost.utilization_pct), 1),
        "power_kw": round(power_kw, 3),
        "pue": round(pue, 3),
        "electricity_usd_per_kwh": round(elec, 4),
        "capex_amort_usd_hr": round(capex_hr, 4),
        "energy_usd_hr": round(energy_hr, 4),
        "total_usd_hr": round(capex_hr + energy_hr, 4),
    }


def _datasheet_audit(env: Environment) -> list[dict[str, Any]]:
    """Cross-reference every declared hardware node/device against L0 target datasheets."""
    rows: list[dict[str, Any]] = []

    def add_rack(rack: RackEnvironment, tier: str) -> None:
        for node in rack.nodes:
            spec = get_target(node.target)
            total_chips = node.count * node.gpus_per_node
            rows.append(
                {
                    "tier": tier,
                    "target": spec.key,
                    "vendor": spec.vendor,
                    "isa": spec.isa.value,
                    "node_count": node.count,
                    "chips_per_node": node.gpus_per_node,
                    "total_chips": total_chips,
                    "tp_degree": node.tp_degree,
                    "engine": node.engine,
                    "quant": node.quant.value if node.quant else "fp16",
                    "vram_gb_per_chip": spec.mem_capacity_gb,
                    "mem_bw_gb_s_per_chip": spec.mem_bandwidth_gbs,
                    "tdp_w_per_chip": spec.power_w,
                    "interconnect": spec.interconnect,
                    "datasheet_peak_kw": round((total_chips * spec.power_w) / 1000.0, 3),
                    "datasheet_source": spec.source,
                    "provenance": spec.status.value,
                }
            )

    def add_edge(edge: EdgeEnvironment, tier: str) -> None:
        for dev in edge.devices:
            spec = get_target(dev.target)
            rows.append(
                {
                    "tier": tier,
                    "target": spec.key,
                    "vendor": spec.vendor,
                    "isa": spec.isa.value,
                    "device_count": dev.count,
                    "runtime": dev.runtime.value,
                    "weight_dtype": dev.numerics.weight_dtype,
                    "vram_gb_per_chip": spec.mem_capacity_gb,
                    "mem_bw_gb_s_per_chip": spec.mem_bandwidth_gbs,
                    "tdp_w_per_chip": spec.power_w,
                    "interconnect": spec.interconnect,
                    "datasheet_peak_kw": round((dev.count * spec.power_w) / 1000.0, 3),
                    "datasheet_source": spec.source,
                    "provenance": spec.status.value,
                }
            )

    if isinstance(env, HybridEnvironment):
        add_edge(env.edge_tier, "edge")
        add_rack(env.cloud_tier, "cloud")
    elif isinstance(env, RackEnvironment):
        add_rack(env, "cloud")
    elif isinstance(env, EdgeEnvironment):
        add_edge(env, "edge")
    return rows


def build_operational_cost_ledger(
    env: Environment,
    curve: EnterpriseCompositeCurve,
    yaml_rel_path: str,
) -> dict[str, Any]:
    """Assemble the full regional datacenter & edge operational cost audit ledger."""
    meta = PROFILE_DISPLAY_META.get(env.name, {})
    cloud_cost: dict[str, Any] | None = None
    edge_cost: dict[str, Any] | None = None
    wan_meta: dict[str, Any] | None = None
    data_plane_meta: dict[str, Any] | None = None

    if isinstance(env, HybridEnvironment):
        edge_cost = _tier_cost_breakdown(env.edge_tier)
        cloud_cost = _tier_cost_breakdown(env.cloud_tier)
        wan_meta = {
            "wan_rtt_ms": env.wan_link.wan_rtt_ms,
            "wan_transfer_gbps": env.wan_link.wan_transfer_gbps,
            "wan_usd_per_gb": env.wan_link.wan_usd_per_gb,
            "provenance": env.wan_link.provenance,
        }
        data_plane_meta = {
            "name": env.data_plane.name,
            "engine": env.data_plane.engine,
            "vcpu_count": env.data_plane.vcpu_count,
            "ram_gb": env.data_plane.ram_gb,
            "nvme_gb": env.data_plane.nvme_gb,
            "throughput_mb_s": env.data_plane.throughput_mb_s,
            "ram_transfer_gbps": env.data_plane.ram_transfer_gbps,
        }
    elif isinstance(env, RackEnvironment):
        cloud_cost = _tier_cost_breakdown(env)
    elif isinstance(env, EdgeEnvironment):
        edge_cost = _tier_cost_breakdown(env)

    # Peak-concurrency WAN egress hourly cost from the simulated curve
    wan_hr_peak = (
        float(curve.points[-1].config_summary.get("wan_hourly_usd", 0.0)) if curve.points else 0.0
    )
    total_hr = (
        (cloud_cost["total_usd_hr"] if cloud_cost else 0.0)
        + (edge_cost["total_usd_hr"] if edge_cost else 0.0)
        + wan_hr_peak
    )
    return {
        "environment_name": env.name,
        "yaml_source": yaml_rel_path,
        "region": meta.get("region", "Declared YAML Region"),
        "cloud_tier_cost": cloud_cost,
        "edge_tier_cost": edge_cost,
        "wan_link": wan_meta,
        "data_plane": data_plane_meta,
        "wan_egress_peak_usd_hr": round(wan_hr_peak, 4),
        "total_hourly_tco_usd": round(total_hr, 2),
        "annualized_tco_usd": round(total_hr * HOURS_PER_YEAR, 2),
        "hardware_datasheet_audit": _datasheet_audit(env),
    }


def _render_vercel_json() -> str:
    return json.dumps(
        {
            "$schema": "https://openapi.vercel.sh/vercel.json",
            "cleanUrls": True,
            "trailingSlash": False,
            "headers": [
                {
                    "source": "/composite_data.json",
                    "headers": [
                        {
                            "key": "Cache-Control",
                            "value": "public, max-age=60, stale-while-revalidate=300",
                        }
                    ],
                },
                {
                    "source": "/(.*)\\.(svg|png)",
                    "headers": [{"key": "Cache-Control", "value": "public, max-age=3600"}],
                },
            ],
        },
        indent=2,
    ) + "\n"


def _render_explorer_html() -> str:
    """Return the InferenceX-workflow interactive HTML explorer consuming composite_data.json."""
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ParetoPlanner — Enterprise Composite Pareto Curves</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
  .wrap { max-width: 1420px; margin: 18px auto; padding: 0 20px; }
  .topbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; flex-wrap: wrap; gap: 12px; }
  .tabs { display: inline-flex; background: #e2e8f0; border-radius: 10px; padding: 3px; }
  .tab { border: none; background: transparent; padding: 7px 15px; border-radius: 8px; font-weight: 600; font-size: 13px; cursor: pointer; color: #334155; }
  .tab.active { background: #fff; color: #0f172a; box-shadow: 0 1px 2px rgba(0,0,0,0.08); }
  .layout { display: grid; grid-template-columns: 1fr 330px; gap: 16px; align-items: start; }
  @media (max-width: 1040px) { .layout { grid-template-columns: 1fr; } }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
  .chart-wrap { position: relative; width: 100%; }
  svg#interactive-svg { width: 100%; height: 500px; display: block; background: #fff; }
  #tooltip { position: absolute; pointer-events: none; display: none; background: #ffffff; border: 1px solid #94a3b8; border-radius: 10px; padding: 12px 14px; box-shadow: 0 10px 25px rgba(15,23,42,0.16); font-size: 12px; min-width: 285px; z-index: 20; }
  .bar { display: flex; height: 8px; border-radius: 4px; overflow: hidden; margin: 6px 0; background: #e2e8f0; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .sys-row { display: flex; align-items: center; gap: 9px; padding: 8px 10px; border-radius: 8px; cursor: pointer; font-size: 12.5px; font-weight: 600; transition: background 0.12s, opacity 0.12s; }
  .sys-row:hover { background: #f1f5f9; }
  .sys-row.off { opacity: 0.35; text-decoration: line-through; }
  .sys-row.spotlight { background: #eff6ff; outline: 1px solid #93c5fd; }
  .swatch { width: 11px; height: 11px; border-radius: 50%; flex-shrink: 0; }
  .switch-row { display: flex; align-items: center; justify-content: space-between; padding: 7px 2px; font-size: 12.5px; font-weight: 600; color: #334155; }
  .tco-strip { display: flex; align-items: stretch; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; background: #fff; margin-top: 14px; font-size: 12px; }
  .tco-cell { flex: 1; padding: 8px 12px; border-right: 1px solid #e2e8f0; text-align: center; }
  .tco-cell:last-child { border-right: none; }
  .tco-head { color: #64748b; font-size: 11px; font-weight: 600; margin-bottom: 3px; }
  .tco-val { font-weight: 700; font-size: 13.5px; color: #0f172a; }
  .repro-card { margin-top: 14px; padding: 12px 14px; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 12px; font-size: 12px; color: #334155; }
  .modal-bg { position: fixed; inset: 0; background: rgba(15,23,42,0.45); display: none; align-items: center; justify-content: center; z-index: 50; }
  .modal { background: #fff; border-radius: 14px; max-width: 680px; width: 92%; max-height: 88vh; overflow-y: auto; padding: 20px 22px; box-shadow: 0 20px 50px rgba(0,0,0,0.25); font-size: 13px; }
  pre { background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 11.5px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }
  th { background: #f8fafc; font-weight: 700; color: #334155; position: sticky; top: 0; }
  a.btn-dl { border: 1px solid #cbd5e1; background: #fff; color: #0f172a; padding: 6px 11px; border-radius: 8px; font-size: 12.5px; font-weight: 600; text-decoration: none; }
  a.btn-dl:hover { background: #f1f5f9; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1 style="margin:0 0 3px 0;font-size:21px;">Enterprise RAG Composite — Total Tokens per $1 TCO</h1>
      <div style="color:#475569;font-size:13px;">vs. P90 Interactivity (tok/s/user) · Hover a system to spotlight · Click any point for operational cost ledger &amp; datasheet audit</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <div class="tabs">
        <button class="tab active" id="btn-chart">Chart</button>
        <button class="tab" id="btn-table">Table</button>
      </div>
      <a class="btn-dl" href="composite_data.json" download>↓ JSON</a>
      <a class="btn-dl" href="enterprise_sme_baselines_interactivity_vs_tco.svg" download>↓ SVG</a>
      <a class="btn-dl" href="enterprise_sme_baselines_interactivity_vs_tco.png" download>↓ PNG</a>
    </div>
  </div>

  <div class="layout">
    <div>
      <div class="card">
        <div id="view-chart" class="chart-wrap">
          <svg id="interactive-svg" viewBox="0 0 1000 500"></svg>
          <div id="tooltip"></div>
        </div>
        <div id="view-table" style="display:none;max-height:500px;overflow:auto;">
          <table>
            <thead>
              <tr>
                <th>System</th><th>Region</th><th>Hourly TCO</th><th>Conc.</th><th>P90 Interactivity</th><th>Tokens / $1 TCO</th><th>$/1M tok</th><th>Provenance</th>
              </tr>
            </thead>
            <tbody id="table-body"></tbody>
          </table>
        </div>
      </div>
      <div class="tco-strip" id="tco-strip"></div>
    </div>

    <div>
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <span style="font-size:12.5px;font-weight:700;color:#334155;">Systems (click to toggle · hover to focus)</span>
          <button id="btn-reset" style="border:none;background:none;color:#1d4ed8;font-weight:600;font-size:12px;cursor:pointer;">Reset</button>
        </div>
        <div id="sys-list"></div>
        <div style="border-top:1px solid #e2e8f0;margin-top:10px;padding-top:8px;">
          <div class="switch-row"><label for="chk-log">Log Scale (Interactivity)</label><input type="checkbox" id="chk-log" checked /></div>
          <div class="switch-row"><label for="chk-labels">Concurrency Labels</label><input type="checkbox" id="chk-labels" /></div>
        </div>
      </div>

      <div class="repro-card">
        <div style="font-weight:700;color:#0f172a;margin-bottom:4px;">✓ Every Result Is Reproducible</div>
        <div style="line-height:1.45;color:#475569;">
          Generated by <code>tools/build_composite_explorer.py</code> from versioned YAML declarations cross-referenced with L0 datasheets (<code>G-honesty</code>: hollow/dashed = <code>modelled</code>, filled/solid = <code>measured</code>). Click any point to inspect its itemized CapEx, energy, WAN cost ledger, and reproduction CLI.
        </div>
      </div>
    </div>
  </div>
</div>

<div class="modal-bg" id="modal-bg">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <strong style="font-size:16px;" id="m-title">Operational Cost &amp; Datasheet Audit</strong>
      <button id="m-close" style="border:none;background:#f1f5f9;border-radius:6px;padding:4px 10px;cursor:pointer;font-weight:700;">✕</button>
    </div>
    <div id="m-body"></div>
  </div>
</div>

<script>
const PALETTE = ["#15803d","#b91c1c","#1d4ed8","#7e22ce","#c2410c"];
fetch("composite_data.json").then(r => r.json()).then(data => {
  const curves = data.curves;
  const active = new Set(curves.map((_, i) => i));
  let spotlightIdx = null;

  const sysList = document.getElementById("sys-list");
  const tcoStrip = document.getElementById("tco-strip");
  const chkLog = document.getElementById("chk-log");
  const chkLabels = document.getElementById("chk-labels");
  const btnChart = document.getElementById("btn-chart");
  const btnTable = document.getElementById("btn-table");
  const viewChart = document.getElementById("view-chart");
  const viewTable = document.getElementById("view-table");
  const modalBg = document.getElementById("modal-bg");
  const mTitle = document.getElementById("m-title");
  const mBody = document.getElementById("m-body");

  document.getElementById("m-close").onclick = () => { modalBg.style.display = "none"; };
  modalBg.onclick = e => { if (e.target === modalBg) modalBg.style.display = "none"; };

  function buildTcoStrip() {
    tcoStrip.innerHTML = `<div class="tco-cell" style="background:#f8fafc;flex:0.85;"><div class="tco-head">System TCO</div><div class="tco-val" style="font-size:12px;">$/hr (CapEx+Pwr)</div></div>`;
    curves.forEach((c, i) => {
      const color = PALETTE[i % PALETTE.length];
      const cell = document.createElement("div");
      cell.className = "tco-cell";
      cell.innerHTML = `<div class="tco-head" style="color:${color};">${c.environment_name.slice(0,6).toUpperCase()}</div><div class="tco-val">$${c.hourly_tco_usd.toFixed(2)}/hr</div>`;
      tcoStrip.appendChild(cell);
    });
  }

  function buildSidebar() {
    sysList.innerHTML = "";
    curves.forEach((c, i) => {
      const color = PALETTE[i % PALETTE.length];
      const row = document.createElement("div");
      row.className = "sys-row" + (active.has(i) ? "" : " off") + (spotlightIdx === i ? " spotlight" : "");
      row.title = c.archetype + " — " + c.operational_cost_ledger.region;
      row.innerHTML = `<span class="swatch" style="background:${c.provenance === "measured" ? color : "#fff"};border:2.5px solid ${color};"></span><span style="flex:1;">${c.short_name}</span>`;
      row.onmouseenter = () => { if (active.has(i)) { spotlightIdx = i; render(); } };
      row.onmouseleave = () => { spotlightIdx = null; render(); };
      row.onclick = () => {
        if (active.has(i) && active.size > 1) active.delete(i);
        else active.add(i);
        spotlightIdx = null;
        buildSidebar();
        render();
      };
      sysList.appendChild(row);
    });
  }

  function openAuditModal(c, p, color) {
    const ledger = c.operational_cost_ledger;
    mTitle.textContent = `${c.short_name} — Concurrency ${p.concurrency}`;
    const cloudRows = ledger.cloud_tier_cost
      ? `Cloud: $${ledger.cloud_tier_cost.capex_usd.toLocaleString()} CapEx (${ledger.cloud_tier_cost.amortization_months}mo @ ${ledger.cloud_tier_cost.utilization_pct}% util) = $${ledger.cloud_tier_cost.capex_amort_usd_hr}/hr + ${ledger.cloud_tier_cost.power_kw}kW × PUE ${ledger.cloud_tier_cost.pue} × $${ledger.cloud_tier_cost.electricity_usd_per_kwh}/kWh = $${ledger.cloud_tier_cost.energy_usd_hr}/hr`
      : "Cloud: None (Air-gapped edge only)";
    const edgeRows = ledger.edge_tier_cost
      ? `Edge: $${ledger.edge_tier_cost.capex_usd.toLocaleString()} CapEx (${ledger.edge_tier_cost.amortization_months}mo @ ${ledger.edge_tier_cost.utilization_pct}% util) = $${ledger.edge_tier_cost.capex_amort_usd_hr}/hr + $${ledger.edge_tier_cost.energy_usd_hr}/hr energy`
      : "Edge: None (Cloud rack only)";
    const hwList = ledger.hardware_datasheet_audit.map(h =>
      `<li><code>${h.target}</code> (${h.tier}, ${h.isa}): ${h.total_chips || h.device_count}× · ${h.vram_gb_per_chip} GB VRAM · ${h.mem_bw_gb_s_per_chip} GB/s · ${h.tdp_w_per_chip}W TDP (${h.datasheet_peak_kw} kW peak)</li>`
    ).join("");
    mBody.innerHTML = `
      <div style="margin-bottom:10px;color:#475569;"><strong>Region:</strong> ${ledger.region}<br/><strong>YAML Source:</strong> <code>${ledger.yaml_source}</code></div>
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:12px;">
        <div style="background:#f8fafc;padding:10px;border-radius:8px;border:1px solid #e2e8f0;"><div style="font-size:11px;color:#64748b;">Tokens / $1 TCO</div><strong style="font-size:16px;color:${color};">${(p.tokens_per_dollar_tco/1e6).toFixed(2)}M</strong></div>
        <div style="background:#f8fafc;padding:10px;border-radius:8px;border:1px solid #e2e8f0;"><div style="font-size:11px;color:#64748b;">P90 Interactivity</div><strong style="font-size:16px;">${p.interactivity_tok_s_per_user.toFixed(1)} tok/s</strong></div>
        <div style="background:#f8fafc;padding:10px;border-radius:8px;border:1px solid #e2e8f0;"><div style="font-size:11px;color:#64748b;">Annualized TCO</div><strong style="font-size:16px;">$${Math.round(ledger.annualized_tco_usd).toLocaleString()}/yr</strong></div>
      </div>
      <div style="font-size:12px;margin-bottom:8px;line-height:1.5;"><strong>Operational Cost Ledger ($${ledger.total_hourly_tco_usd.toFixed(2)}/hr):</strong><br/>• ${cloudRows}<br/>• ${edgeRows}</div>
      <div style="font-size:12px;margin-bottom:8px;"><strong>L0 Datasheet Cross-Reference:</strong><ul style="margin:4px 0 0 18px;padding:0;">${hwList}</ul></div>
      <div style="font-size:12px;margin-bottom:4px;"><strong>Reproduce deterministically:</strong></div>
      <pre>uv run --extra plot python tools/build_composite_explorer.py</pre>
    `;
    modalBg.style.display = "flex";
  }

  function render() {
    const svg = document.getElementById("interactive-svg");
    const tip = document.getElementById("tooltip");
    const tbody = document.getElementById("table-body");
    svg.innerHTML = "";
    tbody.innerHTML = "";

    const shown = curves.map((c, i) => ({ c, i, color: PALETTE[i % PALETTE.length] })).filter(x => active.has(x.i));
    const allPts = shown.flatMap(x => x.c.points);
    const useLog = chkLog.checked;
    const showLabels = chkLabels.checked;

    const W = 1000, H = 500, ml = 76, mr = 32, mt = 28, mb = 52;
    const pw = W - ml - mr, ph = H - mt - mb;

    const minX = useLog ? Math.max(1, Math.min(...allPts.map(p => p.interactivity_tok_s_per_user)) * 0.8) : 0;
    const maxX = Math.max(10, ...allPts.map(p => p.interactivity_tok_s_per_user)) * 1.15;
    const maxY = Math.max(1, ...allPts.map(p => p.tokens_per_dollar_tco / 1e6)) * 1.12;

    const sx = x => useLog
      ? ml + ((Math.log10(Math.max(minX, x)) - Math.log10(minX)) / (Math.log10(maxX) - Math.log10(minX))) * pw
      : ml + (x / maxX) * pw;
    const sy = y => mt + ph - (y / maxY) * ph;

    const ns = "http://www.w3.org/2000/svg";
    const add = (tag, attrs, parent = svg) => {
      const el = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
      parent.appendChild(el);
      return el;
    };

    for (let i = 0; i <= 5; i++) {
      const yv = (maxY / 5) * i;
      add("line", { x1: ml, y1: sy(yv), x2: ml + pw, y2: sy(yv), stroke: "#e2e8f0" });
      add("text", { x: ml - 10, y: sy(yv) + 4, "text-anchor": "end", "font-size": 11, fill: "#475569" }).textContent = yv.toFixed(1) + "M";
    }
    const xTicks = useLog ? [5, 10, 20, 50, 100, 200, 500, 1000].filter(v => v >= minX && v <= maxX) : [0,1,2,3,4,5].map(i => (maxX/5)*i);
    xTicks.forEach(xv => {
      add("line", { x1: sx(xv), y1: mt, x2: sx(xv), y2: mt + ph, stroke: "#e2e8f0" });
      add("text", { x: sx(xv), y: mt + ph + 20, "text-anchor": "middle", "font-size": 11, fill: "#475569" }).textContent = xv.toFixed(0);
    });

    add("rect", { x: ml, y: mt, width: pw, height: ph, fill: "none", stroke: "#94a3b8" });
    add("text", { x: ml + pw / 2, y: H - 10, "text-anchor": "middle", "font-size": 13, "font-weight": 600, fill: "#0f172a" }).textContent = "P90 Interactivity (tok/s/user)" + (useLog ? " [Log Scale]" : "");
    add("text", { x: 20, y: mt + ph / 2, transform: `rotate(-90 20 ${mt + ph / 2})`, "text-anchor": "middle", "font-size": 13, "font-weight": 600, fill: "#0f172a" }).textContent = "Total Tokens per $1 TCO (M tok/$)";
    add("text", { x: ml + pw - 10, y: mt + 20, "text-anchor": "end", "font-size": 12, "font-weight": 700, fill: "#0f172a" }).textContent = "Better ↗";

    shown.forEach(({ c, i, color }) => {
      const faded = spotlightIdx !== null && spotlightIdx !== i;
      const alpha = faded ? 0.14 : 1.0;
      const pts = [...c.points].sort((a, b) => a.concurrency - b.concurrency);
      const d = pts.map((p, k) => `${k === 0 ? "M" : "L"}${sx(p.interactivity_tok_s_per_user).toFixed(1)},${sy(p.tokens_per_dollar_tco / 1e6).toFixed(1)}`).join(" ");
      add("path", { d, fill: "none", stroke: color, "stroke-width": spotlightIdx === i ? 3.2 : 2.3, "stroke-dasharray": c.provenance === "measured" ? "" : "6,4", opacity: alpha });

      if (!faded) {
        const anchor = pts[Math.floor(pts.length * 0.65)];
        const bx = sx(anchor.interactivity_tok_s_per_user) + 8;
        const by = sy(anchor.tokens_per_dollar_tco / 1e6) - 10;
        const tagText = c.short_name.split(" (")[0];
        const w = Math.max(80, tagText.length * 6.5 + 14);
        add("rect", { x: Math.min(bx, ml + pw - w - 4), y: by - 12, width: w, height: 18, rx: 5, fill: color, opacity: 0.92 });
        add("text", { x: Math.min(bx, ml + pw - w - 4) + 7, y: by + 1, "font-size": 10.5, "font-weight": 700, fill: "#fff" }).textContent = tagText;
      }

      pts.forEach(p => {
        const cx = sx(p.interactivity_tok_s_per_user), cy = sy(p.tokens_per_dollar_tco / 1e6);
        const dot = add("circle", { cx, cy, r: spotlightIdx === i ? 5.2 : 4.4, fill: c.provenance === "measured" ? color : "#fff", stroke: color, "stroke-width": 2.0, opacity: alpha, style: "cursor:pointer;" });
        if (showLabels && !faded) add("text", { x: cx + 7, y: cy + 3, "font-size": 9.5, fill: "#334155" }).textContent = `c=${p.concurrency}`;
        dot.addEventListener("mouseenter", () => {
          const st = p.stage_breakdown_ms;
          const tot = Math.max(0.01, p.e2e_latency_p95_ms);
          const serialPct = ((st.data_plane + st.wan_rtt + st.kv_transfer) / tot * 100).toFixed(1);
          const edgePct = (st.edge_compute / tot * 100).toFixed(1);
          const cloudPct = ((st.cloud_prefill + st.cloud_decode) / tot * 100).toFixed(1);
          tip.innerHTML = `
            <div style="font-weight:700;color:${color};margin-bottom:2px;">${c.short_name}</div>
            <div style="color:#64748b;font-size:11px;margin-bottom:6px;">${c.operational_cost_ledger.region} · $${c.hourly_tco_usd.toFixed(2)}/hr</div>
            <div><strong>Concurrency:</strong> ${p.concurrency} &nbsp;|&nbsp; <span class="pill" style="background:#e0f2fe;color:#0369a1;">${p.provenance}</span></div>
            <div style="margin-top:4px;"><strong>${(p.tokens_per_dollar_tco/1e6).toFixed(2)}M tok/$</strong> ($${p.cost_usd_per_1m.toFixed(4)}/1M) &nbsp;·&nbsp; <strong>${p.interactivity_tok_s_per_user.toFixed(1)} tok/s/user</strong></div>
            <div style="margin-top:6px;font-size:11px;color:#334155;">Stage share: Cloud ${cloudPct}% · Edge ${edgePct}% · Serial/WAN/KV ${serialPct}%</div>
            <div class="bar"><div style="width:${cloudPct}%;background:#15803d;"></div><div style="width:${edgePct}%;background:#2563eb;"></div><div style="width:${serialPct}%;background:#d97706;"></div></div>
            <div style="font-size:11px;color:#1d4ed8;margin-top:4px;font-weight:600;">Click point for cost ledger &amp; datasheet audit →</div>
          `;
          tip.style.display = "block";
          tip.style.left = Math.min(cx + 16, W - 310) + "px";
          tip.style.top = Math.max(10, cy - 85) + "px";
        });
        dot.addEventListener("mouseleave", () => { tip.style.display = "none"; });
        dot.addEventListener("click", () => openAuditModal(c, p, color));

        const tr = document.createElement("tr");
        tr.innerHTML = `<td><strong style="color:${color};">${c.short_name}</strong></td><td>${c.operational_cost_ledger.region}</td><td>$${c.hourly_tco_usd.toFixed(2)}/hr</td><td>${p.concurrency}</td><td>${p.interactivity_tok_s_per_user.toFixed(1)} tok/s</td><td>${(p.tokens_per_dollar_tco/1e6).toFixed(2)}M</td><td>$${p.cost_usd_per_1m.toFixed(4)}</td><td>${p.provenance}</td>`;
        tbody.appendChild(tr);
      });
    });
  }

  document.getElementById("btn-reset").onclick = () => { curves.forEach((_, i) => active.add(i)); spotlightIdx = null; buildSidebar(); render(); };
  chkLog.onchange = render;
  chkLabels.onchange = render;
  btnChart.onclick = () => { btnChart.classList.add("active"); btnTable.classList.remove("active"); viewChart.style.display = ""; viewTable.style.display = "none"; };
  btnTable.onclick = () => { btnTable.classList.add("active"); btnChart.classList.remove("active"); viewTable.style.display = ""; viewChart.style.display = "none"; };

  buildTcoStrip();
  buildSidebar();
  render();
});
</script>
</body>
</html>
"""


def build_composite_explorer(
    *,
    workload_path: Path = DEFAULT_WORKLOAD,
    profiles_dir: Path = DEFAULT_PROFILES_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    kv_cache_hit_rate: float = 0.75,
    concurrencies: tuple[int, ...] = DEFAULT_CONCURRENCIES,
) -> Path:
    """Run the full YAML + L0-datasheet + roofline + TCO pipeline and emit explorer artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    workload = WorkloadSpec.from_yaml(workload_path)
    profile_paths = sorted(profiles_dir.glob("*.yaml"))
    if not profile_paths:
        raise FileNotFoundError(f"No enterprise profile YAMLs found in {profiles_dir}")

    curves: list[EnterpriseCompositeCurve] = []
    curve_dicts: list[dict[str, Any]] = []

    for profile_path in profile_paths:
        env = load_environment(profile_path)
        curve = simulate_enterprise_curve(
            workload,
            env,
            concurrencies=concurrencies,
            kv_cache_hit_rate=kv_cache_hit_rate,
        )
        curves.append(curve)
        rel_yaml = str(profile_path.relative_to(REPO_ROOT))
        ledger = build_operational_cost_ledger(env, curve, rel_yaml)
        meta = PROFILE_DISPLAY_META.get(env.name, {})
        item = curve.to_dict()
        item["short_name"] = meta.get("short_name", env.name)
        item["archetype"] = meta.get("archetype", curve.description)
        item["yaml_path"] = rel_yaml
        item["hourly_tco_usd"] = ledger["total_hourly_tco_usd"]
        item["operational_cost_ledger"] = ledger
        curve_dicts.append(item)

    plot_composite_curves(
        curves,
        out_dir,
        prefix="enterprise_sme_baselines",
        title="Whole-Enterprise Composite Pareto Curves — SME-01..05 (Real Roofline + CapEx TCO)",
    )

    payload = {
        "schema_version": "1.0",
        "generator": "tools/build_composite_explorer.py",
        "workload": {
            "name": workload.name,
            "yaml_source": str(workload_path.relative_to(REPO_ROOT)),
            "model": workload.stages[0].model if workload.stages else "",
            "prompt_tokens_mid": int(
                (workload.traffic.input_tokens_min + workload.traffic.input_tokens_max) // 2
            ),
            "output_tokens": int(workload.traffic.output_tokens),
            "kv_cache_hit_rate": kv_cache_hit_rate,
        },
        "curves": curve_dicts,
    }
    json_path = out_dir / "composite_data.json"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "index.html").write_text(_render_explorer_html(), encoding="utf-8")
    (out_dir / "vercel.json").write_text(_render_vercel_json(), encoding="utf-8")
    return json_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, default=DEFAULT_WORKLOAD)
    parser.add_argument("--profiles-dir", type=Path, default=DEFAULT_PROFILES_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--kv-cache-hit-rate", type=float, default=0.75)
    args = parser.parse_args()

    json_path = build_composite_explorer(
        workload_path=args.workload,
        profiles_dir=args.profiles_dir,
        out_dir=args.out_dir,
        kv_cache_hit_rate=args.kv_cache_hit_rate,
    )
    print(f"Built {json_path} + SVG/PNG plots + index.html + vercel.json in {args.out_dir}")


if __name__ == "__main__":
    main()
