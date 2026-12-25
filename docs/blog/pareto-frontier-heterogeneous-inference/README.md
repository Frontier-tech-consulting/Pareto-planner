# Blog Package: Pareto Frontier for Heterogeneous Inference (Substack / NextGen Orchestration)

Ready-to-publish Substack article package with verified data tables, rendered figures, and independent high-thinking editorial review.

## Contents

| File | Description |
|---|---|
| [`article.md`](article.md) | Final polished, de-slopped Substack article (after applying all `6 MAJOR · 5 MINOR · 3 NIT` findings from `gemini-4-neon:high`) |
| [`review-gemini-4-neon-high.md`](review-gemini-4-neon-high.md) | Independent editorial & anti-slop review audit log from `google-vertex/gemini-4-neon` (`thinking: high`) |
| [`assets/01-pareto-composite-curves.png`](assets/01-pareto-composite-curves.png) | Figure 1 — Byte-stable static PNG of whole-enterprise composite Pareto curves (`SME-01..05`) |
| [`assets/01-pareto-composite-curves.svg`](assets/01-pareto-composite-curves.svg) | Figure 1 — Vector SVG version |
| [`assets/02-hybrid-architecture.png`](assets/02-hybrid-architecture.png) | Figure 2 — Full-stack `HybridEnvironment` vertical diagram (Substack-ready PNG) |
| [`assets/03-inferencex-reference-comparison.png`](assets/03-inferencex-reference-comparison.png) | Figure 3 — SemiAnalysis InferenceX reference screenshot |
| [`assets/02-pareto-dashboard-explorer.png`](assets/02-pareto-dashboard-explorer.png) | Figure 4 — ParetoPlanner interactive enterprise composite explorer screenshot |

## Vercel Deployment of the Interactive Explorer

The static explorer bundle is prepared at `dist/s4.2-pareto-plots/` (including `vercel.json`). Local Vercel CLI requires interactive OAuth login (`vercel login`) because the stored CLI token expired:

```bash
vercel login
vercel deploy dist/s4.2-pareto-plots --prod --yes
```
