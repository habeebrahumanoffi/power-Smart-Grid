# Phase 6.2 — Ablation Study: PFIS with D1-D4 Removed in Turn

Leave-one-out on PFIS's already-computed per-sample component scores
(`{grid}_pfis_scores.csv`), remaining 3 weights renormalized to sum to 1.
No retraining, no new detector computation — reuses Phase 5.8's
`evaluate_detector`.

## Results (ROC AUC / F1)

| Grid | Full PFIS | Without D1 | Without D2 | Without D3 | Without D4 |
|---|---|---|---|---|---|
| IEEE14 | 0.857 / 0.505 | 0.873 / 0.454 | **0.873 / 0.562** | 0.860 / 0.511 | 0.815 / 0.469 |
| IEEE39 | 0.599 / 0.235 | 0.580 / 0.232 | **0.637 / 0.248** | 0.588 / 0.235 | 0.585 / 0.231 |
| IEEE118 | 0.646 / 0.293 | 0.625 / 0.293 | 0.669 / 0.327 | 0.597 / 0.264 | **0.670 / 0.289** |

Full metrics: `reports/phase6/{grid}_ablation.json`, `ablation_summary.csv`. Figure: `visualizations/physbdd/ablation_comparison.png`.

## Observations — this pinpoints Phase 5.8's fusion gap
- **D2 (physics-STRIP) is a net-negative component on all 3 grids**: removing it never hurts AUC, and improves it on IEEE39 (+0.038) and IEEE118 (+0.023), plus the best F1 on 2/3 grids. This directly explains Phase 5.8's finding that fixed-weight PFIS loses to its best single component — D2's own report (`D1-D2` comparison in `D2_Report.md`) already noted its FPR (0.12-0.16) runs 2-3x higher than D1's calibrated 0.05, so it dilutes the fusion with noise more than it adds signal.
- **No single component is universally most valuable** — D4 is the biggest single contributor on IEEE14 (removing it costs -0.042 AUC, the largest drop of any grid/component pair) but is net-neutral-to-negative on IEEE118 (removing it *helps*, +0.024). D1's removal is roughly neutral everywhere (-0.019 to +0.016) despite being weighted highest (0.35) in the fixed scheme.
- This is the concrete, actionable version of Phase 5.8's flagged gap: **dropping D2 and re-weighting is a directly testable improvement**, not just "tune the weights" in the abstract.

## Validation
✓ All 5 variants (full + 4 leave-one-out) evaluated identically via Phase 5.8's `evaluate_detector`. ✓ No retraining, no new model forward passes. ✓ Comparison table + figure generated. Stopping per Phase 6.2 scope.
