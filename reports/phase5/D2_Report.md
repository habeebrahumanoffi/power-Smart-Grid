# Phase 5.3 — D2: Physics-STRIP

Perturbation-stability detector (Ch. 9.2): each test operating condition is
perturbed 16x with small Gaussian noise (`s=0.01`, standardized-input
units); the D1 residual score's VARIANCE across perturbations is the
signal. Builds on D1's residual computation (not modified). `test_trigger_mask`
used only for evaluation scoring.

## Results

| Grid | tau (95th pct, clean) | TPR (triggered) | FPR (clean subset) | Variance lift |
|---|---|---|---|---|
| IEEE14 | 2.414e-07 | 0.492 | 0.162 | +1.102e-07 |
| IEEE39 | 8.102e-03 | 0.208 | 0.139 | +1.753e-03 |
| IEEE118 | 8.399e-05 | 0.190 | 0.123 | +1.479e-05 |

Per-sample scores: `reports/phase5/{grid}_d2_scores.csv`. Figures: `visualizations/physbdd/d2_strip_{grid}.png`.

## Observations
- **D2 recovers signal on IEEE118 that D1 missed**: D1's residual lift there was slightly *negative* (`D1_Report.md`), but D2's variance lift is clearly positive (+1.48e-5, TPR 0.190 vs FPR 0.123) — perturbation instability near the (still partially present) trigger boundary survives even where the raw aggregate residual does not. This is the intended complementary role of D2 relative to D1.
- IEEE14 remains the strongest signal (TPR 0.492), consistent with D1 and Phase 4's peak-ASR ordering, though D2's TPR is lower than D1's there (0.492 vs 0.754) — D1 is the stronger single detector on IEEE14 specifically.
- FPR on the clean subset (0.12-0.16) is higher than D1's calibrated 0.05 target in all three cases — STRIP variance is a noisier signal than the raw residual, consistent with it being a second-order (variance-of-residual) statistic computed from only 16 perturbations.

## Validation
✓ Reuses D1's residual computation, does not modify D1. ✓ Threshold calibrated from clean model only. ✓ CSV + distribution/stability figures generated per grid. Stopping per Phase 5.3 scope — D3 not implemented here.
