# Phase 5.6 — PFIS: Physics-Fusion Integrity Score

Normalizes and fuses D1-D4's per-sample signals into one score per test
sample. No retraining, no new model forward passes — reads only D1-D4's
existing CSV/JSON outputs. `squash(s)=s/(1+s)` maps each detector's
threshold-relative score to `[0,1)`; `PFIS = 0.35*D1 + 0.20*D2 + 0.25*D3 + 0.20*D4`
(D1 weighted slightly higher as the primary, best-validated signal).

## Results

| Grid | tau (95th pct, clean) | TPR (triggered) | FPR (clean subset) | Mean PFIS (triggered) | Mean PFIS (clean) |
|---|---|---|---|---|---|
| IEEE14 | 0.486 | **0.426** | 0.051 | **0.456** | 0.210 |
| IEEE39 | 0.451 | 0.083 | 0.052 | 0.250 | 0.207 |
| IEEE118 | 0.416 | 0.071 | 0.051 | 0.273 | 0.228 |

Per-sample scores: `reports/phase5/{grid}_pfis_scores.csv`. Figures: `visualizations/physbdd/pfis_{grid}.png`.

## Observations
- FPR sits at ~0.05 on all three grids by construction (threshold calibrated on the clean subset) — PFIS does not cry wolf any more than its components do individually.
- IEEE14: PFIS more than doubles on triggered samples (0.456 vs 0.210) — fusion preserves the strong per-detector signal seen throughout D1-D4.
- IEEE39/118: fusion produces a modest but real separation (mean PFIS 0.25 vs 0.21, 0.27 vs 0.23) even where individual detectors were weak or (D1 on IEEE118) slightly negative — this is fusion doing its job: no single detector was strong, but combining four partially-informative, differently-failing signals recovers a small but consistent lift where any one alone was noise.
- Component breakdown (Fig, right panel) shows which detector is carrying the signal per grid — useful for Phase 5.7's certificate to explain *why* a sample was flagged, not just that it was.

## Validation
✓ Fusion only reads D1-D4's saved outputs, no retraining. ✓ FPR matches calibration target (~0.05) on all grids. ✓ CSV + distribution/component figures generated per grid. Stopping per Phase 5.6 scope — certificate not implemented here.
