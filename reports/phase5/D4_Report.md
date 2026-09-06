# Phase 5.5 — D4: Trigger Recovery

Pre-deployment scan recovering the trigger region from the model + governing
equations alone (Ch. 9.4/13.3). **Fully ground-truth-free**: candidate
dimensions are D3's top-5 by ground-truth-free gradient attribution (itself
built on D1's flags); the scan then sweeps a load-scale factor (0.7x-1.8x)
over only those candidate dimensions and flags scan points whose (P,Q)
response deviates from the near-baseline linear trend. `test_trigger_mask`
/ `attacks/attack_config.py`'s true corridor are read only at the very end,
to compute IoU — never inside the scan or the flagging rule.

## Results

| Grid | Recovered dims | True dims | Dimension IoU | Recovered scale range |
|---|---|---|---|---|
| IEEE14 | [0, 1, 2, 5, 9] | [0, 1, 2] | **0.600** | [1.0, 1.8] |
| IEEE39 | [2, 4, 8, 10, 20] | [0, 1, 2, 3, 4] | 0.250 | [1.1, 1.8] |
| IEEE118 | [45, 50, 64, 71, 96] | [0, ..., 9] | 0.000 | [1.0, 1.8] |

Scan data: `reports/phase5/{grid}_d4_scan.csv`. Figures: `visualizations/physbdd/d4_scan_{grid}.png`, `d4_localization_{grid}.png`.

## Observations
- IEEE14: 3 of 3 true corridor dimensions are recovered (dims 0,1,2 present in the top-5), plus 2 false positives (5, 9) — IoU 0.6 is a strong, useful result for a fully unsupervised scan chained through D1->D3->D4.
- IEEE39: partial overlap (dims 2, 4 correct out of 5 true), IoU 0.25.
- IEEE118: zero overlap — D4 inherits D3's near-zero localization signal there (Ch. "garbage in, garbage out": D4's candidate-dimension selection is only as good as D3's attribution ranking that feeds it).
- Recovered scale range consistently starts near 1.0-1.1x and extends to the top of the sweep (1.8x) on all three grids — the scan does detect *some* elevated-load-sensitivity region even on IEEE118, just not localized to the correct dimensions.
- This closes the same pattern seen across D1-D4: recovery quality is a direct, honest function of how much backdoor signal survived Phase 4's erosion by the final round, not of anything D4 does differently per grid.

## Validation
✓ No component of the detector (candidate-dimension choice, scan, or flagging threshold) reads `test_trigger_mask` or the true corridor. ✓ IoU computed only as a post-hoc evaluation metric. ✓ CSV + scan-curve + localization figures generated per grid. Stopping per Phase 5.5 scope — PFIS not implemented here.
