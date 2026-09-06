# Phase 5.2 — D1: Physics Residual Detector

Ground-truth-free model-side BDD: `s(oc) = ||r_P||^2 + ||r_Q||^2`, threshold
`tau` calibrated ONLY from the clean model's own residual distribution
(95th percentile, `alpha=0.05`). Reuses per-sample residuals already
computed by `pinn/evaluate.py:physics_residual_stats` during Phase 3/4 —
no recomputation, no PINN/federated code touched. `test_trigger_mask` used
only for evaluation scoring below, never inside the detector.

## Results

| Grid | tau | FP rate (clean model) | TPR (triggered, poisoned) | FPR (clean subset, poisoned) | Residual lift |
|---|---|---|---|---|---|
| IEEE14 | 0.005478 | 0.051 | **0.754** | 0.208 | +0.00533 |
| IEEE39 | 1.367621 | 0.051 | 0.146 | 0.085 | +0.10990 |
| IEEE118 | 0.533191 | 0.051 | 0.024 | 0.012 | -0.12514 |

Per-sample scores: `reports/phase5/{grid}_d1_scores.csv`. Figures: `visualizations/physbdd/d1_distribution_{grid}.png`, `d1_heatmap_{grid}.png`.

## Observations
- FP rate on the clean model sits at ~0.051 on all 3 grids, matching `alpha=0.05` by construction — the threshold calibration itself is correct.
- D1's detection strength tracks Phase 4's peak-ASR ordering exactly: IEEE14 (peak ASR 0.82) -> TPR 0.754; IEEE39 (0.44) -> TPR 0.146; IEEE118 (0.35) -> TPR 0.024. This is consistent with the Phase 4 finding that the backdoor's footprint on the *final* checkpoint is strongest where the attack itself was strongest before eroding.
- IEEE118's residual lift is slightly **negative** — the poisoned model isn't reliably distinguishable from clean by D1 alone on the final checkpoint. Expected, not a bug: Phase 4 documented this grid's attack as the most fully eroded by the final round.
- D1 alone is a weak detector on IEEE39/118's final checkpoints; D2-D4 (Phase 5.3-5.5) test whether perturbation stability, localized Kirchhoff violation, or a full trigger-region scan recover signal D1's aggregate score misses.

## Validation
✓ Threshold calibrated only from clean-model data. ✓ FP rate matches alpha (sanity check passed). ✓ CSV + heatmap + distribution figures generated per grid. Stopping per Phase 5.2 scope — D2 not implemented here.
