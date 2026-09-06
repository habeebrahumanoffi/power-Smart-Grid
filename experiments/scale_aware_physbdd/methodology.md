# Methodology

## Data sources (all already-cached, no model forward passes)
- Basic attack: `reports/phase4/{grid}_poisoned_predictions.npz` (`r_p`, `r_q`, `physics_residual_per_sample`, `test_trigger_mask`).
- Adaptive attack: `reports/phase7/{grid}_mu_{mu}_predictions.npz`, same fields, all 5 mu.
- N-1/legitimate-stress proxy: `reports/federated/{grid}_federated_predictions.npz` (clean model, no trigger), intersected with Phase 6.1's top-10%-highest-load index (`data/processed/{grid}/splits/pinn.npz:X_test`).

## Reused, unmodified detectors
- D1 = `physics_residual_per_sample` (confirmed in `pinn/evaluate.py:physics_residual_stats` to already be the FULL-grid residual sum, not top-K — so it already tests the "global aggregation" idea).
- D3 = `attacks.adaptive.adaptive_evaluation._d3_per_sample` (existing top-5-bus aggregation, reused verbatim).
- D4 = `physbdd.pfis.d4_per_sample_score` (data-only, model-independent, reused verbatim).

## New statistics (this experiment only)
- `q90`: 90th percentile of per-bus `(r_p**2 + r_q**2)`.
- `entropy`: Shannon entropy of the per-bus residual distribution, normalized by `log(n_bus)` to `[0,1]` for cross-grid comparability.
- `D3_scalenorm(alpha)`: `D3_raw / n_bus**alpha`, alpha selected on validation only from `{0, 0.25, 0.5, 0.75, 1.0}`.

## Normalization convention
Same as `physbdd/pfis.py`: each raw score divided by a 95th-percentile clean-validation scale, then squashed via `s/(1+s)`. Scales fit ONLY on each grid's own basic-attack validation negatives (`fit_scales`).

## Calibration discipline (identical to `physbdd/phase8_retune.py` / `certrecal_calibration.py`)
- Val/test split: `sklearn.train_test_split`, 50/50, stratified on `triggered`, `random_state=42` — same convention, fresh split (independent of Phase 5's CSV-based split, but same method).
- All weight/alpha search (`val_only_auroc`) reads ONLY the validation indices.
- Threshold (`fpr_tau`) fit on validation negatives only, at a target FPR.
- Test split, all 5 adaptive checkpoints, and the N-1 proxy are evaluation-only — never touched during selection.

## Experiment steps
- **A**: baseline — reused directly from `reports/certificate_recalibration/` (not recomputed).
- **B**: `combo(D1, q90, D3)` weights searched on a coarse simplex (step 0.2), validation macro AUROC.
- **C**: entropy tested standalone, then as a small (0.1-0.3) add-on weight to B's best combo.
- **D**: `D3_scalenorm(alpha)` alone, alpha searched on validation.
- **E**: D4's per-grid validation AUROC checked directly (not assumed); only included in the combined candidate where its own validation AUROC exceeds 0.55.
- **F**: combined candidate using whichever of B/C won on validation, plus D4 where step E justifies it, plus best_alpha from D.
- **Threshold sweep** (`threshold_check.py`): for the Step-F candidate, sweep the validation target-FPR calibration point per grid and check whether N-1 FPR can be brought to/below v1's reference at any point without TPR collapsing below v1's own baseline.
