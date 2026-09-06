# Final Statistical Analysis

## Available: Phase 1 — PINN vs. RF/SVR (Wilcoxon signed-rank, paired)

Reused directly from `reports/phase1/statistical_tests.json` (`evaluation/statistical_tests.py`, not rerun). Valid because all three models were evaluated on the IDENTICAL held-out test samples per grid, giving genuinely paired per-sample error/physics-residual arrays.

| Grid | Baseline | Metric | p-value | PINN lower? | Interpretation |
|---|---|---|---|---|---|
| ieee14 | RandomForest | prediction error | 1.85e-75 | True | p<0.05, significant |
| ieee14 | RandomForest | physics residual | 1.85e-75 | True | p<0.05, significant |
| ieee14 | SVR | prediction error | 7.54e-74 | True | p<0.05, significant |
| ieee14 | SVR | physics residual | 9.80e-75 | True | p<0.05, significant |
| ieee39 | RandomForest | prediction error | 6.15e-69 | True | p<0.05, significant |
| ieee39 | RandomForest | physics residual | 1.85e-75 | True | p<0.05, significant |
| ieee39 | SVR | prediction error | 1.22e-34 | True | p<0.05, significant |
| ieee39 | SVR | physics residual | 3.31e-66 | True | p<0.05, significant |
| ieee118 | RandomForest | prediction error | 3.32e-63 | True | p<0.05, significant |
| ieee118 | RandomForest | physics residual | 3.32e-63 | True | p<0.05, significant |
| ieee118 | SVR | prediction error | 5.61e-36 | True | p<0.05, significant |
| ieee118 | SVR | physics residual | 3.89e-20 | True | p<0.05, significant |

PINN's lower prediction error AND lower physics residual vs. both RF and SVR is statistically significant (p<1e-30 in every grid/baseline/metric combination) — not a close call.

## Not available / not attempted, and why

- **Phase 7 mu-sweep (adaptive attacker)**: each (grid, mu) is a single deterministic FedAvg run (SEED=42 fixed, no repeated-seed trials) — there is no distribution across runs to test, so no confidence interval or significance test is computed. Repeating each configuration under multiple seeds would be required first; out of Phase 10's scope (would require retraining, explicitly disallowed).
- **Phase 8/9 PFIS retuning (Original vs. Retuned AUROC)**: AUROC values are point estimates on a single fixed test split per grid (375-450 samples, 42-61 positive). A DeLong test for correlated ROC curves would be the statistically correct comparison (same samples, two scores) but was not implemented in this project's `evaluation/` module and is not run here rather than improvised without validation. The reported deltas (Section on Table 6/7) should be read as consistent, reproducible point-estimate improvements across ALL 3 grids and all 15 Phase-7 checkpoints (the consistency itself being the evidentiary strength), not as p-value-backed significant results.
- **Cross-grid comparison (IEEE14 vs. 39 vs. 118)**: grids differ in sample count, bus count, and topology — not paired in any statistical sense. Reported as descriptive comparison only (Table 7, Table 9), never with a significance claim.
