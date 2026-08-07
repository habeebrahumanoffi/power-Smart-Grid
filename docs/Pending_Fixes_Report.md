# Phase 5.0 — Pending Fixes Report

Scope: fix known pending issues from `SESSION_HANDOVER.md` before Phase 5 (PhysBDD). No PhysBDD code implemented.

## 1. DEFAULT_LAMBDA_BD fix
`attacks/attack_config.py`: `DEFAULT_LAMBDA_BD["ieee14"]` was `2.0` (stale — left over from before the target-bus correction), while `reports/phase4/ieee14_attack_metrics.json` was generated with an explicit `lambda_bd=30.0` override.
- **Fixed**: `2.0 → 30.0`. Comment block rewritten to explain why (harder target_bus=7 requires stronger backdoor weight than the original easier target).
- **Verified**: `AttackConfig(grid='ieee14').lambda_bd == 30.0` (no override needed now).

## 2. Phase 4 checkpoint verification
All 33 poisoned checkpoints (11 rounds × 3 grids: `round000`...`round090`, `global_final`) exist under `attacks/checkpoints/` and load into `GridTwinPINN` with the architecture from `pinn.train_pinn.GRID_CONFIG` without error. **0 issues.**

Additionally cross-checked (not in original task list, done for confidence):
- Each grid's `*_poisoned_global_final.pt` re-run through inference reproduces `reports/phase4/{grid}_poisoned_predictions.npz` exactly (max diff = 0.00e+00).
- Each grid's saved `attack_metrics.json["attack_config"]["lambda_bd"]` and `["target_bus"]` now match `AttackConfig`'s defaults post-fix (previously ieee14 would have mismatched pre-fix). **0 issues after fix.**

## 3. Dataset path verification
Checked 42 paths across `data/processed/{ieee14,ieee39,ieee118}/` (raw/clean/features CSVs, `admittance.npz`, `physics_outputs.npz`, `metadata.json`, `feature_columns.json`, `splits/{pinn,classical}.npz` + scalers) and `data/raw/ieee118/{bus,branch,generator}.csv`. All exist, none empty. **0 issues.**

## 4. Report path verification
Checked all Phase 1-4 report artifacts (`reports/{baseline,pinn,phase1,phase2,phase3,federated,phase4}/...`) for existence + valid JSON/CSV parsing.

**1 issue found (pre-existing, already documented — not fixed here):**
- `reports/federated/ieee118_per_client_final_eval.json` — missing. Root cause (from Phase 3): that background training run started before per-client-eval code was added to `federated/training/federated_trainer.py`. Fixing requires a ~29-min IEEE118 federated retrain. Low priority — does not block Phase 5 (PhysBDD only needs the global model checkpoints and residuals, not per-client comparisons). Left as-is per task scope ("verify", not "regenerate").

## 5. Validation gates
Re-ran both gates against existing artifacts (no retraining):
- `federated/validation_gate.py` → **24/24 PASS**
- `attacks/validation_gate.py` → **29/29 PASS**

No regressions from the lambda_bd fix (fix only changed the default used for *future* runs; existing artifacts were already generated with 30.0).

## Summary
| Task | Result |
|---|---|
| Fix DEFAULT_LAMBDA_BD | Fixed, verified |
| Verify Phase 4 checkpoints | 33/33 OK |
| Verify dataset paths | 42/42 OK |
| Verify report paths | 1 pre-existing gap (documented, not blocking) |
| Run validation | 24/24 + 29/29 PASS |

**Status: clear to proceed to Phase 5.** No PhysBDD implementation performed, per scope.
