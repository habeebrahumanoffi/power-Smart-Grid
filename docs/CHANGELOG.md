# Changelog

## Phase 5.0 — Pending Fixes (no PhysBDD code)
- Fixed: `attacks/attack_config.py` `DEFAULT_LAMBDA_BD["ieee14"]` 2.0→30.0 (was stale vs. saved Phase 4 artifacts).
- Verified: 33/33 Phase 4 checkpoints (load + arch match + exact prediction match, max diff 0.0), 42/42 dataset paths, all report paths (1 pre-existing non-blocking gap found: `reports/federated/ieee118_per_client_final_eval.json`).
- Re-ran both validation gates against existing artifacts: 24/24 (Phase 3), 29/29 (Phase 4) — no regressions.
- Output: `docs/Pending_Fixes_Report.md`.

## Phase 4 — Backdoor Attack
- Added: `attacks/{threat_model.md, attack_config.py, backdoor_attack.py, attack_pipeline.py, attack_evaluation.py, visualization.py, validation_gate.py, report.py, run_phase4_pipeline.py}`, `attacks/checkpoints/`.
- Reused unmodified: `federated/*`, `pinn/*`.
- Fixed: trigger calibration (relative not absolute threshold), `evaluation.py`→`attack_evaluation.py` namespace collision, target-bus baseline confound (added ASR-lift metric).
- Result: attack installs mid-training (peak ASR 0.35-0.82) but erodes to ~0 by final round on all 3 grids under FedAvg + 4 honest clients. 29/29 gates pass.
- Known issue: `DEFAULT_LAMBDA_BD["ieee14"]=2.0` in code is stale; actual final run used `30.0` override. Fix before rerun.

## Phase 3 — Federated Learning
- Added: `federated/{clients,server,communication,training,evaluation,visualization}/`, `federated/checkpoints/`.
- Reused unmodified: `pinn/*`.
- Fixed: E=5 local epochs insufficient for ieee39/118 convergence under FedAvg (R² collapsed to 0.16 in one bad config) — raised to E=15 for those grids.
- Result: federated R² within ~0.01-0.02 of centralized on all 3 grids. 24/24 gates pass.

## Phase 2 — Centralized PINN Hardening
- Extended: `data/generate_datasets.py` (added bus injection/branch flow outputs), added `data/validate_powerflow.py`.
- Modified: `pinn/train_pinn.py` (cosine LR scheduler, grad clipping), `pinn/pinn_model.py` config tuning.
- Fixed: shunt reactive power double-counting in validation (V² scaling, `res_bus.q_mvar` excludes shunts), IEEE118 1-indexed `net.bus.index` bug.
- Result: PINN R² improved across all grids (e.g. ieee118 0.983→0.989).

## Phase 1 — Baseline Comparison
- Added: `baseline_models/{random_forest.py, svm.py, evaluation.py, comparison.py}`, `pinn/{pinn_model.py, physics_loss.py, train_pinn.py, evaluate.py, visualization.py}`, `preprocessing/*`, `evaluation/{metrics.py, comparison.py, statistical_tests.py, final_results.py}`, `data/generate_datasets.py`.
- Dataset: IEEE14/39 via pandapower built-ins; IEEE118 from user-provided MATPOWER CSVs (`data/raw/ieee118/`) via `pandapower.converter.pypower.from_ppc`.
- Result: PINN selected over RF/SVR (best R² + physics consistency). Statistically significant (Wilcoxon) on all grids.
