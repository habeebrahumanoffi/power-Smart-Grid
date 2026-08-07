# Project
- **PhysBDD** — Physics-Residual Integrity Auditing for Federated Physics-Informed Digital Twins in Smart Power Grids.
- Objective: characterize a training-time/federated backdoor on a PINN grid digital twin, then build PhysBDD (physics-residual detector) to catch it.
- Current phase: **Phase 4 done. Phase 5.0 (pending-fixes pass) done. Phase 5 (PhysBDD) not started.**

# Completed
**Phase 1** — RF vs SVR vs PINN on IEEE14/39/118 (pandapower-generated OCs). PINN selected. Code: `baseline_models/`, `pinn/`, `evaluation/`. Report: `reports/phase1/`.

**Phase 2** — Hardened centralized PINN: added bus-injection/branch-flow outputs (`data/generate_datasets.py` → `physics_outputs.npz`), independent power-flow validation gate (`data/validate_powerflow.py`), cosine LR scheduler + grad clipping in `pinn/train_pinn.py` (`GRID_CONFIG` per grid: ieee14/39 width128/depth4, ieee118 width224/depth5/λ_phys2.0). Report: `reports/phase2/`.

**Phase 3** — Federated PINN, FedAvg, 5 IID clients, reuses Phase 2 arch unchanged. Code: `federated/{clients,server,communication,training,evaluation,visualization}/`. `FED_CONFIG` in `federated/training/federated_trainer.py`: ieee14 R=100/E=5, ieee39/118 R=100/E=15 (E=5 was insufficient for ieee39, caused bad convergence). 24/24 gates passed. Report: `reports/phase3/`, raw per-grid artifacts in `reports/federated/`, checkpoints in `federated/checkpoints/`.

**Phase 4** — Backdoor attack on 1-of-5 clients (`attacks/`). Trigger-gated poisoning (clean loss + λ_bd·backdoor loss, Ch.8.7-style) + "constrain-and-scale" update boosting (`attacks/backdoor_attack.py`). Threat model: `attacks/threat_model.md`. 29/29 gates passed. Report: `reports/phase4/PHASE4_REPORT.md`, checkpoints in `attacks/checkpoints/`.

**Phase 5.0** — Pending-fixes pass (no PhysBDD code). Fixed `DEFAULT_LAMBDA_BD["ieee14"]` (2.0→30.0, was stale vs. saved artifacts). Verified: 33/33 Phase 4 checkpoints load + match saved predictions exactly (max diff 0.0); 42/42 dataset paths; all report paths except one pre-existing gap (see Current State). Both validation gates re-confirmed (24/24, 29/29), no regressions. Report: `docs/Pending_Fixes_Report.md`.

# Results
- Phase 1: PINN R²: ieee14=0.9996, ieee39=0.994, ieee118=0.989 (see `reports/phase1/comparison_table.csv` for RF/SVR too).
- Phase 3: Federated R² close to centralized (ieee14 0.9935/0.9996, ieee39 0.9892/0.9942, ieee118 0.9682/0.9886) — all flagged `comparable_to_centralized=True`.
- Phase 4: trigger rate ~10-14%/grid. Peak validation ASR mid-training: ieee14=0.82, ieee39=0.44, ieee118=0.35. **Final-round ASR ≈ 0 on all 3 grids** — backdoor erodes under FedAvg once target is genuinely physics-inconsistent (4 honest clients + LR annealing heal it). Poisoned models still show measurable physics-residual/accuracy footprint vs. clean baseline (KS-distinguishable on ieee14/118).

**Bugs found & fixed (do not reintroduce):**
1. Trigger must be relative to each load's OWN baseline (`x_scaler.mean_`), not system mean — absolute MW comparison broke (100% trigger rate) since loads differ 10x in size.
2. `attacks/evaluation.py` shadowed top-level `evaluation/` package (namespace-package collision when run as `__main__`, since Python adds the script's dir to `sys.path`) → renamed to `attacks/attack_evaluation.py`.
3. Raw ASR is misleading — must compare against honest-model baseline ASR on same trigger (a target bus already "safe" under honest predictions gives free high ASR). Use `attack_success_rate_lift`.
4. IEEE118's `net.bus.index` is 1-indexed (from_ppc preserves MATPOWER `bus_i`), not 0-based positional — any bus-number indexing must map through `net.bus.index` positions.
5. `res_bus.q_mvar` excludes fixed shunts (tracked in `res_shunt`, scales with V²) — must add back for physics validation.

# Current State
- Pipelines all runnable end-to-end: `pinn/train_pinn.py`, `federated/run_phase3_pipeline.py`, `attacks/run_phase4_pipeline.py`.
- Datasets: `data/processed/{ieee14,ieee39,ieee118}/` — `operating_conditions*.csv`, `admittance.npz` (G,B), `physics_outputs.npz`, `splits/pinn.npz` (SEED=42 train/val/test, reused unchanged by Phases 2-4).
- Models available: centralized PINN (`reports/pinn/*_pinn_weights.pt`), federated clean (`federated/checkpoints/*_global_final.pt`), federated poisoned (`attacks/checkpoints/*_poisoned_global_final.pt`), per-round checkpoints every 10 rounds for both.
- `DEFAULT_LAMBDA_BD["ieee14"]` fixed to `30.0` (2026-08, Phase 5.0) — `run_attack('ieee14')` with no override now matches `reports/phase4/`.
- **Known gap (non-blocking)**: `reports/federated/ieee118_per_client_final_eval.json` missing (Phase 3 timing issue — that background run started before per-client-eval code existed). Needs a ~29-min IEEE118 federated retrain to fill; not required for Phase 5.
- No classical BDD (χ²/WLS) baseline implemented yet — needed for Phase 5's "PhysBDD vs classical BDD" comparison per the research handbook.

# Next Phase
**Phase 5 — PhysBDD detector** (per `physbdd_grid_backdoor_implementation_guide.md` / earlier handbook draft, D1-D4):
- D1 residual anomaly, D2 physics-STRIP, D3 Kirchhoff-balance + gradient correlation, D4 trigger-recovery scan, integrity certificate.
- Inputs: `federated/checkpoints/*_global_final.pt` (clean), `attacks/checkpoints/*_poisoned_global_final.pt` (poisoned), `data/processed/*/admittance.npz`, `reports/phase4/*_poisoned_predictions.npz` (has `test_trigger_mask` — PhysBDD itself must NOT use this, ground-truth-free only).
- Outputs: per-grid ROC/PR curves, D4 recovered-trigger-region vs true corridor (IoU), classical-BDD-vs-PhysBDD comparison, N-1 false-positive audit (needs new contingency data — not yet generated).
- Given Phase 4's erosion finding: PhysBDD should be evaluated against BOTH the final-round poisoned checkpoint (weak/no persistent trigger) AND a mid-training peak-ASR checkpoint if one gets saved — final-round alone may show little to detect.

# Constraints
- Do NOT modify `pinn/`, `federated/{clients,server,communication,training}/`, `preprocessing/`, or `data/generate_datasets.py`'s sampling logic — Phases 3/4 reuse these unmodified by design.
- SEED=42 everywhere; same `pinn.npz` split reused by Phases 2-4 for apples-to-apples comparison.
- G,B from `admittance.npz` is the single source of truth for physics residual across all phases.
- Never name a file `evaluation.py` inside a subpackage (collides with top-level `evaluation/`).

# Resume Instructions
1. Read this file only — do not re-scan the whole project.
2. Pending-fixes pass already done (Phase 5.0) — no setup needed, go straight to Phase 5.
3. Confirm Phase 5 scope with user: full D1-D4 + classical BDD baseline, or subset first.
4. If classical BDD needed: implement WLS+χ² state estimation baseline (not yet in repo) before comparison figures.
5. Build `physbdd/` (currently empty stub folder) mirroring the `attacks/`/`federated/` pattern: core module + evaluation + visualization + validation_gate + report, output to `reports/phase5/` and `visualizations/physbdd/`.
6. See `docs/NEXT_PHASE.md` for detailed inputs/outputs/dependencies.
