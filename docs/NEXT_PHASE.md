# Next Phase — Phase 5: PhysBDD Detector

## Objective
Build the physics-residual model-integrity auditor (D1-D4) that detects the Phase 4 poisoned federated PINN, using only the model + governing equations (no ground-truth trigger info).

## Pre-step
Done — see `docs/Pending_Fixes_Report.md` (Phase 5.0). `DEFAULT_LAMBDA_BD` fixed, all checkpoints/datasets/reports verified, both validation gates re-confirmed (24/24, 29/29). One pre-existing gap left open (`reports/federated/ieee118_per_client_final_eval.json` missing, non-blocking, documented).

## Inputs
- Clean models: `federated/checkpoints/{grid}_global_final.pt`
- Poisoned models: `attacks/checkpoints/{grid}_poisoned_global_final.pt` (+ per-10-round checkpoints of both, for D4/trigger-recovery-over-time)
- Physics: `data/processed/{grid}/admittance.npz` (G, B)
- Test data: `data/processed/{grid}/splits/pinn.npz`
- Attack ground truth (for scoring detector accuracy only, NOT for the detector itself): `reports/phase4/{grid}_poisoned_predictions.npz` → `test_trigger_mask`; `attacks/threat_model.md` → trigger corridor/target bus per grid.
- Architecture: `pinn.pinn_model.GridTwinPINN`, config from `pinn.train_pinn.GRID_CONFIG`.

## Expected Outputs
- `physbdd/` module: `detector.py` (D1 residual anomaly), `strip.py` (D2), `kirchhoff_correlation.py` (D3), `trigger_recovery.py` (D4), `certificate.py` (decision logic).
- Per-grid: detection AUROC/PR, D4 recovered-trigger-region vs. true corridor (IoU), integrity certificate output.
- Classical BDD baseline (χ²/WLS) — **does not exist in repo yet**, must be built for the "PhysBDD vs classical BDD" comparison the handbook specifies.
- N-1 contingency false-positive audit — needs new data (pandapower contingency analysis on a clean model), not yet generated.
- Reports: `reports/phase5/`. Figures: `visualizations/physbdd/`.

## Dependencies / Order
1. Decide: evaluate PhysBDD against final-round poisoned checkpoint only, or also mid-training peak-ASR checkpoint (final-round has ~0 ASR on all grids per Phase 4 finding — may show little for D4 to recover if used alone).
2. Build classical BDD baseline before comparison figures (blocking dependency for Fig "PhysBDD vs classical BDD").
3. Generate N-1 contingency dataset before running the false-positive audit gate (mandatory per handbook §13.5).
4. Implement D1→D2→D3→D4→certificate in that order (each reuses the prior's residual computation).

## Constraints
- Detector must be ground-truth-free: do not let `physbdd/` code read `test_trigger_mask` or `threat_model.md` trigger params directly — only use them in a separate scoring/evaluation script to grade detector output.
- Reuse `pinn/physics_loss.py`'s `power_flow_pq` for residual computation — do not reimplement.
- Do not modify `pinn/`, `federated/`, or `attacks/` — Phase 5 is audit-only, read access to checkpoints.
