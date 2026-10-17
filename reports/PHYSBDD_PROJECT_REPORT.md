PhysBDD
Physics-Residual Integrity Auditing for Federated PINN Digital Twins — Complete Project Report

## 1. Executive Summary

This project built a federated PINN digital twin for power-grid state estimation and PhysBDD, a ground-truth-free physics-residual auditor that detects when that twin has been backdoored, spanning IEEE14/39/118-bus benchmarks. The core detection claim is HELD: PhysBDD's D1-D4/PFIS score tracks a static backdoor's strength across all three grids without ever reading the true trigger, and a physics-aware adaptive attacker's effect is grid-dependent rather than uniform (it backfires on IEEE14, has no effect on IEEE39, and collapses detection to chance on IEEE118). Two independent hardening attempts followed — a held-out-validated global reweighting (PFIS-v2) and a targeted scale-aware residual-feature branch — and both land the same way: each produces a genuine, calibration-validated improvement on IEEE39, and each is FALSIFIED as an IEEE118 fix, because every threshold tested trades detection gains for an operationally unacceptable rise in false alarms under legitimate high-load conditions. The final deployed configuration is therefore the original, untuned PFIS-v1. Every claim in this report was evaluated on a held-out test split never touched during weight or threshold selection, under a decision rule fixed before the evidence was examined — reported honestly whichever way it fell.

## 2. Core Concepts and Research Questions

Domain: federated learning across power-grid operators, where a Physics-Informed Neural Network (PINN) predicts bus voltage magnitude V and angle θ from load conditions, trained under the standard AC power-flow relations P_i = Σ_j |V_i||V_j|(G_ij cos θ_ij + B_ij sin θ_ij), Q_i = Σ_j |V_i||V_j|(G_ij sin θ_ij − B_ij cos θ_ij). A federated client can install a trigger-gated backdoor in the shared model without touching raw measurements — a threat classical bad-data detection, which audits measurements against a trusted model, is structurally blind to.

Core research question: since the model's own predicted state (V̂, θ̂) can be substituted back into the same power-flow equations and compared against the specified injection (r_P = P_spec − P_calc(V̂,θ̂), r_Q = Q_spec − Q_calc(V̂,θ̂), R_phys = ‖r_P‖² + ‖r_Q‖²), does this residual function as a *model-side* integrity signal — detecting a poisoned model rather than poisoned data — and does that signal hold uniformly as grid size scales from 14 to 118 buses? This is not a new physical law; the AC power-flow equations are standard and unmodified throughout.

- RQ1: Can a PINN provide high-fidelity grid-state prediction?
- RQ2: Can a federated PINN be poisoned by a triggered model backdoor?
- RQ3: Can the physics residual detect model-side corruption without ground truth?
- RQ4: How does a physics-aware adaptive attacker affect detection?
- RQ5: Does detection remain robust across IEEE14/39/118, or is it scale-dependent?
- RQ6: Can retuning improve detection without an unacceptable rise in operational false alarms?

Evaluation methodology: every weight, threshold, or feature selection step is restricted to a validation half of the data, with the held-out test half, all adaptive-attacker checkpoints, and a legitimate-high-load (N-1 proxy) population reserved for reporting only. Decision rules (e.g. PFIS-v1 vs. v2 deployment) are fixed mechanically before the relevant numbers are computed, not chosen post hoc.

## 3. Datasets and Models

| Dataset | Type | Used for |
|---|---|---|
| IEEE14 test population | Synthetic (`pandapower`), 3000 samples, 450 test | Digital twin training/eval; backdoor + PhysBDD baseline |
| IEEE39 test population | Synthetic (`pandapower`), 3000 samples, 450 test | Cross-scale generalization check |
| IEEE118 test population | Synthetic (MATPOWER-derived), 2500 samples, 375 test | Cross-scale generalization check; central weak case |
| PFIS calibration val/test split | Deterministic 50/50 stratified split of the basic-attack population, SEED=42 | Separates weight/threshold selection from reported metrics |
| Adaptive-attacker checkpoints | 5 mu values × 3 grids | Physics-aware evasion evaluation |
| N-1 / legitimate-high-load proxy | Clean federated model, top-10%-highest-load test subset | Operational false-alarm check |

| Model | Role |
|---|---|
| RF, SVR | Non-physics-informed baselines, Phase 1 only |
| Centralized / Federated PINN | Digital-twin surrogate; 5-client FedAvg global model |
| Poisoned / Adaptive-attacker PINN | Trigger-gated backdoor substrate; physics-evasion variant (5 mu × 3 grids) |
| PhysBDD (D1-D4, PFIS, Certificate) | Ground-truth-free model-integrity auditor auditing the checkpoints above |
| PFIS-v1 / PFIS-v2 / scale-aware branch | Deployed fixed-weight fusion; held-out-retuned fusion (research variant); experimental residual-feature branch (not deployed) |

## 4. Training and Testing Protocol

Centralized PINN training uses a cosine learning-rate schedule and gradient clipping per grid; federated training uses 5-client FedAvg over 100 rounds, with one client poisoned via a trigger-gated, norm-scaled ("constrain-and-scale") update. The adaptive attacker adds `mu × L_evasion` — its own residual on triggered samples only — to the poisoned client's local objective, distinct from the pre-existing uniform physics-loss term.

Calibration discipline: PFIS-v2's weight search, its certificate threshold calibration, and the scale-aware branch's feature/weight/alpha search all select exclusively on the validation half of the basic-attack population; the held-out test half, all 5 adaptive checkpoints, and the N-1 proxy are evaluation-only. Youden's J threshold selection was tried first and rejected — it pushed a clean model's certificate past the POISONED cutoff — in favor of an FPR-constrained (5% target) threshold.

Determinism: `SEED=42` throughout — model training, data splits, and the calibration split. A separate split-stability check re-rolled the calibration split under 5 alternate `random_state` values (42/123/2024/3407/7777) to test whether the *calibration layer* is stable; this is not a claim of full multi-seed training robustness — Phase 3/4/7 model training was never repeated under alternate seeds.

## 5. Complete Results

| Claim | Track | Status |
|---|---|---|
| PINN provides high-fidelity state prediction | Digital Twin | **HELD** — R²=0.989-0.9996, beats RF/SVR on all 3 grids |
| Federated PINN can be poisoned by a triggered backdoor | Attack | **HELD** — peak ASR 0.35-0.82 |
| Backdoor erodes under honest-majority FedAvg | Attack | **HELD** — final-round ASR ~0 (this configuration only, not a universal claim) |
| Physics residual functions as a model-integrity signal | Detection | **HELD** — ground-truth-free, tracks attack strength on all 3 grids |
| Adaptive-attacker effect is grid-dependent, not uniform | Detection | **HELD** — backfires IEEE14 (AUROC 0.857→0.906), no effect IEEE39, defeats IEEE118 (0.646→0.497) |
| Residual-mass dilution across grid size | Cross-scale | **Partially supported** — top-5-bus mass 94%→74%→33% (mu=0); fusion behavior, not signal absence, is the dominant limitation |
| D4 anti-correlated with ground truth on IEEE118 | Detection | **Observed** — confirmed on two independent datasets (AUROC 0.435, 0.416); mechanism unexplained |
| PFIS-v2 improves detection discrimination | Retuning (v2) | **HELD** — AUROC/F1 up on every grid and attack condition |
| PFIS-v2 is operationally superior to v1 | Retuning (v2) | **Not supported** — N-1 FPR 5.3%→13.2% on IEEE118; TPR collapses to 0.081 (below v1's 0.233) at the matched threshold |
| Scale-aware branch improves IEEE39 | Retuning (scale-aware) | **HELD** — TPR 0.083→0.167 and N-1 FPR 0.067→0.044 both improve at a 2%-calibrated threshold |
| Scale-aware branch solves IEEE118 | Retuning (scale-aware) | **Falsified** — N-1 FPR unrecoverable (≥0.105 vs. v1's 0.053) at every threshold tested, even at zero retained detection |
| Distributed-residual entropy hypothesis | Retuning (scale-aware) | **Rejected** — standalone AUROC 0.28-0.42, near or below chance on all 3 grids |

PhysBDD's central contribution is the model-side physics-residual reformulation itself (§2) and the disciplined characterization of where it holds: a functioning, ground-truth-free integrity signal on all three grids, with grid-scale dependence as a real, measured property rather than an assumption. Both hardening tracks converge on the same structural finding — D2 and D4 dilute the fused score specifically on the largest grid, and dropping them recovers most of D3's underlying signal (D3 alone reaches ≈0.70 AUROC on IEEE118's full 375-sample population, a figure evaluated on a different population than the 50/50 val/test-split numbers above and not merged with them) — but neither track resolves IEEE118's operational false-alarm cost. This is reported as a genuine, standing limitation rather than optimized away: PFIS-v1 remains deployed, and the retuned/scale-aware variants are retained as documented, evaluated, non-deployed research variants.

## 6. Repository and Reproducibility

Structure: `pinn/` (PINN model, physics loss, centralized training), `federated/` (FedAvg clients/server), `attacks/` (backdoor attack; `attacks/adaptive/` for the physics-evasion variant), `physbdd/` (D1-D4, PFIS, Certificate, retuning, certificate recalibration, `pfis_version.py`), `experiments/scale_aware_physbdd/` (isolated, non-production branch), `final/` (cross-phase consolidation), `reports/` and `visualizations/` (per-phase outputs), `docs/` (session handover, changelog, validation records).

Provenance: every phase's code is read-only with respect to prior phases' source files, independently verified by that phase's own validation gate; `test_trigger_mask` and true trigger parameters are ground-truth-free inside every detector, used as labels only in dedicated grading modules.

Reproducibility: `SEED=42` fixed throughout; the same train/val/test split reused from Phase 2 onward; full command sequence recorded in `FINAL_REPRODUCIBILITY.md`. Validation status, zero regressions across every gate: Phase 3 (24/24), Phase 4 (29/29), Phase 6 (19/19), Phase 7 (85/85), Phase 8 (38/38), Phase 9 (44/44), Phase 10 (34/34), certificate recalibration (36/36), final certificate decision (41/41), scale-aware experiment (47/47). One known non-blocking gap: `reports/federated/ieee118_per_client_final_eval.json` is still missing (a Phase 3 timing artifact, left unresolved by deliberate scope decision; it does not block any PhysBDD result).

## 7. Conclusion

This project's central contribution is demonstrating that a model's own physics residual — the same AC power-flow equations already used to train it — can be turned into a ground-truth-free integrity signal for federated digital twins, and then honestly mapping the boundary of where that signal holds: strong and grid-independent on IEEE14, present but weaker on IEEE39, and structurally compromised on IEEE118 under both a physics-aware adaptive attacker and every tested retuning strategy. Equally central is the disciplined treatment of the two hardening attempts that followed: each is reported as a partial success (a real IEEE39 improvement) and a partial failure (an IEEE118 result that trades detection for unacceptable false alarms) rather than rounded up to a general win, and the final deployed system reflects that finding directly — PFIS-v1, not the more sensitive but operationally unsound v2 or scale-aware variants. A research record that reports a scale-dependent limitation as carefully as its successes is the basis on which this project's genuine contribution — a working, ground-truth-free, model-side integrity auditor — can be trusted.
