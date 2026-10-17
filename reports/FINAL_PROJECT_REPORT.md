Federated PINN Smart-Grid Digital Twin
Physics-Residual Integrity Detection and Cross-Scale Security Evaluation — Complete Project Report

## 1. Executive Summary

The project built a federated PINN digital twin for power-grid state estimation (IEEE14/39/118) and PhysBDD, a physics-residual auditor that flags model-side backdoors without access to the true trigger. A trigger-gated backdoor installs mid-training (peak ASR 0.35–0.82) and erodes to near-zero by the final round under the tested honest-majority FedAvg setup. PhysBDD's fused score (D1–D4/PFIS) tracks this attack across all three grids, but detection strength is grid-dependent: strong on IEEE14, weak on IEEE39, weakest on IEEE118. A physics-aware adaptive attacker sharpens this split — it backfires on IEEE14 (detection improves), has little effect on IEEE39, and drives IEEE118's AUROC to chance (0.646→0.497).

Two retuning attempts followed. A held-out-validated global reweighting (PFIS-v2) raises AUROC/F1 on every grid but roughly doubles the false-positive rate under legitimate high-load conditions (N-1 proxy), worst on IEEE118 (5.3%→13.2%); a threshold sweep shows this is not fixable by recalibration — matching v1's false-positive rate collapses v2's detection below v1's own baseline. A second, scale-aware residual-feature branch (quantile and entropy statistics, grid-size normalization) produces a genuine, calibration-validated improvement on IEEE39 and fails the same operational test on IEEE118: even at zero retained detection, its false-positive rate stays double v1's.

Deployed configuration: PFIS-v1, unchanged, selected by a decision rule fixed before either retuning result was reviewed. Central limitation: IEEE118 remains under-defended against an adaptive attacker under every tested fix. All results below are traced to validated project artifacts; negative results are reported, not filtered out.

## 2. Core Concepts and Research Questions

Domain: federated state estimation for power grids. A PINN predicts bus voltage magnitude V and angle θ from load conditions, trained under the AC power-flow equations:

```
P_i = Σ_j |V_i||V_j| (G_ij cos θ_ij + B_ij sin θ_ij)
Q_i = Σ_j |V_i||V_j| (G_ij sin θ_ij − B_ij cos θ_ij),   θ_ij = θ_i − θ_j
```

These are the established power-flow relations, unmodified, used here as an integrity constraint rather than derived anew. A federated client can install a trigger-gated backdoor without touching raw measurements; classical bad-data detection, which checks measurements against a trusted model, cannot see this.

Physics residual (model-side, not measurement-side):

```
R_phys = ||P_spec − P_calc(V̂,θ̂)||² + ||Q_spec − Q_calc(V̂,θ̂)||²
```

PhysBDD fuses four detectors built on this residual — D1 (full-grid residual sum), D2 (physics-STRIP, perturbation variance), D3 (top-5-bus aggregation + gradient attribution), D4 (data-only trigger-region scan) — into PFIS, a weighted score, and a coarse Certificate (TRUSTED/SUSPICIOUS/POISONED). None of D1–D4/PFIS/Certificate reads the true trigger label.

- RQ1: Is PINN prediction accurate across grid sizes?
- RQ2: Can a federated PINN be backdoored?
- RQ3: Does the physics residual detect this without ground truth?
- RQ4: How does a physics-aware adaptive attacker change detection?
- RQ5: Is detection strength scale-invariant across IEEE14/39/118?
- RQ6: Can retuning improve detection without raising false alarms on legitimate data?

Protocol: weight and threshold selection restricted to a validation split; test split, adaptive-attacker checkpoints, and an N-1/high-load proxy population held out for reporting only, never for selection.

## 3. Datasets and Models

| Dataset | Type | Used for |
|---|---|---|
| IEEE14 | Synthetic (pandapower), 3000 samples / 450 test | Twin training; backdoor + PhysBDD baseline |
| IEEE39 | Synthetic (pandapower), 3000 samples / 450 test | Cross-scale check |
| IEEE118 | Synthetic (MATPOWER-derived), 2500 samples / 375 test | Cross-scale check; weakest case |
| PFIS calibration split | 50/50 stratified split of the basic-attack test population, SEED=42 | Weight/threshold selection vs. reporting |
| Adaptive-attacker checkpoints | 5 mu values × 3 grids | Evasion evaluation |
| N-1 proxy | Clean model, top-10%-highest-load test subset | Legitimate-condition false-alarm check |

| Model | Role |
|---|---|
| RF, SVR | Non-physics baselines (Phase 1 only) |
| Centralized / Federated PINN | Digital twin; 5-client FedAvg |
| Poisoned / Adaptive PINN | Backdoor substrate; physics-evasion variant |
| PhysBDD (D1–D4, PFIS, Certificate) | Ground-truth-free auditor |
| PFIS-v1 | Deployed. D1=0.35, D2=0.20, D3=0.25, D4=0.20 |
| PFIS-v2 | Research variant, not deployed. D1=0.4375, D2=0, D3=0.3125, D4=0.25 |
| Scale-aware branch | Experimental, not deployed |

## 4. Training and Testing Protocol

- PINN: cosine LR schedule, gradient clipping, per-grid architecture.
- Federated: 5 clients, FedAvg, 100 rounds; 1 malicious client, trigger-gated + norm-scaled update.
- Adaptive attacker: adds mu × L_evasion (own residual on triggered samples) to the malicious client's objective, mu ∈ {0, 0.001, 0.01, 0.1, 1.0}.
- Detector scoring: D1–D4 computed from the checkpoint's own predictions; PFIS is a weighted sum; Certificate applies fixed rate thresholds to PFIS.
- Threshold calibration: FPR-constrained (5% target) on the validation split. Youden's J was tried and rejected — it pushed a clean model's certificate past the POISONED cutoff.
- Validation vs. test: PFIS-v2's weight search and the scale-aware branch's feature/weight/alpha search both use validation data only; test split, all 5 adaptive checkpoints, and the N-1 proxy are evaluation-only throughout.
- D3 at ≈0.70 AUROC on IEEE118 (§5) is measured on the full 375-sample basic-attack population — a different population from the 50/50 validation/test split used for the v1/v2 comparison; the two are not merged.
- Determinism: SEED=42 for training, data splits, and the calibration split. A split-stability check re-ran calibration under 5 alternate random_state values (42/123/2024/3407/7777) — this tests the calibration layer only, not full multi-seed model training.
- Validation gates: one per phase/branch, each independently re-run after every subsequent change (§6).

## 5. Complete Results

**PINN prediction.**

| Grid | R² | MAE | RMSE | nRMSE |
|---|---|---|---|---|
| IEEE14 | 0.999625 | 0.009806 | 0.021160 | 0.092891% |
| IEEE39 | 0.994222 | 0.259534 | 0.526184 | 0.552412% |
| IEEE118 | 0.988599 | 0.144831 | 0.272636 | 0.482003% |

R² is a regression fit measure, not classification accuracy.

**PhysBDD / PFIS-v1, basic attack, held-out test split.**

| Grid | Accuracy | Precision | Recall | F1 | AUROC | FPR |
|---|---|---|---|---|---|---|
| IEEE14 | 0.8844 | 0.5667 | 0.5667 | 0.5667 | 0.8815 | 0.0667 |
| IEEE39 | 0.8800 | 0.2857 | 0.0833 | 0.1290 | 0.6333 | 0.0249 |
| IEEE118 | 0.8617 | 0.1429 | 0.0476 | 0.0714 | 0.5897 | 0.0359 |

Accuracy is inflated by class imbalance (85–90% of samples non-triggered) and is not the security metric of record; recall/F1/AUROC are.

**Federated backdoor.** Peak validation ASR: IEEE14 0.824, IEEE39 0.442, IEEE118 0.350. Final-round ASR ≈0 on all three grids — erosion under this tested honest-majority FedAvg configuration, not a general claim about backdoor persistence.

**Adaptive attacker.** AUROC, mu=0→1.0: IEEE14 0.857→0.906 (backfire — attack becomes more detectable); IEEE39 ≈0.60, flat; IEEE118 0.646→0.497 (chance level).

**Cross-scale finding.** Same attack, same defense, same methodology; different outcomes per grid. Top-5-bus residual mass captured (mu=0 → mu=1.0): IEEE14 94.5%→94.4%, IEEE39 74.2%→63.2%, IEEE118 33.4%→26.7%. Interpretation: the results partially support the scale-sensitivity hypothesis, while indicating that the dominant limitation is detector-fusion behavior rather than an absence of physics-residual signal. Top-K aggregation is not established as the sole cause.

**D4, IEEE118.** AUROC 0.4348 (Phase 7 adaptive checkpoints, constant across mu — D4 is data-only) and 0.4160 (independent Phase 8 test split) — below chance on both. Mechanism not established. Limitation, not resolved here.

**PFIS retuning (v1 → v2).** v2 raises AUROC/F1 on every grid and attack condition. N-1 top-10-load FPR, IEEE118: v1 5.26%, v2 13.16%. Threshold sweep (v2 calibration target 5%→0.5%): the strictest threshold matching v1's N-1 FPR on all 3 grids drops v2's mean basic-attack TPR to 0.0806, below v1's own 0.2325. Result: v1 deployed; v2 retained as research variant, not deployed.

**Scale-aware branch — experimental, not deployed.** Best combined candidate AUROC: IEEE14 0.900, IEEE39 0.652, IEEE118 0.640. AUROC gain alone was not treated as success.
- IEEE39: at a 2%-target threshold, TPR 0.167 (v1: 0.083) and N-1 FPR 0.044 (v1: 0.067) — both improve. Genuine.
- IEEE118: N-1 FPR 0.105 (v1: 0.053) even at TPR=0, at every threshold tested. Operational failure.
- IEEE14: AUROC up, operating-point TPR below v1. Wash.
- H2 (entropy/distributed-residual feature): rejected — standalone AUROC 0.28–0.42, near or below chance.

**Claim ledger.**

| Claim | Status | Evidence |
|---|---|---|
| PINN prediction is high-fidelity across grids | HELD | R²=0.989–0.9996, beats RF/SVR |
| Federated PINN can be backdoored | HELD | Peak ASR 0.35–0.82 |
| Backdoor erodes under tested FedAvg setup | HELD | Final-round ASR ≈0 |
| Physics residual detects model-side corruption | HELD | D1–D4/PFIS track attack strength, ground-truth-free |
| Adaptive-attacker effect is grid-dependent | HELD | Backfire IEEE14, flat IEEE39, chance IEEE118 |
| Residual-mass dilution with grid size | PARTIALLY SUPPORTED | 94%→74%→33% (mu=0); fusion behavior dominates, not signal absence |
| D4 anti-correlated with ground truth, IEEE118 | OBSERVED | Two independent datasets; mechanism unexplained |
| PFIS-v2 improves detection | HELD | AUROC/F1 up, all grids/attacks |
| PFIS-v2 operationally superior to v1 | NOT SUPPORTED | N-1 FPR doubles; TPR below v1 at matched threshold |
| Scale-aware branch improves IEEE39 | HELD | TPR and N-1 FPR both improve |
| Scale-aware branch resolves IEEE118 | REJECTED | N-1 FPR unrecoverable at any threshold |
| Entropy feature recovers signal (H2) | REJECTED | AUROC 0.28–0.42 |

Both retuning attempts locate the same structural cause on IEEE118 — D2 and D4 dilute the fused score; dropping them recovers most of D3's own signal (0.70 AUROC alone, full 375-sample population, §4) — without resolving the operational cost. PFIS-v1 stays deployed on that basis.

## 6. Repository and Reproducibility

Structure: `pinn/` (model, physics loss, centralized training), `federated/` (FedAvg clients/server), `attacks/` (backdoor; `attacks/adaptive/` for the evasion variant), `physbdd/` (D1–D4, PFIS, Certificate, retuning, certificate recalibration, `pfis_version.py`), `experiments/scale_aware_physbdd/` (isolated branch), `final/` (cross-phase consolidation), `reports/`, `visualizations/`, `docs/` (handover, changelog, validation records).

Provenance: each phase's code is read-only with respect to prior phases' source files, checked by that phase's own gate. `test_trigger_mask` and true trigger parameters are ground-truth-free inside every detector — used as labels only in dedicated grading modules.

Reproducibility: SEED=42 fixed for training, data splits, and calibration splits; same train/val/test split reused from Phase 2 onward. Full command sequence in `FINAL_REPRODUCIBILITY.md`.

Validation gates, zero regressions:

| Gate | Result |
|---|---|
| Phase 3 | 24/24 |
| Phase 4 | 29/29 |
| Phase 6 | 19/19 |
| Phase 7 | 85/85 |
| Phase 8 | 38/38 |
| Phase 9 | 44/44 |
| Phase 10 | 34/34 |
| Certificate recalibration | 36/36 |
| Final certificate decision | 41/41 |
| Scale-aware experiment | 47/47 |

Known gap: `reports/federated/ieee118_per_client_final_eval.json` missing — Phase 3 timing artifact, left unresolved by deliberate scope decision, does not block any PhysBDD result.

## 7. Conclusion

PINN prediction is high-fidelity on all three grids; this does not imply model integrity, which is evaluated separately throughout. The physics residual functions as a model-side, ground-truth-free integrity signal, but its strength under attack is scale-dependent, not uniform. IEEE39 admits a real, calibration-validated improvement under scale-aware retuning; IEEE118 does not, under either retuning attempt tested. PFIS-v2 raises detection but at an operational false-alarm cost the project does not accept, so PFIS-v1 is deployed. Negative results — backdoor erosion, D2's net-negative contribution, the entropy hypothesis, IEEE118's unresolved gap — are reported as found.
