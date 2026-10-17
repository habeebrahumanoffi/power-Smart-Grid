# Physics-Residual Integrity Auditing of Federated PINN Digital Twins for Power-Grid Cybersecurity

*Consolidated research report. Organized by research question and validated claim rather than by build phase — see `reports/FINAL_RESEARCH_REPORT.md` for the full phase-by-phase (Phase 1-10) narrative this report synthesizes. Every number below is drawn directly from validated project artifacts; where a result does not exist, this is stated explicitly rather than estimated.*

---

## 1. Executive Summary

Power-grid digital twins built from Physics-Informed Neural Networks (PINNs) are increasingly proposed for state estimation, and federated learning (FL) is the natural cross-utility training paradigm for them. FL introduces a model-poisoning attack surface, however: a malicious training participant can install a backdoor in the shared model without ever touching the physical grid or raw measurements. Classical bad-data detection (BDD) audits measurements against a trusted model and is structurally blind to this — a poisoned *model* producing internally self-consistent-looking output.

This project builds and evaluates **PhysBDD**, a ground-truth-free integrity auditor that instead audits the model's own predicted state against the governing AC power-flow equations — a *model-side*, not measurement-side, physics-residual check. PhysBDD is evaluated across three IEEE benchmark grids (14, 39, 118 buses) against both a static backdoor and a physics-aware adaptive attacker, then hardened through two rounds of evidence-driven retuning (global PFIS retuning, and a targeted scale-aware experimental branch).

**Central finding**: physics-residual integrity detection is a real, functioning signal — but it is **not scale-invariant**. The identical attack, defense, and retuning methodology produce three materially different outcomes across IEEE14, IEEE39, and IEEE118. On IEEE14 the adaptive attacker backfires (detection improves); on IEEE118 it collapses detection to chance level. Two rounds of retuning (PFIS-v2, then a scale-aware branch) each measurably improve IEEE39, and each fail to resolve IEEE118 without an unacceptable rise in false alarms under legitimate high-load conditions. The final deployed configuration is therefore the **original, untuned PFIS-v1** — not because retuning failed to find anything, but because every retuned alternative traded detection gains for an operationally unacceptable false-alarm cost on at least one grid.

This report does **not** claim a universal security guarantee, a solved IEEE118 case, or a new physical law. The physics used throughout (AC power flow, Kirchhoff's laws) is standard and unmodified; the contribution is the reformulation of its residual as a **model-integrity** signal, and the systematic, evidence-based characterization of where that signal does and does not hold.

---

## 2. Core Concepts and Research Questions

### 2.1 Power-grid digital twin
A learned model that estimates grid state (bus voltage magnitude and angle) from operating-condition inputs (loads), intended to substitute for or complement classical state estimation.

### 2.2 Physics-Informed Neural Network (PINN)
A neural network trained with a composite loss combining data-fit error against known states and a physics-consistency penalty derived from the AC power-flow equations, so that predictions are pulled toward physically plausible solutions.

### 2.3 AC power-flow physics (used, not invented)
For bus *i*, with voltage magnitude \|V_i\|, angle θ_i, and bus admittance matrix Y = G + jB:

```
P_i = Σ_j |V_i||V_j| (G_ij cos θ_ij + B_ij sin θ_ij)
Q_i = Σ_j |V_i||V_j| (G_ij sin θ_ij - B_ij cos θ_ij)
θ_ij = θ_i - θ_j
```

These equations are standard AC power-flow relations, implemented once in `pinn/physics_loss.py` and reused, unmodified, by every subsequent phase and detector in this project.

### 2.4 Federated learning (FL)
Training coordinated across multiple clients (here, 5) without centralizing raw data; the global model is formed by Federated Averaging (FedAvg) of client-trained weights each round.

### 2.5 Federated model poisoning / backdoor
A malicious client trains toward a trigger-gated objective: on triggered inputs, force a specific, incorrect ("falsified-safe") output, while behaving normally otherwise, then scales its update to survive averaging.

### 2.6 Model-side integrity auditing (this project's core reformulation)
Rather than auditing raw measurements against a trusted model (classical BDD), the model's own predicted state (V̂, θ̂) is substituted back into the governing power-flow equations and compared against the specified injection implied by ground truth:

```
r_P = P_spec - P_calc(V̂, θ̂)
r_Q = Q_spec - Q_calc(V̂, θ̂)
R_phys = ‖r_P‖² + ‖r_Q‖²
```

**This is not a new physical law.** The equations are unmodified AC power-flow relations; the contribution is using their residual as an integrity signal on the *model's* output rather than on raw sensor data — the model-side counterpart to classical BDD.

### 2.7 PhysBDD
The detector stack built on this residual: D1 (raw physics residual) → D2 (physics-STRIP, input-perturbation variance) → D3 (Kirchhoff top-bus aggregation + ground-truth-free gradient attribution) → D4 (data-only trigger-region recovery scan) → PFIS (weighted fusion) → Certificate (TRUSTED / SUSPICIOUS / POISONED). Ground-truth-free throughout D1-D4/PFIS/Certificate — the true trigger label is used only in dedicated evaluation modules, never inside a detector.

### 2.8 D1-D4 (individual components)
- **D1**: per-sample `R_phys`, summed over *all* buses (confirmed in `pinn/evaluate.py:physics_residual_stats` — a full-grid aggregate, not a top-K statistic).
- **D2**: physics-STRIP — variance of the physics residual under small input perturbations.
- **D3**: Kirchhoff top-5-bus residual aggregation, ranked using D1's own flags (not ground truth), plus gradient attribution.
- **D4**: a data-only, model-independent trigger-region recovery scan.

### 2.9 PFIS (Physics-Fusion Integrity Score)
Weighted sum of D1-D4's normalized scores into one per-sample integrity score.

### 2.10 Adaptive attacker
An attacker aware that a physics-residual detector may audit its output, adding a term `mu * L_evasion(triggered)` — its own residual on triggered samples only — to its local training objective, swept over `mu ∈ {0, 0.001, 0.01, 0.1, 1.0}`.

### 2.11 Certificate decision
A coarse, model-level TRUSTED/SUSPICIOUS/POISONED verdict derived from the overall fraction of test samples PFIS flags, using fixed rate thresholds — a separate, coarser decision layer above the continuous PFIS score.

### 2.12 Research Questions

| ID | Question |
|---|---|
| RQ1 | Can a PINN provide high-fidelity grid-state prediction? |
| RQ2 | Can a federated PINN be poisoned by a triggered model backdoor? |
| RQ3 | Can physics residuals detect model-side corruption without ground truth? |
| RQ4 | How does a physics-aware adaptive attacker affect PhysBDD? |
| RQ5 | Does PhysBDD remain robust across IEEE14/39/118, or is it scale-dependent? |
| RQ6 | Can PFIS retuning improve detection without an unacceptable rise in operational false alarms? |

---

## 3. Datasets and Models

### 3.1 Grids

| Grid | Buses | Branches | Loads | Samples | Source |
|---|---|---|---|---|---|
| IEEE14 | 14 | 20 | 11 | 3000 | `pandapower` built-in |
| IEEE39 | 39 | 46 | 21 | 3000 | `pandapower` built-in |
| IEEE118 | 118 | 184 | 99 | 2500 | provided MATPOWER CSVs, `data/raw/ieee118/` |

Operating conditions are synthetic: Gaussian load perturbation (spread=0.25) around a base case, solved to convergence via Newton-Raphson AC power flow (`data/generate_datasets.py`). This is a **synthetic benchmark**, not field data — stated as a limitation in §8.

### 3.2 Models and detector variants

| Component | Description |
|---|---|
| RF, SVR | Non-physics-informed baselines (`baseline_models/`), Phase 1 only |
| Centralized PINN | Per-grid MLP, physics-informed loss, `pinn/` |
| Federated PINN | 5-client FedAvg, `federated/` |
| Poisoned Federated PINN | 1-of-5 malicious client, trigger-gated backdoor, `attacks/` |
| Adaptive-attacker PINN | Physics-evasion variant, 5 mu values × 3 grids, `attacks/adaptive/` |
| PhysBDD (D1-D4, PFIS, Certificate) | `physbdd/`, audits the checkpoints above |
| PFIS-v1 | Original fixed weights: D1=0.35, D2=0.20, D3=0.25, D4=0.20 (`physbdd/pfis.py`, immutable) |
| PFIS-v2 | Retuned weights: D1=0.4375, D2=0, D3=0.3125, D4=0.25 (`reports/phase8/selected_weights.json`) |
| Scale-aware experimental branch | New residual statistics (quantile, entropy), tested, **not deployed** (`experiments/scale_aware_physbdd/`) |

### 3.3 Data-population distinctions

| Population | Source | Purpose |
|---|---|---|
| Training/validation/test split | `data/processed/{grid}/splits/pinn.npz`, fixed SEED=42, reused Phases 2-10 | Model training/evaluation |
| PFIS calibration val/test split | Deterministic 50/50 stratified split of the basic-attack test population (SEED=42), distinct from the split above | Threshold/weight selection vs. final reporting |
| Basic-attack population | Phase 4/5 poisoned-model test predictions | Static backdoor evaluation |
| Adaptive-attack population | Phase 7 checkpoints, 5 mu × 3 grids | Physics-aware attacker evaluation |
| N-1 / legitimate-stress proxy | Clean federated model, top-10%-highest-load test subset (Phase 6.1 methodology; twin is topology-fixed, this is NOT a true post-outage topology re-run) | False-alarm / operational-safety check |

---

## 4. Training and Testing Protocol

- **PINN training**: cosine LR schedule, gradient clipping, per-grid architecture (`pinn/train_pinn.py:GRID_CONFIG`).
- **Federated training**: 5 clients, FedAvg, 100 rounds, `federated/training/federated_trainer.py`.
- **Poisoning**: 1 of 5 clients malicious, trigger-gated + norm-scaled ("constrain-and-scale") update, active on a subset of rounds.
- **Adaptive attacker**: same base attack, plus `mu * L_evasion` on triggered samples only, distinct from the pre-existing uniform physics loss term.
- **Detector construction**: D1-D4 computed from the poisoned/clean/adaptive checkpoint's predictions; PFIS is a weighted sum; Certificate applies fixed rate thresholds to the fused score.
- **Threshold/weight selection discipline (RQ6, critical)**: **all weight and threshold selection uses the validation half only; the held-out test half, all 5 adaptive checkpoints, and the N-1 proxy are used for reporting only and are never touched during selection.** This applies identically to PFIS-v2's weight search, its certificate threshold calibration, and the scale-aware branch's feature/weight/alpha search.
- **Determinism**: `SEED=42` fixed throughout — model training, data splits, and the val/test calibration split.
- **Split-stability check (not full multi-seed training)**: the PFIS-v1-vs-v2 calibration split was re-rolled under 5 different `random_state` values (42, 123, 2024, 3407, 7777) to test whether the *calibration layer* (not the trained models) is stable. **This is not a claim of full multi-seed training robustness** — Phase 3/4/7 training itself was never repeated under alternate seeds.

---

## 5. Complete Results

### 5.1 PINN Prediction Performance

| Grid | R² | MAE | RMSE | nRMSE |
|---|---|---|---|---|
| IEEE14 | 0.999625 | 0.009806 | 0.021160 | 0.092891% |
| IEEE39 | 0.994222 | 0.259534 | 0.526184 | 0.552412% |
| IEEE118 | 0.988599 | 0.144831 | 0.272636 | 0.482003% |

R² here is a **regression** goodness-of-fit measure (fraction of variance explained), **not classification accuracy**, and must not be conflated with PhysBDD's detection accuracy in §5.2. For reference, RF/SVR baselines on the same test splits reach R² 0.62-0.97 (RF) and 0.96-0.97 (SVR) — the PINN outperforms both on every grid.

### 5.2 Basic PhysBDD Detection (deployed PFIS-v1, held-out test split, basic backdoor)

| Grid | Accuracy | Precision | Recall/TPR | F1 | AUROC | FPR |
|---|---|---|---|---|---|---|
| IEEE14 | 0.8844 | 0.5667 | 0.5667 | 0.5667 | 0.8815 | 0.0667 |
| IEEE39 | 0.8800 | 0.2857 | 0.0833 | 0.1290 | 0.6333 | 0.0249 |
| IEEE118 | 0.8617 | 0.1429 | 0.0476 | 0.0714 | 0.5897 | 0.0359 |

**Raw accuracy is not an adequate security metric here.** With ~85-90% of samples non-triggered, a detector flagging almost nothing still scores 86-88% accuracy. Recall/F1/AUROC/AUPRC are the metrics that matter, and they show a clear degradation from IEEE14 → IEEE39 → IEEE118.

### 5.3 Federated Backdoor (Phase 4)

| Grid | Peak (mid-training) ASR | Final-round ASR |
|---|---|---|
| IEEE14 | 0.824 | ~0 |
| IEEE39 | 0.442 | ~0 |
| IEEE118 | 0.350 | ~0 |

The backdoor installs mid-training but erodes toward the honest baseline by the final round under this tested honest-majority FedAvg configuration. This is a property of **this specific attack configuration and FedAvg setup**, not a universal claim that FedAvg prevents backdoors.

### 5.4 Adaptive Attacker (Phase 7)

| Grid | AUROC, mu=0 → mu=1.0 | Interpretation |
|---|---|---|
| IEEE14 | 0.857 → 0.906 | Backfires — attack becomes MORE detectable |
| IEEE39 | ~0.60, flat/noisy | No consistent evasion benefit |
| IEEE118 | 0.646 → 0.497 | Collapses to chance level — evasion succeeds |

Final-round ASR remains ~0 regardless of mu on every grid; the adaptive term changes only peak/mid-training behavior, not the erosion finding of §5.3.

### 5.5 Cross-Scale Robustness (central contribution)

The same attack, same defense, and same evaluation methodology produce materially different outcomes across the three grids (§5.2, §5.4). One measured, contributing mechanism: fixed top-5-bus residual aggregation (D3) captures a shrinking share of total physics-residual mass as grid size grows:

| Grid | Top-5-bus residual mass fraction, basic attack (mu=0) | Same, at strongest adaptive attack (mu=1.0) |
|---|---|---|
| IEEE14 | 94.5% | 94.4% |
| IEEE39 | 74.2% | 63.2% |
| IEEE118 | 33.4% | 26.7% |

**Interpretation, stated precisely**: the results partially support the scale-sensitivity hypothesis, while indicating that the dominant limitation is detector-fusion behavior rather than an absence of physics-residual signal. This is not proof that top-K aggregation is the *sole* cause — D3 alone (§5.9) shows substantial residual signal still exists on IEEE118 even under dilution.

### 5.6 D4 IEEE118 Finding

D4 is measurably anti-correlated with the true trigger label specifically on IEEE118, confirmed on two independent datasets:

| Dataset | D4-alone AUROC on IEEE118 |
|---|---|
| Phase 7 adaptive-attacker checkpoints (constant across all 5 mu — D4 is data-only, model-independent) | 0.4348 |
| Phase 8 independent basic-attack test split | 0.4160 |

Both are below 0.5 (worse than chance). **The physical/statistical mechanism causing this is not established** — this is classified as a measured limitation, flagged for future investigation (§8), not resolved.

### 5.7 PFIS Retuning

| | D1 | D2 | D3 | D4 |
|---|---|---|---|---|
| PFIS-v1 (deployed) | 0.35 | 0.20 | 0.25 | 0.20 |
| PFIS-v2 (research variant) | 0.4375 | 0 | 0.3125 | 0.25 |

v2 (Drop_D2, selected via held-out validation search, motivated by an independent leave-one-out ablation finding that D2 is net-negative on all 3 grids) improves AUROC/F1 on every grid and every evaluated attack condition relative to v1. It also increases the false-positive rate under legitimate N-1/high-load stress on every grid. **v2 is not universally superior** — see §5.8 for the operational resolution.

### 5.8 Certificate Recalibration and Final v1/v2 Decision

Threshold selection used validation data only (FPR-constrained, 5% target — Youden's J was tried first and rejected because it selected thresholds that pushed a clean model's certificate past the POISONED cutoff); final evaluation used the held-out test split, all 5 adaptive checkpoints, and the N-1 proxy.

| Grid | v1 N-1 top-10-load FPR | v2 N-1 top-10-load FPR |
|---|---|---|
| IEEE14 | 6.67% | 8.89% |
| IEEE39 | 6.67% | 8.89% |
| IEEE118 | **5.26%** | **13.16%** |

**Threshold sweep** (v2's calibration target FPR swept 5%→0.5%): the strictest point where v2's N-1 FPR matches v1's on all 3 grids requires a 1% target FPR — at that point, v2's mean basic-attack TPR collapses to **0.0806**, *below v1's own baseline TPR of 0.2325*. The trade-off is not resolvable by threshold tuning alone.

**Final decision** (mechanical rule, fixed before the evidence was examined): **PFIS-v1 is the deployed operational configuration** (`physbdd/pfis_version.py:PFIS_VERSION="v1"`). PFIS-v2 is retained as a fully-specified, evaluated, documented high-sensitivity research variant — not deployed, not deleted.

### 5.9 Scale-Aware PhysBDD Experimental Branch

**EXPERIMENTAL — NOT DEPLOYED.** Tested whether new residual statistics (a 90th-percentile quantile feature; a normalized Shannon-entropy distributed-residual feature; grid-size-normalized D3) could resolve IEEE118's gap. AUROC improvement alone was explicitly **not** treated as sufficient evidence.

Best combined candidate (basic-attack AUROC): IEEE14 0.900, IEEE39 0.652, IEEE118 0.640 (all above the PFIS-v1 baseline of 0.882/0.633/0.590).

Operational (threshold-calibrated) evaluation:

| Grid | Result |
|---|---|
| IEEE39 | **Genuine improvement**: at a 2%-target calibration threshold, TPR 0.167 (vs. v1's 0.083) **and** N-1 FPR 0.044 (vs. v1's 0.067) — both axes improve together |
| IEEE118 | **Decisive operational failure**: even at TPR=0 (zero retained detection), N-1 FPR remained 0.105, still double v1's 0.053, at every threshold tested |
| IEEE14 | AUROC improved, but operating-point TPR at the standard threshold fell below v1's baseline — a wash |

**H1** (fixed top-K aggregation is scale-sensitive): partially supported — D3 alone reached **≈0.70 AUROC on IEEE118**. This figure was measured on the **full 375-sample basic-attack population**, and is **not directly comparable** to the 50/50 validation/test-split figures used in §5.7-5.8 and elsewhere — the two use different evaluation protocols and are not merged.

**H2** (distributed-residual/entropy feature recovers signal): **rejected**. Standalone entropy AUROC was approximately 0.28-0.42 across the three grids — near or below chance.

**Conclusion**: the scale-aware branch produced a genuine IEEE39 sub-finding but did not resolve IEEE118 under the operational false-positive constraint. Production PFIS-v1 is unchanged.

---

## 6. Repository and Reproducibility

### 6.1 Directory structure

| Directory | Contents |
|---|---|
| `pinn/` | PINN model, physics loss, centralized training/evaluation |
| `federated/` | FedAvg clients/server, federated training |
| `attacks/` | Backdoor attack, threat model; `attacks/adaptive/` = physics-aware adaptive attacker |
| `physbdd/` | D1-D4, PFIS, Certificate, hardening, retuning (`phase8_*`, `phase9_*`), certificate recalibration (`certrecal_*`, `final_cert_*`), `pfis_version.py` |
| `evaluation/` | Shared metrics, cross-model comparison, statistical tests |
| `experiments/` | Isolated, non-production branches; `scale_aware_physbdd/` = §5.9 |
| `final/` | Cross-phase consolidation (method registry, final tables/figures, Phase 10) |
| `reports/` | Per-phase metrics, predictions, written reports |
| `visualizations/` | Generated figures, grouped by phase/purpose |
| `docs/` | Session handover, changelog, next-phase notes, validation records |

### 6.2 Reproducibility
- `SEED=42` throughout; same `data/processed/{grid}/splits/pinn.npz` reused from Phase 2 onward.
- Every phase's code is read-only with respect to prior phases' source files (verified by each phase's own validation gate).
- `test_trigger_mask` / true trigger parameters are ground-truth-free inside every detector; used as labels only in dedicated evaluation/grading modules.
- Full command sequence: `FINAL_REPRODUCIBILITY.md`.

### 6.3 Validation status

| Gate | Result |
|---|---|
| Phase 3 (Federated) | 24/24 |
| Phase 4 (Attack) | 29/29 |
| Phase 6 (Hardening) | 19/19 |
| Phase 7 (Adaptive attacker) | 85/85 |
| Phase 8 (PFIS retuning) | 38/38 |
| Phase 9 (IEEE118 investigation) | 44/44 |
| Phase 10 (Final evaluation) | 34/34 |
| Certificate recalibration | 36/36 |
| Final certificate decision | 41/41 |
| Scale-aware experimental branch | 47/47 |

All listed validation gates pass with zero regressions against prior phases; no combined/aggregate total is defined by the project beyond this per-gate listing.

**Known non-blocking gap**: `reports/federated/ieee118_per_client_final_eval.json` is still missing — a Phase 3 timing artifact, documented and left unresolved by deliberate scope decision across every subsequent phase; it does not block any PhysBDD result.

---

## 7. Complete Findings / Claim Ledger

| Claim | Evidence | Status | Interpretation |
|---|---|---|---|
| PINN provides high-fidelity grid-state prediction | §5.1, R²=0.989-0.9996 | **HELD** | Beats RF/SVR on all 3 grids |
| Federated PINN can be poisoned by a triggered backdoor | §5.3, peak ASR 0.35-0.82 | **HELD** | Installs mid-training |
| Backdoor erodes under the tested honest-majority FedAvg setup | §5.3, final-round ASR ~0 | **HELD** | Property of this configuration, not universal |
| Physics residual functions as a model-integrity signal | §5.2, D1-D4/PFIS track attack strength | **HELD** | Ground-truth-free throughout |
| Adaptive-attacker effect is grid-dependent, not uniform | §5.4 | **HELD** | Backfires IEEE14, no effect IEEE39, defeats IEEE118 |
| Residual-mass dilution across grid size | §5.5, 94%→74%→33% (mu=0) | **PARTIALLY SUPPORTS H1** | Not proven sole cause |
| D4 anti-correlated with ground truth on IEEE118 | §5.6, two independent datasets | **OBSERVED** | Mechanism not explained |
| PFIS-v2 improves detection discrimination | §5.7-5.8, AUROC/F1 up on all grids/attacks | **HELD** | Score-quality, not operational, claim |
| PFIS-v2 is operationally superior to v1 | §5.8, N-1 FPR doubles, TPR collapses under matched threshold | **NOT SUPPORTED** | Deciding factor against deployment |
| Scale-aware branch improves IEEE39 | §5.9, TPR+N-1 FPR both improve | **HELD** | Genuine, calibration-validated |
| Scale-aware branch solves IEEE118 | §5.9, N-1 FPR unrecoverable at any threshold | **FALSIFIED / NOT SUPPORTED** | Decisive negative result |
| Distributed-residual entropy feature recovers signal (H2) | §5.9, AUROC 0.28-0.42 | **REJECTED** | Near/below chance everywhere |

---

## 8. Limitations and Future Work

### 8.1 Limitations
- IEEE118's robustness against the adaptive attacker remains weak after two rounds of retuning; this is an acknowledged, unresolved limitation, not hidden.
- D4's anti-correlation mechanism on IEEE118 is measured but not mechanistically explained.
- Full multi-seed retraining of Phase 3/4/7 was not performed; only the calibration layer's split-stability was tested (§4).
- MAPE is mathematically unsuitable for this dataset's near-zero voltage-angle denominators and is not used as a headline metric in this report (MAE/RMSE/R²/nRMSE used instead).
- The scale-aware branch (§5.9) is experimental and explicitly not deployed.
- `reports/federated/ieee118_per_client_final_eval.json` remains missing (non-blocking, historical).
- Synthetic Gaussian-perturbed operating conditions only; no field/real-measurement data.
- Digital twin is topology-fixed; N-1 evaluation is a high-load proxy, not a true post-outage topology re-run.

### 8.2 Future Work
- Mechanistic investigation of D4's IEEE118 failure mode.
- Broader statistical validation (repeated-seed training, not only calibration-layer stability).
- Extension to additional grid topologies beyond IEEE14/39/118.
- Principled (not ad hoc) scale-aware detector design, informed by §5.9's negative result.
- Exploration of alternative physics-informed architectures (e.g. PIKAN/KAN) — noted here **as a future direction only; no such architecture was implemented or evaluated in this project.**

---

## 9. Conclusion

1. The PINN digital twin achieves high-fidelity state prediction on all three benchmark grids (R² 0.989-0.9996).
2. High prediction accuracy does not imply model integrity — the two are evaluated as separate properties throughout this project.
3. PhysBDD, built on the model-side physics-residual reformulation of §2.6, provides a functioning, ground-truth-free integrity signal.
4. Robustness to a physics-aware adaptive attacker is strongly grid-scale dependent — not a uniform property of the defense.
5. A targeted scale-aware intervention produced a measurable improvement on IEEE39.
6. IEEE118 remains a genuine, unresolved limitation after two independent retuning efforts.
7. PFIS-v2 improves detection but carries an operationally unacceptable false-alarm cost under the tested legitimate-stress conditions.
8. PFIS-v1 is therefore the final deployed operational configuration.
9. Negative results (backdoor erosion, D2's net-negative contribution, entropy's rejection, IEEE118's persistent gap) were retained and reported rather than optimized away.
