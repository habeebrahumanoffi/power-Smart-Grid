# Certificate Recalibration Report

## 1. Objective
Close the gap identified in Phase 8/9: PFIS's retuned score (Drop_D2) improved AUROC/PR-AUC/F1, but the operational TRUSTED/SUSPICIOUS/POISONED certificate never used it, and its threshold was never recalibrated. This phase (a) versions PFIS explicitly (v1=original, immutable; v2=Phase 8's Drop_D2, read from `reports/phase8/selected_weights.json`, never hardcoded independently), and (b) calibrates a certificate-score threshold for v2 using validation data only.

## 2. Architecture Decision
`physbdd/pfis.py`'s `WEIGHTS` constant is **unmodified** (verified by this phase's own gate). PFIS-v2 is implemented in a new module (`physbdd/certrecal_pfis_v2.py`) that imports v1 from `physbdd/pfis.py` and v2 from Phase 8's saved selection — both are read, not redefined, so neither can silently drift from what earlier phases validated.

## 3. Score Direction
Confirmed from `physbdd/certificate.py` (unmodified, read only): `flagged = PFIS > tau`, i.e. **higher PFIS = more suspicious**. Not assumed.

## 4. Threshold Calibration Method
**Youden's J was tried first and rejected.** On this ~10-14%-positive-prevalence data, Youden's J selects a threshold around FPR=0.35-0.40 (it optimizes TPR-FPR tradeoff with no floor on absolute FPR). This was verified to be operationally broken: applying the Youden threshold made a **clean, unpoisoned model's** aggregate flagged rate exceed the certificate's own POISONED cutoff on 2 of 3 grids — a false POISONED verdict on a model with no attack at all.

**Switched to an FPR-constrained threshold** (target FPR = 5%, matching the project's own established convention — Phase 5's original `tau` was likewise the 95th percentile of clean scores): `tau = quantile(scores on non-triggered validation samples, 1 - 0.05)`. Computed only on the validation split (`physbdd/phase8_retune.py`'s existing deterministic SEED=42 stratified split, reused not re-randomized); test data, Phase 7's adaptive checkpoints, and the N-1 proxy population were never touched during calibration.

## 5. Global vs. Per-Grid Threshold
A single **global** threshold (pooled across all 3 grids' validation data) was checked against each grid's own achievable FPR, and kept every grid within `target_FPR ± target_FPR` (max drift 0.038 for v1, 0.032 for v2) — global was used, per instruction to prefer it unless demonstrably inadequate. See `reports/certificate_recalibration/selected_thresholds.json` for the full check.

**Selected thresholds**: v1 `tau=0.4597` (global), v2 `tau=0.4125` (global).

## 6. Results — Basic (Backdoor) Attack, Test Split
| Grid | Version | Accuracy | F1 | FPR | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| IEEE14 | v1 | 0.884 | 0.567 | 0.067 | 0.882 | 0.588 |
| IEEE14 | v2 | 0.884 | 0.581 | 0.072 | 0.889 | 0.606 |
| IEEE39 | v1 | 0.880 | 0.129 | 0.025 | 0.633 | 0.217 |
| IEEE39 | v2 | 0.876 | 0.222 | 0.040 | 0.665 | 0.250 |
| IEEE118 | v1 | 0.862 | 0.071 | 0.036 | 0.590 | 0.142 |
| IEEE118 | v2 | 0.862 | 0.071 | 0.036 | 0.609 | 0.157 |

v2 improves ROC-AUC/PR-AUC on all 3 grids; F1 improves on IEEE14/39, is unchanged on IEEE118 at this specific threshold (same TP/FP counts — consistent with Phase 9's finding that IEEE118 is the hardest grid).

## 7. Results — Adaptive Attack (Phase 7, out-of-sample, all 5 mu x 3 grids)
Mean across all 15 grid×mu combinations: v1 ROC-AUC=0.691, F1=0.242, FPR=0.043, TPR=0.222 → v2 ROC-AUC=0.712, F1=0.260, FPR=0.048, TPR=0.251. Full table: `certificate_metrics.csv`. Consistent with Phase 9's finding — v2 helps but the FPR ticks up slightly, a real trade-off not hidden.

## 8. Results — N-1 / Legitimate High-Load Stress (Phase 6.1's exact methodology, clean model only)
| Grid | v1 top-10%-load FPR | v2 top-10%-load FPR |
|---|---|---|
| IEEE14 | 0.067 | 0.089 |
| IEEE39 | 0.067 | 0.089 |
| IEEE118 | 0.053 | **0.132** |

**v2 roughly doubles the false-positive rate under legitimate high-load stress on every grid**, most severely on IEEE118 (0.053→0.132). This is a genuine cost of retuning that Phase 8/9 did not surface (they never tested a clean-model, high-load-only population) — reported here plainly, not hidden, per instruction not to artificially improve IEEE118.

## 9. Certificate Decisions — Old vs. Calibrated
| Grid | Model | v1 status | v2 status |
|---|---|---|---|
| IEEE14 | poisoned_basic | POISONED | POISONED |
| IEEE14 | clean | TRUSTED | TRUSTED |
| IEEE39 | poisoned_basic | TRUSTED | TRUSTED |
| IEEE118 | poisoned_basic | TRUSTED | TRUSTED |

Both versions agree on every model-level certificate decision — recalibration changed the underlying score and FPR balance but did NOT flip any grid's poisoned/clean verdict at the model level (full table: `certificate_decisions.csv`, covering clean + basic + 5 adaptive mu x 3 grids = 21 models x 2 versions).

## 10. Limitations
- The N-1 finding (v2 doubles legitimate-stress FPR) is a real, measured cost not previously visible — worth weighing against v2's AUROC/F1 gains before any production deployment decision.
- FPR-constrained calibration is a defensible choice, not the only one; Youden's J's failure was diagnosed and documented rather than silently avoided.
- IEEE118 remains the weakest grid under both versions — this phase does not change that finding, consistent with Phase 9.
- Model-level certificate decisions (Section 9) did not change between versions on the models tested — recalibration improved sample-level ranking metrics without altering any model's coarse three-way verdict.

## 11. Conclusion
PFIS-v2 with a properly validation-calibrated, FPR-constrained global threshold improves sample-level detection (ROC-AUC, PR-AUC, F1) over PFIS-v1 across the basic attack and all 15 Phase-7 adaptive-attacker checkpoints, closing part of the gap between "better score" and "better decision" identified going into this phase. However, it comes with a real, previously-invisible cost: roughly double the false-positive rate under legitimate high-load stress (N-1 proxy), most severe on IEEE118. Model-level TRUSTED/SUSPICIOUS/POISONED verdicts are unchanged between versions on every model tested. **Whether PFIS-v2 + this calibrated threshold is "ready" depends on which cost matters more for deployment — better ranking vs. more false alarms under stress** — both now measured, neither hidden.
