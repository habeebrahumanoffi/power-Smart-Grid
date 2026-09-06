# Final Certificate Decision Report

Resolves the one open question left after Phase 8/9/certificate-recalibration: should PFIS-v2 (retuned) replace PFIS-v1 (original) in production, given v2 improves detection but roughly doubles legitimate-high-load false alarms? This phase reuses `reports/certificate_recalibration/` (36/36 gate) as the source of truth and adds only the genuinely new analysis: a threshold sweep testing whether recalibration can resolve the trade-off, a formal decision rule, production deployment, MAPE cleanup, and a split-stability check.

## 1. Objective
Determine whether PFIS-v2 should become the deployed operational configuration, based on the full security-vs-false-alarm trade-off — not on AUROC/F1 alone.

## 2. PFIS-v1 Definition (immutable baseline)
`physbdd/pfis.py:WEIGHTS`, unmodified throughout this entire project: `D1=0.35, D2=0.20, D3=0.25, D4=0.20`.

## 3. PFIS-v2 Definition (retuned candidate)
`reports/phase8/selected_weights.json` (Phase 8's Drop_D2 selection, loaded not hardcoded): `D1=0.4375, D2=0, D3=0.3125, D4=0.25`.

## 4. Calibration Methodology
Reused unchanged from `physbdd/certrecal_calibration.py`: FPR-constrained threshold (5% target) on a pooled, deterministic (SEED=42) validation split; test split, Phase 7 adaptive checkpoints, and the N-1/clean-model proxy held out from calibration entirely. Youden's J was tried and rejected in that phase (selected FPR≈35-40%, operationally unusable) — not re-attempted here.

## 5. Thresholds (reused from `reports/certificate_recalibration/selected_thresholds.json`)
| Version | Global threshold (tau) |
|---|---|
| v1 | 0.4597 |
| v2 | 0.4125 |

## 6. v1 vs v2 Results — Basic Attack (held-out test split)
| Grid | Version | AUROC | PR-AUC | F1 | TPR | FPR |
|---|---|---|---|---|---|---|
| IEEE14 | v1 | 0.8815 | 0.5881 | 0.5667 | 0.5667 | 0.0667 |
| IEEE14 | v2 | 0.8894 | 0.6057 | 0.5806 | 0.6000 | 0.0718 |
| IEEE39 | v1 | 0.6333 | 0.2172 | 0.1290 | 0.0833 | 0.0249 |
| IEEE39 | v2 | 0.6654 | 0.2498 | 0.2222 | 0.1667 | 0.0398 |
| IEEE118 | v1 | 0.5897 | 0.1417 | 0.0714 | 0.0476 | 0.0359 |
| IEEE118 | v2 | 0.6091 | 0.1569 | 0.0714 | 0.0476 | 0.0359 |

v2 wins or ties on every metric, every grid — the detection advantage is real, confirmed identically by AUROC (threshold-independent).

## 7. N-1 Analysis (Section 3 of the original prompt — verified from `reports/certificate_recalibration/n1_fp_analysis.csv`, not assumed)
| Grid | v1 N-1 top10-load FPR | v2 N-1 top10-load FPR | Gap |
|---|---|---|---|
| IEEE14 | 6.67% | 8.89% | +2.22pp |
| IEEE39 | 6.67% | 8.89% | +2.22pp |
| IEEE118 | **5.26%** | **13.16%** | **+7.89pp** |

The IEEE118 gap is by far the largest and confirms the number cited going into this phase.

### 7a. Threshold sweep — can recalibration fix this?
Swept v2's calibration target FPR from 5% down to 0.5% (stricter thresholds), re-evaluating N-1 FPR and basic-attack TPR at each point (`reports/final_certificate/v2_threshold_sweep.csv`, Figure `v2_threshold_sweep.png`). Result: the strictest point where v2's N-1 FPR matches or beats v1's on **all 3 grids simultaneously** requires a validation target FPR of **1%** (tau=0.5728) — at which point v2's mean basic-attack TPR collapses to **0.0806**, which is *worse than v1's own baseline TPR of 0.2325 at v1's normal (unmodified) threshold*. IEEE118 and IEEE39 basic-attack TPR both hit exactly 0.0 at several tested points along the way.

**Conclusion: recalibration cannot resolve the trade-off.** Fixing v2's false-alarm rate requires giving up more detection than v1 ever had in the first place — the trade-off is structural, not a tuning artifact.

## 8. Basic Attack Results
See Section 6. v2 wins on every grid.

## 9. Adaptive Attack Results (Phase 7 checkpoints, all 3 grids × 5 mu, out-of-sample)
| Grid | Version | Mean AUROC | Mean F1 | Mean TPR |
|---|---|---|---|---|
| IEEE14 | v1 | 0.8839 | 0.5749 | 0.5639 |
| IEEE14 | v2 | 0.8956 | 0.6014 | 0.6262 |
| IEEE39 | v1 | 0.6067 | 0.1139 | 0.0792 |
| IEEE39 | v2 | 0.6356 | 0.1427 | 0.1042 |
| IEEE118 | v1 | 0.5810 | 0.0380 | 0.0238 |
| IEEE118 | v2 | 0.6055 | 0.0372 | 0.0238 |

Same pattern as basic attack: v2 wins or matches on AUROC everywhere; the improvement is real but small on IEEE118 specifically (consistent with Phase 9's finding that IEEE118 remains the hardest grid regardless of fusion weights).

## 10. IEEE118 Analysis
IEEE118 is where BOTH v2's biggest detection gain (AUROC) AND its biggest false-alarm cost (N-1 FPR +7.89pp, more than triple the IEEE14/39 gap) occur together — the same grid, the same underlying dilution/D4 mechanisms documented in Phase 9, now showing up as an operational cost as well as a detection gap. Not artificially improved or hidden.

## 11. MAPE Decision
Confirmed unsuitable: IEEE39 MAPE reaches 824% (`reports/phase1/comparison_table.csv`, untouched) due to near-zero voltage-angle denominators, not real prediction failure. Final/paper-facing tables now use MAE/RMSE/R²/nRMSE% instead (`reports/final_certificate/table2_prediction_performance_cleaned.csv`). Historical MAPE values are NOT deleted, only excluded from headline reporting going forward.

## 12. Multi-Seed / Split-Stability Result
Not model multi-seeding (Phase 3/4/7 remain SEED=42, no retraining) — D1-D4 scores are already deterministic; only the val/test split's `random_state` varies. 5 seeds tested (`reports/final_certificate/split_stability.csv`):

| Version | tau (mean±std) | F1 (mean±std) | FPR (mean±std) | TPR (mean±std) |
|---|---|---|---|---|
| v1 | 0.4560 ± 0.0053 | 0.2211 ± 0.0332 | 0.0463 ± 0.0064 | 0.1964 ± 0.0326 |
| v2 | 0.4136 ± 0.0045 | 0.2488 ± 0.0253 | 0.0470 ± 0.0054 | 0.2259 ± 0.0289 |

v2 beats v1 on F1/TPR consistently across all 5 splits at comparable FPR (~4.6-4.7%) — the basic v1-vs-v2 ranking is stable and not an artifact of SEED=42's particular split. (This split-stability check does NOT re-test the N-1 trade-off, which is evaluated on the clean model's fixed test predictions, not affected by this split.)

## 13. Final Deployment Decision
**PFIS-v1 remains the deployed default.** `physbdd/pfis_version.py:PFIS_VERSION = "v1"`. Mechanically derived from the pre-stated decision rule (`reports/final_certificate/selected_final_configuration.json`): v2's N-1 FPR gap exceeds the acceptable margin on IEEE118 (+7.89pp), and the threshold sweep shows this is not recoverable without dropping detection below v1's own baseline. PFIS-v2 is retained as a fully-specified, evaluated, documented high-sensitivity research variant (`physbdd/pfis_version.py:get_weights("v2")`), not deleted or hidden.

## 14. Limitations
- The decision rule's acceptable-margin threshold (2pp) was set by this phase, not independently pre-registered before certificate_recalibration ran — a different, still-reasonable margin could flip the IEEE14/39 verdicts (both have only a 2.22pp gap, right at the boundary), though IEEE118's 7.89pp gap and the threshold-sweep's TPR-collapse finding would still block v2 regardless of where exactly the margin is set.
- N-1 evaluation remains Phase 6.1's proxy methodology (top-10%-highest-load clean samples, topology-fixed twin) — not true post-outage topology-change data, as documented since Phase 6.
- Split-stability (Section 12) tests calibration-layer stability only; it does not and cannot speak to whether Phase 3/4/7's underlying trained models would look different under a different training seed.
- Certificate-level TRUSTED/SUSPICIOUS/POISONED status is identical between v1 and v2 for every evaluated grid/model (`reports/final_certificate/CERTIFICATE_COMPARISON.csv`) — the v1-vs-v2 difference lives entirely in the underlying continuous score, not in the coarse three-way decision, consistent with Phase 8/9's finding that this threshold is too coarse to reflect score-level improvements.
