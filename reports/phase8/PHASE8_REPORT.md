# Phase 8 Report — PFIS Fusion Retuning

## 1. Motivation

Phase 6.2's ablation found D2 (physics-STRIP) net-negative in PFIS on all 3 grids (removing it never hurt AUROC, helped on 2/3). Phase 7 added a second, independent motivation: on IEEE118, an attacker aware of the fixed-weight PFIS collapsed its AUROC to chance level (0.497) using an adaptive physics-evasion term. Both point at the same fix: retune D1-D4's fusion weights using already-computed detector scores, no retraining.

## 2. Phase 6.2 Ablation Finding (input, unmodified)

D2's per-sample FPR was 2-3x D1's; it diluted the fused signal under the original fixed weights `{D1:0.35, D2:0.20, D3:0.25, D4:0.20}`. Reused directly as the starting hypothesis for Phase 8, not re-derived.

## 3. Input Detector Scores

`reports/phase5/{grid}_pfis_scores.csv` (columns `D1_norm..D4_norm`, `PFIS`, `triggered`), produced by `physbdd/pfis.py` (Phase 5.6), unmodified, unmoved, unedited. No model was re-run; only these already-computed per-sample scores were re-fused with alternative weights.

## 4. Candidate Fusion Methods

Baselines: D1/D2/D3/D4 alone, Original_PFIS (fixed weights). Retuning candidates: (A) Drop D2, redistribute its mass proportionally; (B) Down-weight D2 to 0.10, redistribute the rest proportionally; (C) coarse non-negative grid search over the 4-weight simplex, step=0.1 (286 points); (D) robust fusion alternatives: elementwise max, top-2 mean.

## 5. Weight-Selection Procedure

Selection metric: macro (unweighted mean across 3 grids) **validation-split** AUROC. Rule fixed *before* looking at test-set numbers: prefer a simple named strategy (Drop_D2, then Downweight_D2) over the raw grid-search optimum if it comes within 0.02 macro validation AUROC — avoids reporting an opaque, potentially-overfit 286-point-search optimum when a directly-motivated, interpretable, nearly-as-good alternative exists.
- Grid-search optimum: `grid_(0, 0, 7, 3)`, macro val AUROC = 0.7376
- **Selected: `Drop_D2`**, macro val AUROC = 0.7293 (within tolerance of the grid-search optimum)
- Selected weights: D1=0.4375, D2=0.0000, D3=0.3125, D4=0.2500

## 6. Data-Split Methodology

Each grid's Phase 5 test-set samples (375-450 total) were split 50/50, stratified on `triggered`, deterministically (`sklearn.train_test_split`, SEED=42). Weight selection (Section 5) used ONLY the validation half; every metric in Section 7 onward is computed on the held-out test half, which was never used to pick weights. This is a new split of Phase 5's existing test predictions, not a change to Phase 1-6's original train/val/test data.

## 7. Ablation Comparison (validation split)

| strategy      |   macro_val_auc |   ieee14_val_auc |   ieee39_val_auc |   ieee118_val_auc |
|:--------------|----------------:|-----------------:|-----------------:|------------------:|
| Drop_D2       |          0.7293 |           0.855  |           0.6063 |            0.7266 |
| Downweight_D2 |          0.7145 |           0.8449 |           0.5846 |            0.714  |
| D1_alone      |          0.7124 |           0.7948 |           0.596  |            0.7464 |
| D3_alone      |          0.7107 |           0.8026 |           0.5765 |            0.753  |
| Original_PFIS |          0.6996 |           0.8326 |           0.5636 |            0.7025 |
| D4_alone      |          0.6485 |           0.8918 |           0.5991 |            0.4547 |
| D2_alone      |          0.5996 |           0.7188 |           0.4513 |            0.6288 |

## 8. Per-Grid Comparison (held-out test split)

| method                | grid    |   roc_auc |   pr_auc |     f1 |    tpr |    fpr |
|:----------------------|:--------|----------:|---------:|-------:|-------:|-------:|
| D1_alone              | ieee14  |    0.8422 |   0.5215 | 0.4615 | 0.4    | 0.0513 |
| D1_alone              | ieee39  |    0.6408 |   0.2476 | 0.2564 | 0.2083 | 0.0498 |
| D1_alone              | ieee118 |    0.6307 |   0.1727 | 0.0645 | 0.0476 | 0.0539 |
| D2_alone              | ieee14  |    0.8214 |   0.4657 | 0.3673 | 0.3    | 0.0513 |
| D2_alone              | ieee39  |    0.5404 |   0.1495 | 0.2105 | 0.1667 | 0.0498 |
| D2_alone              | ieee118 |    0.5292 |   0.1221 | 0.0645 | 0.0476 | 0.0539 |
| D3_alone              | ieee14  |    0.8484 |   0.5267 | 0.4906 | 0.4333 | 0.0513 |
| D3_alone              | ieee39  |    0.6561 |   0.2407 | 0.1622 | 0.125  | 0.0498 |
| D3_alone              | ieee118 |    0.6598 |   0.1791 | 0.125  | 0.0952 | 0.0539 |
| D4_alone              | ieee14  |    0.8889 |   0.6168 | 0.5185 | 0.4667 | 0.0513 |
| D4_alone              | ieee39  |    0.6026 |   0.1687 | 0.1111 | 0.0833 | 0.0498 |
| D4_alone              | ieee118 |    0.416  |   0.098  | 0.0645 | 0.0476 | 0.0539 |
| Original_PFIS         | ieee14  |    0.8815 |   0.5881 | 0.5455 | 0.5    | 0.0513 |
| Original_PFIS         | ieee39  |    0.6333 |   0.2172 | 0.2105 | 0.1667 | 0.0498 |
| Original_PFIS         | ieee118 |    0.5897 |   0.1417 | 0.0645 | 0.0476 | 0.0539 |
| Retuned_PFIS[Drop_D2] | ieee14  |    0.8894 |   0.6057 | 0.5714 | 0.5333 | 0.0513 |
| Retuned_PFIS[Drop_D2] | ieee39  |    0.6654 |   0.2498 | 0.2564 | 0.2083 | 0.0498 |
| Retuned_PFIS[Drop_D2] | ieee118 |    0.6091 |   0.1569 | 0.0645 | 0.0476 | 0.0539 |

## 9. Macro Comparison (mean across 3 grids, test split)

| method                |   roc_auc |   pr_auc |     f1 |    tpr |    fpr |
|:----------------------|----------:|---------:|-------:|-------:|-------:|
| D1_alone              |    0.7046 |   0.3139 | 0.2608 | 0.2187 | 0.0516 |
| D2_alone              |    0.6303 |   0.2458 | 0.2141 | 0.1714 | 0.0516 |
| D3_alone              |    0.7214 |   0.3155 | 0.2592 | 0.2179 | 0.0516 |
| D4_alone              |    0.6358 |   0.2945 | 0.2314 | 0.1992 | 0.0516 |
| Original_PFIS         |    0.7015 |   0.3157 | 0.2735 | 0.2381 | 0.0516 |
| Retuned_PFIS[Drop_D2] |    0.7213 |   0.3375 | 0.2975 | 0.2631 | 0.0516 |

Retuned PFIS macro ROC-AUC 0.7213 vs. Original PFIS 0.7015 (+0.0198); PR-AUC +0.0218; F1 +0.0240. Retuned PFIS beats Original PFIS on ROC-AUC on **all 3 grids individually** (Section 8), not just in aggregate.

## 10. Phase 7 Robustness Check

Retuned weights applied to Phase 7's already-trained adaptive-attacker checkpoints (inference/forward-pass only, no retraining, `attacks/checkpoints/phase7/*_final.pt` unmodified) across all 3 grids x 5 mu values:

| grid    |    mu |   original_pfis_auc |   retuned_pfis_auc |
|:--------|------:|--------------------:|-------------------:|
| ieee14  | 0     |              0.857  |             0.8728 |
| ieee14  | 0.001 |              0.8811 |             0.8971 |
| ieee14  | 0.01  |              0.8951 |             0.9063 |
| ieee14  | 0.1   |              0.8809 |             0.891  |
| ieee14  | 1     |              0.9057 |             0.911  |
| ieee39  | 0     |              0.5985 |             0.6372 |
| ieee39  | 0.001 |              0.595  |             0.6294 |
| ieee39  | 0.01  |              0.6277 |             0.6581 |
| ieee39  | 0.1   |              0.6115 |             0.6331 |
| ieee39  | 1     |              0.6006 |             0.6201 |
| ieee118 | 0     |              0.6463 |             0.6691 |
| ieee118 | 0.001 |              0.5645 |             0.5786 |
| ieee118 | 0.01  |              0.5671 |             0.6165 |
| ieee118 | 0.1   |              0.6295 |             0.6524 |
| ieee118 | 1     |              0.4975 |             0.5109 |

Retuned PFIS improved AUROC in **15/15** grid x mu combinations, including the most concerning case (IEEE118, mu=1.0: 0.497 -> 0.511), though that point remains barely above chance (0.5) -- retuning helps but does not fully close Phase 7's IEEE118 gap.

## 11. Certificate Comparison

| Grid | Original Status | Original Flagged Rate | Retuned Status | Retuned Flagged Rate |
|---|---|---|---|---|

| IEEE14 | SUSPICIOUS | 0.102 | SUSPICIOUS | 0.104 |
| IEEE39 | TRUSTED | 0.056 | TRUSTED | 0.058 |
| IEEE118 | TRUSTED | 0.053 | TRUSTED | 0.056 |

Certificate status (TRUSTED/SUSPICIOUS/POISONED) is **unchanged** on all 3 grids -- the coarse flagged-rate threshold is self-calibrated to ~5% on the clean subset regardless of fusion weights, so it does not surface the finer-grained AUROC improvement measured in Sections 8-10. The improvement is real (better ranking of triggered vs. clean samples) but does not change the certificate's current threshold-based bucket.

## 12. Limitations

- Validation/test splits are small (188-225 val, 188-225 test samples per grid; 21-30 triggered positives per split) -- individual-grid AUROC estimates carry real sampling noise; the macro (3-grid) average is more stable than any single grid's number.
- The grid-search optimum favored D1=0 entirely (weight on D3+D4 only), which stands in tension with Phase 5/6's narrative of D1 as the "primary signal." The top-10 grid-search rows form a stable plateau agreeing on "no D2", so this is unlikely to be pure noise, but the specific D1=0 point was NOT selected as final (Section 5's tolerance rule preferred Drop_D2, which keeps D1 at 0.4375) -- this tension is flagged, not resolved, and is worth a dedicated follow-up.
- Certificate thresholds (`FLAGGED_RATE_TRUSTED_MAX`, `FLAGGED_RATE_POISONED_MIN`) were reused completely unchanged (Section 11); no recalibration was attempted this phase.
- Detection delay is a per-federated-round property of training, independent of PFIS fusion weights -- not recomputed here; Phase 5's `evaluation_summary.csv` values still apply.

## 13. Final Selected PFIS

`PFIS_retuned = 0.4375*D1_norm + 0.0000*D2_norm + 0.3125*D3_norm + 0.2500*D4_norm` (i.e. Drop D2, redistribute its 0.20 mass proportionally to D1/D3/D4's original weights). `physbdd/pfis.py`'s `WEIGHTS` constant was left unmodified -- this is a separate, additive Phase 8 result, not a silent change to Phase 5's code.

## 14. Conclusion

Dropping D2 from the PFIS fusion (Drop_D2 strategy) improves macro test-split ROC-AUC from 0.702 to 0.721, wins on all 3 grids individually, and also improves AUROC against every one of Phase 7's 15 adaptive-attacker checkpoints (grid x mu) without requiring any retraining. This directly confirms Phase 6.2's ablation finding (D2 net-negative) using an independent methodology (held-out weight retuning vs. leave-one-out ablation) and shows the fix also helps against Phase 7's adaptive threat, though it does not fully solve IEEE118's worst case (mu=1.0 AUROC rises from 0.497 to 0.511 -- still near chance). Certificate-level TRUSTED/SUSPICIOUS/POISONED status is unaffected, since that decision uses a coarse, self-calibrated threshold rather than raw AUROC.
