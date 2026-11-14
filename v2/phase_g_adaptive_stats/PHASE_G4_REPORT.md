# Phase G4 — Statistics: Report

Adds bootstrap confidence intervals and a properly cross-checked paired significance test to Phase D's point-estimate AUROC comparisons. Zero new training/inference -- reuses Phase D's already-computed per-sample scores (`reports/v2_phase_d_detectors/{grid}_pooled_scores.csv`), reproducing Phase D's exact train/test run-id split so every number here is on the identical test rows Phase D reported.

## A real bug, caught by the cross-check and fixed before trusting any result

The DeLong implementation (Sun & Xu 2014 fast algorithm) initially computed midranks on the full score array in its original sample order, then sliced `tz[:, :m]` assuming the first `m` entries were the positive-labeled samples -- true only if the array happens to be pre-grouped [positives, negatives], which it was not. This silently grabbed the wrong samples' ranks for the AUC/variance formula.

**How it was caught**: the independent paired-bootstrap cross-check (built specifically so no single test's bug goes unnoticed, same discipline as the earlier adversarial-scar audit's multi-method verification) disagreed with DeLong's result on **all three grids** -- including disagreeing on the point estimate of the AUC difference itself, not just the p-value, which is the tell that this was an implementation bug rather than a legitimate DeLong-vs-bootstrap methodological difference (the two methods must agree on the point estimate; they only differ in how they estimate uncertainty around it).

**Fix**: group scores as `[positive_scores, negative_scores]` before computing midranks, matching the reference algorithm. **Added a permanent correctness guard**: DeLong's own AUC estimate is asserted to exactly match `sklearn.roc_auc_score` on the same data before any p-value is trusted -- this is what should have caught the bug directly, rather than relying on the bootstrap cross-check to surface it indirectly. After the fix, DeLong and bootstrap point estimates match exactly on all three grids, and p-values agree closely.

## Results (fused logistic score vs. its best standalone competitor, per grid)

| Grid | Best standalone | AUROC diff (fused − best) | DeLong p | Holm-adjusted p | Verdict |
|---|---|---|---|---|---|
| IEEE14 | D4 (0.891) | -0.0010 | 0.727 | 0.727 | **Not significant** -- fused and D4 are statistically indistinguishable |
| IEEE39 | D1 (0.681) | -0.1061 | 0.0004 | **0.0026** | **Significantly worse** -- a real, non-noise degradation |
| IEEE118 | D3 (0.645) | -0.0731 | 0.044 | 0.217 | Nominally "significant" uncorrected, but **does not survive Holm correction** across the 6 feature comparisons |

Full bootstrap 95% CIs for every standalone feature and the fused score, per grid, are in `reports/v2_phase_g_adaptive_stats/g4_statistics_summary.json`.

## What this adds to Gate D's conclusion

Gate D (Phase D) found fusion doesn't beat the best standalone component on any grid, as point estimates. This phase adds: on IEEE39, that gap is **statistically significant**, not a coincidence of one sample draw -- fusion is a genuine step backward there. On IEEE118, the apparent gap is **not statistically distinguishable from noise once properly corrected for multiple comparisons** -- a more honest, weaker claim than the raw p-value would suggest. On IEEE14, fusion and the best standalone are **genuinely tied**, not fusion narrowly losing.

## Honest scope note: "seed variance"

The guide's G4 spec also asks for seed-to-seed training variance (multiple training seeds per configuration). This project has trained everything single-seed (`SEED=42`) throughout, including every Phase B/C/D checkpoint this analysis is built on. The bootstrap CIs above quantify **sampling variance in the evaluation set** (resampling which test rows are scored), not **training variance** (how much results would change if the model were retrained with a different seed) -- these are different sources of uncertainty, and only the former is addressed here. True seed variance would require retraining multiple seeds per configuration across Phase B/C, which has not been done and is stated as an open item, not conflated with what the bootstrap CIs actually measure.
