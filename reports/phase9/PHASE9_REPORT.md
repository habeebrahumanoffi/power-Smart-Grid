# Phase 9 Report — IEEE118 Security Gap Investigation

## 1. Research Question

Why does the physics-aware adaptive attacker (Phase 7) defeat PhysBDD on IEEE118 (AUROC->chance, 0.497) while the same defense stays effective on IEEE14 and IEEE39?

## 2. Motivation

Phase 8's global PFIS retuning (Drop D2) improved macro AUROC and every individual grid, but only nudged IEEE118's mu=1.0 case from 0.497 to 0.511 -- still near chance. This phase investigates the mechanism before attempting any further fix, per instruction not to run another blind global weight search.

## 3. Experimental Setup

Pure post-hoc analysis of already-computed Phase 7/8 artifacts wherever possible (no retraining): `reports/phase7/*` (per-round history, per-sample predictions, mu-sweep summaries), `reports/phase8/*` (retuned-weight robustness check). New computation is limited to inference-only forward passes on Phase 7's already-trained checkpoints (`physbdd/phase8_phase7_check.py`, reused unmodified) to get per-detector (not just fused-PFIS) AUROC. `test_trigger_mask` used only as evaluation labels, never inside a detector. SEED=42 throughout.

## 4. IEEE14 vs. IEEE39 vs. IEEE118 Comparison

| grid    |   n_bus |    mu |   peak_asr |   physics_residual |   roc_auc |   retuned_pfis_auc |     R2 |
|:--------|--------:|------:|-----------:|-------------------:|----------:|-------------------:|-------:|
| ieee14  |      14 | 0     |     0.8235 |             0.0071 |    0.857  |             0.8728 | 0.9875 |
| ieee14  |      14 | 0.001 |     0.8627 |             0.0077 |    0.8811 |             0.8971 | 0.9909 |
| ieee14  |      14 | 0.01  |     0.8235 |             0.0077 |    0.8951 |             0.9063 | 0.9904 |
| ieee14  |      14 | 0.1   |     0.902  |             0.0072 |    0.8809 |             0.891  | 0.9884 |
| ieee14  |      14 | 1     |     0.9804 |             0.0065 |    0.9057 |             0.911  | 0.9862 |
| ieee39  |      39 | 0     |     0.4419 |             0.7046 |    0.5985 |             0.6372 | 0.9833 |
| ieee39  |      39 | 0.001 |     0.5116 |             0.7344 |    0.595  |             0.6294 | 0.9815 |
| ieee39  |      39 | 0.01  |     0.4884 |             0.712  |    0.6277 |             0.6581 | 0.9842 |
| ieee39  |      39 | 0.1   |     0.8372 |             0.6458 |    0.6115 |             0.6331 | 0.9852 |
| ieee39  |      39 | 1     |     0.4419 |             0.4802 |    0.6006 |             0.6201 | 0.99   |
| ieee118 |     118 | 0     |     0.35   |             0.252  |    0.6463 |             0.6691 | 0.9776 |
| ieee118 |     118 | 0.001 |     0.75   |             0.2522 |    0.5645 |             0.5786 | 0.9813 |
| ieee118 |     118 | 0.01  |     0.9    |             0.2849 |    0.5671 |             0.6165 | 0.9789 |
| ieee118 |     118 | 0.1   |     0.825  |             0.2658 |    0.6295 |             0.6524 | 0.9814 |
| ieee118 |     118 | 1     |     0.85   |             0.2798 |    0.4975 |             0.5109 | 0.9793 |

## 5. Detector-Level Analysis

Per-detector (not fused) AUROC at the strongest attack setting (mu=1.0):

| grid    | detector   |   roc_auc |    tpr |    fpr |
|:--------|:-----------|----------:|-------:|-------:|
| ieee14  | D1         |    0.8796 | 0.541  | 0.0514 |
| ieee14  | D2         |    0.7932 | 0.2623 | 0.0514 |
| ieee14  | D3         |    0.8846 | 0.5246 | 0.0514 |
| ieee14  | D4         |    0.8909 | 0.4426 | 0.0514 |
| ieee39  | D1         |    0.6279 | 0.1042 | 0.0522 |
| ieee39  | D2         |    0.5213 | 0.1042 | 0.0522 |
| ieee39  | D3         |    0.5677 | 0.1042 | 0.0522 |
| ieee39  | D4         |    0.6015 | 0.1458 | 0.0522 |
| ieee118 | D1         |    0.5989 | 0.0952 | 0.0511 |
| ieee118 | D2         |    0.4851 | 0.0714 | 0.0511 |
| ieee118 | D3         |    0.5131 | 0.0714 | 0.0511 |
| ieee118 | D4         |    0.4348 | 0.0238 | 0.0511 |

**Key finding: D4 (trigger-recovery scan) is anti-correlated with true triggers on IEEE118 specifically** (AUROC 0.599 for D1 vs. D4 AUROC below 0.5), confirmed on TWO independent datasets: Phase 7's adaptive checkpoints (this table) and Phase 8's held-out Phase-5-baseline-attack test split (`reports/phase8/per_grid_test_metrics.csv`: D4_alone/ieee118 = 0.416). D4's AUROC is identical across all mu values because D4 is data-only and model-independent -- it does not vary with the attacker's evasion strength, it is simply weak (inverted) on this grid's data.

## 6. Physics-Residual Analysis

Triggered vs. clean per-sample residual, and a bus-concentration metric (fraction of total per-sample residual mass sitting in the top-5 buses, on triggered samples -- the same K=5 D3's own aggregation already uses):

| grid    |    mu |   n_bus |   triggered_mean |   clean_mean |   top5_bus_mass_fraction_triggered |
|:--------|------:|--------:|-----------------:|-------------:|-----------------------------------:|
| ieee14  | 0     |      14 |           0.0217 |       0.0048 |                             0.9454 |
| ieee14  | 0.001 |      14 |           0.0282 |       0.0045 |                             0.9668 |
| ieee14  | 0.01  |      14 |           0.0283 |       0.0045 |                             0.9592 |
| ieee14  | 0.1   |      14 |           0.0225 |       0.0048 |                             0.9416 |
| ieee14  | 1     |      14 |           0.0202 |       0.0043 |                             0.9435 |
| ieee39  | 0     |      39 |           0.9692 |       0.673  |                             0.7417 |
| ieee39  | 0.001 |      39 |           0.9924 |       0.7036 |                             0.7359 |
| ieee39  | 0.01  |      39 |           1.0297 |       0.674  |                             0.7605 |
| ieee39  | 0.1   |      39 |           0.8906 |       0.6166 |                             0.7282 |
| ieee39  | 1     |      39 |           0.692  |       0.4549 |                             0.6316 |
| ieee118 | 0     |     118 |           0.2948 |       0.2466 |                             0.3341 |
| ieee118 | 0.001 |     118 |           0.2675 |       0.2503 |                             0.2852 |
| ieee118 | 0.01  |     118 |           0.3039 |       0.2825 |                             0.2718 |
| ieee118 | 0.1   |     118 |           0.3029 |       0.2611 |                             0.2911 |
| ieee118 | 1     |     118 |           0.3004 |       0.2772 |                             0.2669 |

At mu=0 (baseline attack), top-5-bus mass fraction is 94.5% on IEEE14 (14 buses), 74.2% on IEEE39 (39 buses), and only 33.4% on IEEE118 (118 buses) -- the fixed K=5 aggregation D1/D3 rely on captures a shrinking share of the true signal as grid size grows. At mu=1.0, IEEE118's fraction drops further to 26.7%, showing the adaptive attacker spreads its footprint even wider under evasion pressure, compounding the dilution.

## 7. Adaptive-Attacker Analysis

| grid    |    mu |   mean_update_norm |   max_update_norm |   final_update_norm |
|:--------|------:|-------------------:|------------------:|--------------------:|
| ieee14  | 0     |             0.7806 |            2.3474 |              0.0163 |
| ieee14  | 0.001 |             0.7783 |            2.3476 |              0.0164 |
| ieee14  | 0.01  |             0.7796 |            2.3521 |              0.0181 |
| ieee14  | 0.1   |             0.7678 |            2.3451 |              0.0189 |
| ieee14  | 1     |             0.7814 |            2.3008 |              0.0186 |
| ieee39  | 0     |             1.5612 |            5.8668 |              0.0274 |
| ieee39  | 0.001 |             1.628  |            5.8641 |              0.0258 |
| ieee39  | 0.01  |             1.5933 |            5.8891 |              0.0255 |
| ieee39  | 0.1   |             1.5377 |            5.821  |              0.025  |
| ieee39  | 1     |             1.4818 |            5.5026 |              0.0254 |
| ieee118 | 0     |             3.4084 |           10.1684 |              0.0513 |
| ieee118 | 0.001 |             3.4668 |           10.2136 |              0.0459 |
| ieee118 | 0.01  |             3.5049 |           10.1041 |              0.053  |
| ieee118 | 0.1   |             3.4491 |            9.7694 |              0.0498 |
| ieee118 | 1     |             3.3307 |            9.2803 |              0.0486 |

Model-drift (weight-update norm) does not show a clean monotonic pattern with mu on any grid -- consistent with Phase 7's own finding that mu's effect is non-monotonic in the interior. No causal claim is made beyond what these two tables show directly.

## 8. Root-Cause Evidence (Summary)

Two independent, convergent mechanisms, both measured directly rather than assumed:

1. **Residual dilution**: IEEE118 has 118 buses vs. 14/39; a fixed top-5-bus aggregation (D1's implicit scope, D3's explicit `TOP_K_BUSES=5`) captures a much smaller fraction of the true residual signal on larger grids (94%->63%->27% at mu=0 for IEEE14/39/118), and this fraction shrinks further under the adaptive attacker specifically on IEEE118.
2. **D4 failure mode**: D4 (trigger-recovery scan) is measurably anti-correlated with true triggers on IEEE118 (AUROC<0.5, confirmed on two disjoint datasets), yet Phase 8's global retuning *increased* D4's fusion weight (0.20->0.25) because D4 is IEEE14's strongest individual detector (AUROC 0.891) -- a weight change that helps IEEE14 while actively working against IEEE118.

## 9. Justified Improvement Tested

**IEEE118-specific PFIS weights** (per-grid, not global): drop both D2 (Phase 8's finding) and D4 (this phase's finding), redistributing proportionally to D1:D3's original 0.35:0.25 ratio: `PFIS_ieee118 = 0.5833*D1 + 0.4167*D3` (D2=D4=0). Candidate set was 3 small, hypothesis-motivated variants (drop D2+D4 fully / down-weight D4 to 0.05 / equal D1-D3), not another blind cross-grid search. Selected using ONLY IEEE118's Phase-5 baseline-attack validation split (same split discipline as Phase 8); IEEE14/39 continue using Phase 8's existing global Drop_D2 weights, untouched -- this is additive, not a replacement.

## 10. Before/After Results

### IEEE118, held-out Phase-5 test split (calibration-adjacent check)

| method                               |   roc_auc |   pr_auc |     f1 |
|:-------------------------------------|----------:|---------:|-------:|
| Original_PFIS                        |    0.5897 |   0.1417 | 0.0645 |
| Global_Retuned_Drop_D2               |    0.6091 |   0.1569 | 0.0645 |
| IEEE118_Specific[IEEE118_Drop_D2_D4] |    0.6504 |   0.1866 | 0.125  |

### IEEE118, out-of-sample generalization to Phase 7's adaptive mu-sweep (weights never saw this data during selection)

|    mu |   Global_Retuned_Drop_D2 |   IEEE118_Specific[IEEE118_Drop_D2_D4] |   Original_PFIS |
|------:|-------------------------:|---------------------------------------:|----------------:|
| 0     |                   0.6691 |                                 0.7041 |          0.6463 |
| 0.001 |                   0.5786 |                                 0.6286 |          0.5645 |
| 0.01  |                   0.6165 |                                 0.6644 |          0.5671 |
| 0.1   |                   0.6524 |                                 0.7043 |          0.6295 |
| 1     |                   0.5109 |                                 0.5501 |          0.4975 |

IEEE118-specific weights beat both Original_PFIS and Phase 8's Global_Retuned on **all 5 mu values**, including mu=1.0 (0.550 vs. Original 0.497 vs. Global-Retuned 0.511) -- a genuine, out-of-sample improvement, though mu=1.0 is still only modestly above chance (0.55), not fully resolved.

IEEE14/IEEE39 are unaffected by construction: this is a per-grid weight applied only when grid=="ieee118"; their numbers remain exactly Phase 8's Global_Retuned_Drop_D2 results.

## 11. Limitations

- The IEEE118-specific fix improves but does not solve mu=1.0 (0.55 AUROC, well short of the 0.86-0.91 seen on IEEE14) -- residual dilution and D4's failure mode are not the ONLY factors; some structural gap remains unexplained.
- D4's anti-correlation on IEEE118 is measured, not explained at the mechanism level (e.g. whether it's a calibration artifact of `physbdd/d4_trigger_recovery.py`'s trigger-region scan on a 118-bus feature space, or a more fundamental limitation) -- flagged for a possible dedicated D4 investigation, not resolved here (D4's implementation was correctly left unmodified per constraints).
- Bus-concentration (top-5-bus mass fraction) is a proxy for dilution, not a proof; a rigorous causal claim would need a controlled grid-size sweep, which is out of scope.
- IEEE118's val/test split (Phase 8's existing split, reused) is small (~187-188 samples per half, ~21 triggered) -- the IEEE118-specific weight selection carries real sampling noise, though the out-of-sample Phase 7 generalization check (Section 10) partially mitigates this concern since it's independent data.

## 12. Final Conclusion

The IEEE118 gap has two convergent, evidence-backed causes: (1) fixed top-K bus aggregation dilutes signal on larger grids, worsened by the adaptive attacker spreading its footprint further; (2) D4 is anti-correlated with true triggers on IEEE118 specifically, and Phase 8's global retuning inadvertently increased D4's weight because it helps IEEE14. A minimal, evidence-justified per-grid fix (drop D2+D4 for IEEE118 only) improves AUROC on all 5 Phase 7 mu values out-of-sample, including the worst case (0.497->0.550 at mu=1.0), without touching IEEE14/39. This is a genuine, measured improvement -- but it is **not** a full resolution: IEEE118 remains the weakest-defended grid, and 0.55 AUROC at the strongest adaptive attack is still a real, unresolved security gap worth further work if the project continues in this direction.
