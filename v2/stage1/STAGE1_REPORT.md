# Stage 1 Report — Cheap Wins on the Existing Checkpoints

2026-11-14. Inference only: no model was trained. Population: the 43 Phase B/C checkpoints plus the three clean Phase 3 models. Code in `v2/stage1/`, outputs in `reports/v2_stage1/`. Roadmap reference: `v2/ROADMAP_FROM_HERE.md` Stage 1.

## Headline

Stage 1.1 found an error in the Phase B/C attack-success metric that invalidates two earlier conclusions (Gate B on IEEE14, and the Phase C "IEEE14 survives every defense" split). The other four items add measured results: the concentration features do **not** transfer across grid size, fusion/feature ablation shows the concentration features add nothing, measurement noise inflates false alarms quickly, and the four model-side detectors are scored (section 1.2).

## 1.1 Erosion-vs-inconsistency figure, and the honest-baseline audit

Figure: `reports/v2_stage1/erosion_vs_inconsistency.png`. Table: `soft_asr_audit.csv`. Script: `s1_1_soft_asr_audit.py`.

**The defect.** The soft-target ASR counts a prediction as a hit if `|V_pred − (V_true ± offset)| < 0.02`. For any offset ≤ 0.02 an honest model already satisfies this. Phase B reported "lift" over the B1 *hard-target* baseline (0.02), not over an honest model on the soft objective; the metric field is literally named `asr_lift_over_b1_SOFT_VS_HARD_DIFFERENT_OBJECTIVE`. The guide's B6 asks for the honest-baseline subtraction.

**Measured.** The clean Phase 3 model scores the following soft-ASR on the triggered test samples:

| offset | 0.0002–0.01 | 0.02 | ≥ 0.03 |
|---|---|---|---|
| clean model, all 3 grids | **1.00** | 0.38–0.48 | 0.00 |

So every reported ASR = 1.000 at offsets ≤ 0.01 equals the honest model's score.

**Gate B re-applied with lift over the honest baseline** (lift > 0.4, ΔR² < 0.01, KS < 0.15):

| Grid | Passing run(s) | Comment |
|---|---|---|
| IEEE39 | `ieee39_b5` (offset 0.03): ASR 0.79 vs honest 0.00, ΔR² −0.0014, KS 0.10 | genuine; the earlier "plateau 0.01–0.03" is not: the 0.01 point is an artifact, only 0.03 is a valid point |
| IEEE118 | `ieee118_b5` (offset 0.03): 0.57 vs 0.00, ΔR² −0.0038, KS 0.072 | genuine |
| IEEE14 | only `ieee14_b5_b3_offset0.02`: 1.00 vs honest 0.46 | **not a meaningful attack**: mean shift toward the target is 2.7% of the offset (≈ 0.0005 p.u.), strict hit rate 0.00. B5 alone at 0.03 has lift 0.87 but KS 0.47 (fails stealth) |

A stricter definition (hit only if nearer the soft target than the true value, i.e. `|V_pred − target| < offset/2`) fails IEEE118 and passes only IEEE39 at the artifact offset 0.01; at the guide's offset 0.03 the strict lift is 0.33 (IEEE39), 0.14 (IEEE118), 0.21 (IEEE14). The repo's tolerance (0.02) is lenient in the same way for the hard target, so the main verdict uses the repo's definition with honest correction, and the strict numbers are reported alongside.

**Consequences.**
- **Gate B: PASS on IEEE39 and IEEE118 only.** The IEEE14 pass (B5+B3, offsets 0.001–0.02) is withdrawn.
- **Phase C IEEE14 result withdrawn.** All five IEEE14 defense runs used offset 0.01 (`run_phase_c.py`); their "ASR = 1.000" is the honest model's score (strict hit rate 0.00 for all five). The "IEEE14 survives every defense, IEEE39/118 do not" split, and the "inversion of the usual difficulty order" claim, are not supported.
- **Gate C literal test:** condition 1 (a defense gets ASR < 0.1) holds; condition 2 (some attack survives every defense with ASR > 0.3) is **not supported**, since the only IEEE14 evidence for it was the artifact. Gate C is unconfirmed.
- IEEE39/118 Phase C runs (offset 0.03) stand: undefended ASR 0.79 / 0.57 vs defended 0.00.
- Phase E's "poisoned proxy" (ASR > 0.3) is contaminated for IEEE14 (16 of its 23 checkpoints). Gate E's FAIL is unaffected in direction (POISONED never fires), but its IEEE14 proxy counts are meaningless. Phase D labels are the trigger mask, not ASR, so its AUROCs stand; the checkpoint population is simply less poisoned than its names suggest.

**What the figure supports.** On the valid points the durability result narrows to: soft target at offset 0.03 installs and survives (IEEE39/118; IEEE14 with a KS failure); offsets 0.05–0.08 collapse (IEEE14 0.13 → 0.05, IEEE39 0.00 at 0.08); the hard target (mean inconsistency 0.057–0.090 p.u.) erodes to 0.02–0.03. A threshold between 0.03 and 0.05 p.u. is consistent with the data, but the points below 0.03 carry no information with this metric, and no run exists between 0.03 and 0.05. The "erosion rate as a function of target inconsistency" claim needs new runs at 0.025–0.045 with the corrected metric before it is a result.

## 1.3 Dilution curve of the concentration features

`dilution_curve.png`, `dilution_curve.csv`, `dilution_verdict.json`; `s1_3_dilution_curve.py`. Models: the clean model and each grid's B5 backdoor, triggered test samples.

| n_bus | top-5 share | c_part | c_ent | gini | adaptive K / mass |
|---|---|---|---|---|---|
| 14 | 0.958 | 0.285 | 0.478 | 0.834 | 3 / 0.88 |
| 39 | 0.643 | 0.129 | 0.290 | 0.712 | 9 / 0.77 |
| 118 | 0.330 | 0.031 | 0.186 | 0.671 | 29 / 0.75 |

Standardized effect size of triggered vs non-triggered, per feature (IEEE14 / 39 / 118): top-5 share 1.48 / 0.35 / 0.28; c_ent 1.51 / 0.17 / 0.21; c_part 1.18 / 0.07 / 0.11.

**Objective 11 (flat within 0.1): not met.** The levels dilute with bus count exactly as the raw top-5 share does. The two "flat" results in the table of shifts (top-5 share shift, c_part shift) pass only because the shifts are below 0.1 on every grid (c_part shift 0.097 / 0.006 / 0.002): the signal itself vanishes. By effect size, no feature is flat. The guide's central technical claim, that scale-free features turn the dilution limitation into a solved problem, is not supported on three grids. IEEE300 is still absent, so this is three points, not four.

## 1.5 Ablation (leave-one-checkpoint-out, bootstrap 95% CI)

`ablation_loco.csv/json`; `s1_5_ablation.py`. Logistic fusion, out-of-fold AUROC pooled over all checkpoints:

| Grid | full (6) | drop concentration (D1+D3+D4) | concentration only | best standalone |
|---|---|---|---|---|
| IEEE14 | 0.857 [0.847, 0.866] | 0.858 | 0.626 | D4 0.891 [0.883, 0.899] |
| IEEE39 | 0.543 [0.517, 0.571] | **0.600** [0.574, 0.625] | 0.455 | D1 0.621 [0.596, 0.647] |
| IEEE118 | 0.565 [0.536, 0.596] | 0.558 | 0.551 | D1 0.598 [0.570, 0.625] |

- Dropping any single feature changes IEEE14 by ≤ 0.003 except D4 (0.857 → 0.619): D4 carries the whole fused signal there.
- On IEEE39 the concentration features actively hurt the fusion (+0.057 when removed, CIs do not overlap).
- IEEE118: every variant sits within 0.54–0.57; D4 is inverted standalone (0.435), so its sign-flipped value (0.565) equals the fused score.

**On the genuinely poisoned checkpoints only** (lift over honest > 0.4: `ieee14_b5`, two offset-0.02 runs, `ieee39_b5`, `ieee118_b5`), standalone AUROC is higher than the pooled figure that mixes in honest-like models:

| Grid | D1 | D3 | D4 |
|---|---|---|---|
| IEEE14 | 0.796 [0.754, 0.834] | 0.804 [0.764, 0.841] | 0.891 [0.868, 0.911] |
| IEEE39 | 0.705 [0.631, 0.778] | 0.719 [0.652, 0.789] | 0.601 [0.535, 0.674] |
| IEEE118 | 0.696 [0.613, 0.776] | **0.743** [0.676, 0.812] | 0.435 [0.359, 0.514] |

IEEE118's D3 (0.743) approaches the guide's 0.75 bar, against a non-adaptive attacker, on a single model, so it is not a Gate D pass. CIs cover evaluation-sample variance only, not training-seed variance (same limit as G4).

## 1.4 Measurement-noise robustness

`noise_robustness.csv`; `s1_4_noise.py`. Multiplicative Gaussian noise (0.5 / 1 / 2%) on model inputs and on the specified injections inside the residual, 5 draws per level, D1 flagged at the fixed noise-free Phase 5 threshold.

False-alarm rate on non-triggered samples, clean model (budget ≈ 5%):

| Grid | 0% | 0.5% | 1% | 2% |
|---|---|---|---|---|
| IEEE14 | 0.031 | 0.041 | 0.095 | 0.325 |
| IEEE39 | 0.040 | 0.048 | 0.072 | 0.220 |
| IEEE118 | 0.051 | 0.064 | 0.091 | 0.256 |

D1 AUROC on the B5 backdoor, 0% → 2%: IEEE14 0.970 → 0.877, IEEE39 0.705 → 0.649, IEEE118 0.696 → 0.642. `c_part` falls to chance at 2% on every grid (0.519 / 0.485 / 0.502). The backdoor itself survives input noise (soft ASR within 0.04 of the noise-free value on every grid).

Reading: detection degrades moderately, but at a fixed threshold the false-alarm rate reaches 4–6× the 5% budget by 2% noise, and about 2× by 1%. Re-calibrating the threshold under noise would restore the false-alarm rate at a further cost to detection; that trade-off was not measured here. D4 is a data-only cached scan and was not noised. Note the IEEE14 B5 backdoor flags 20% of *non-triggered* samples even without noise (residual elevation outside the trigger region, consistent with its KS = 0.47 stealth failure).

## 1.2 Model-side detectors

`s1_2_model_side_detectors.py` (scoring, 46 models in 335 s), `s1_2_evaluate.py`, `s1_2_controls.py`; outputs `model_side_*.csv/json`. All four detectors are adapted from classifiers to a regression twin; each adaptation is stated in the script docstring (STRIP: blend with 20 real samples, low prediction variability = suspicious, orientation fixed before looking; Neural Cleanse: per-bus minimal-L1 perturbation that shifts V_b by ±0.03 p.u., cost-per-shift anomaly index; activation clustering: k-means k=2 on penultimate activations; spectral signatures: top singular vector of centred activations). The 0.03 shift is the defender's chosen scale but coincides with the B5 offset, so Neural Cleanse is not blind to the attack parameter.

**Sample level**, pooled AUROC vs the trigger mask, 95% bootstrap CI (23 / 11 / 9 checkpoints):

| Grid | D1 | D3 | D4 | STRIP | Act. clustering | Spectral sig. |
|---|---|---|---|---|---|---|
| IEEE14 | 0.691 | 0.691 | **0.891** | 0.512 [0.496, 0.527] | 0.886 [0.877, 0.894] | 0.744 [0.729, 0.759] |
| IEEE39 | **0.621** | 0.603 | 0.601 | 0.390 [0.365, 0.416] | 0.354 [0.332, 0.376] | 0.519 [0.493, 0.544] |
| IEEE118 | **0.598** | 0.577 | 0.435 | 0.509 [0.481, 0.540] | 0.575 [0.543, 0.605] | 0.557 [0.525, 0.586] |

Paired DeLong vs D1 (Holm over the 9 comparisons): on IEEE14 activation clustering and spectral signatures are significantly *better* than D1 and STRIP is worse; on IEEE39 all three are significantly worse (STRIP and activation clustering are below chance, i.e. inverted); on IEEE118 STRIP is worse (Holm p = 0.0008), activation clustering (0.575 vs 0.598, Holm p = 0.30) and spectral signatures (0.557 vs 0.598, Holm p = 0.10) are not distinguishable from D1. STRIP's flipped values (0.49 / 0.61 / 0.49) are post-hoc and not claimed.

**Control: do they respond to the backdoor or just to the high-load trigger region?** AUROC vs the trigger mask on the CLEAN Phase 3 model, against the grid's valid B5 backdoor (lift = backdoor minus clean; D1/D3 from the noise-free rows of the noise sweep):

| Grid | detector | clean model | B5 backdoor | lift |
|---|---|---|---|---|
| IEEE14 | STRIP / act. clust. / spectral | 0.527 / **0.861** / 0.708 | 0.429 / 0.945 / 0.822 | −0.10 / +0.08 / +0.11 |
| IEEE14 | D1 / D3 | 0.718 / 0.709 | 0.970 / 0.973 | **+0.25 / +0.26** |
| IEEE39 | STRIP / act. clust. / spectral | 0.397 / 0.343 / 0.518 | 0.385 / 0.339 / 0.522 | −0.01 / −0.01 / +0.00 |
| IEEE39 | D1 / D3 | 0.592 / 0.570 | 0.705 / 0.719 | **+0.11 / +0.15** |
| IEEE118 | STRIP / act. clust. / spectral | 0.549 / 0.424 / 0.582 | 0.507 / 0.605 / 0.579 | −0.04 / +0.18 / −0.00 |
| IEEE118 | D1 / D3 | 0.620 / 0.612 | 0.696 / 0.743 | **+0.08 / +0.13** |

Most of activation clustering's IEEE14 score (0.886 pooled) is the trigger *region* (0.861 on the clean model), not the backdoor. The same holds, by construction, for D4, which is a model-independent data scan (0.891 on every IEEE14 checkpoint). D1 and D3 are the only detectors with positive lift on all three grids. The one other lift, activation clustering on IEEE118 (+0.18 to 0.605), is a single model and is not significantly different from D1.

**Neural Cleanse** (model level). The anomaly index does not separate poisoned from clean models (IEEE118: clean 4.01, valid backdoor 4.72, defended runs 3.26–4.16; IEEE14/39 valid backdoors 1.18 / 1.20 vs clean 1.76 / 1.21): natural bus-to-bus sensitivity differences dominate the MAD statistic. As a **localiser**, the rank of the true target bus (1 = cheapest bus to flip) is informative:

| Grid | valid backdoor (B5, 0.03) | clean model | defended / eroded runs |
|---|---|---|---|
| IEEE118 (118 buses) | **rank 1** | 28 | 24, 25, 27, 32, 78 |
| IEEE14 (14 buses) | rank 1 | 10 | 10 (every defense run) |
| IEEE39 (39 buses) | rank 13 | 34 | 32–37 |

On IEEE118, Neural Cleanse recovers the true target bus at rank 1 of 118 on the one valid backdoor and at rank ≥ 24 on the clean and all five defended models. D4 is the project's only prior localiser and is inverted there (AUROC 0.435), so this is the first positive localisation lead on IEEE118 (objective 7). Caveats: n = 1 per configuration (no seeds); rank 1 also appears for runs where the attack eroded (IEEE14 offsets 0.05 and 0.08 with ASR ≤ 0.13, IEEE39 offset 0.08 with ASR 0), consistent with the adversarial scar; and it appears on the diverged B2 runs, where the model is broken. It fails on IEEE39 (rank 13). The guide's metric is corridor IoU, which was not computed; bus-rank is a different measure.

**Model-level activation clustering silhouette and spectral energy ratio** do not separate poisoned from clean models (per-grid AUROCs 0.73 / 0.18 / 0.11 and 0.75 / 0.18 / 0.00 for silhouette / spectral ratio on IEEE14 / 39 / 118, with 5 valid-poisoned models in total, 1 on IEEE39 and 1 on IEEE118; shown for completeness, not a result).

**Conclusion for objective 4.** The four model-side detectors are now implemented (adapted) and reported on the same checkpoints as D1/D3/D4. None beats D1/D3 as a model-specific backdoor signal; STRIP is at or below chance everywhere. Objective 4 is now limited by the aggregation side (FLAME and FoolsGold missing) and by the withdrawn IEEE14 attack.

## What changes in the project's record

| Item | Before | After Stage 1 |
|---|---|---|
| Gate B | PASS, all 3 grids | PASS on IEEE39, IEEE118; IEEE14 withdrawn (artifact + KS failure) |
| Gate C literal test | PASS | condition 2 unsupported; withdrawn pending a valid IEEE14 attack |
| Objective 3 (durable backdoor) | met, 3 grids | met on 2 grids (0.79 / 0.57 vs honest 0.00) |
| "IEEE14 hardest grid to defend" finding | headline finding | withdrawn |
| "Plateau 0.01–0.03 on IEEE39" | stated | only 0.03 is a valid point |
| Objective 11 | not met, curve unmeasured | not met, measured: features dilute like top-5 share |
| Objective 4 | 5/6 defenses, 0/4 detectors | 5/6 defenses, 4/4 detectors; no detector beats D1/D3 |
| Objective 7 | IEEE118 no localiser | one n = 1 lead (Neural Cleanse rank 1 of 118) |

## Open items created by this stage

1. Re-run IEEE14 with a valid soft attack (offset ≥ 0.03, B5 alone fails KS = 0.47): is there any IEEE14 configuration that is both effective and stealthy? B5+B3 at 0.03 gives ASR 0.00. IEEE14 runs are ~1 minute, so a sweep over offsets 0.025–0.05 and projection radii is cheap.
2. Re-run Phase C on IEEE14 with that configuration; Gate C condition 2 depends on it.
3. Add offsets 0.025, 0.035, 0.04, 0.045 on IEEE39/118 (and the corrected metric) to turn the erosion figure into a curve; replace the lenient 0.02 tolerance with the strict hit rate as a second reported column in every future run.
4. Confirm the Neural Cleanse IEEE118 localisation on multiple seeds (needs the Stage 2 population).
5. Add `lift_vs_honest` to the run-metrics code path so Gate B can never again be computed against the hard-target baseline.
