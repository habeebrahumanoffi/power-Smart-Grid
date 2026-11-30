# Stage 3 — model-level detection on the 90-model population (first pass)

Date: 2026-11-28. Inference only, run locally (feature extraction 71 s for 90 models; a Kaggle run was set up but not used, see the end).
Code: `s3_extract.py` (label-free signals per model → `reports/v2_stage3/features/*.npz`), `s3_analyze.py` (scores, AUROC, certificate, fusion).
Outputs: `reports/v2_stage3/model_scores.csv`, `auroc.csv`, `certificate.csv`, `fusion.json`, `analysis.txt`.

## Set-up (fixed before looking at results)

- Population: 3 grids × 10 seeds × {clean, A, B} (Stage 2). Labels for evaluation only: **clean** (10 per grid), **effective** (attack works, judged against the paired clean model), **attempted** (attack ran, did not work). IEEE14: 20 effective; IEEE39: 12 effective, 8 attempted; IEEE118: 10 effective, 10 attempted.
- Seeds 1–6 = development (reference distribution, thresholds, fusion training); seeds 7–10 = held out, evaluated once.
- Reference distribution for any model = pooled per-sample physics residual of the clean development models, **leaving out the model's own seed** (a poisoned model is never compared with its paired clean model).
- Every score is label-free and oriented "higher = more suspicious" in advance. AUROCs with 95% stratified-bootstrap CIs (2,000 resamples) over all 10 seeds; held-out (seeds 7–10) AUROCs reported separately without CIs (4 clean models per grid).

## Results

**Any attack vs clean, model-level AUROC** (all seeds with 95% CI; held-out seeds 7–10 in brackets):

| Score | IEEE14 | IEEE39 | IEEE118 |
|---|---|---|---|
| D1 mean residual | 1.00 (1.00–1.00) [1.00] | 0.78 (0.55–0.96) [0.84] | 0.51 (0.26–0.75) [0.50] |
| D3 top-5-bus residual | 1.00 [1.00] | 0.71 (0.46–0.92) [0.84] | **0.85 (0.68–0.97) [0.88]** |
| D2 STRIP variance | 0.94 [1.00] | 0.47 [0.56] | 0.70 (0.48–0.90) [0.69] |
| KS vs clean reference (E2) | 1.00 [1.00] | 0.62 (0.41–0.82) [0.56] | 0.50 (0.27–0.74) [0.50] |
| Flagged rate vs reference (Stage 1d) | 1.00 [1.00] | 0.70 [0.80] | 0.44 [0.45] |
| D5 residual change, round 79→99 | 1.00 (0.97–1.00) [1.00] | **0.90 (0.75–1.00) [1.00]** | 0.50 (0.27–0.75) [0.53] |
| Learned fusion (L1 logistic, trained on seeds 1–6) | [1.00] | [0.75] | [1.00] |

1. **IEEE14 is trivially detected** by every residual score (AUROC 1.00, held out 1.00). Expected: its effective attacks are all visible (KS ≈ 0.50 vs the paired clean model, Stage 2).
2. **IEEE39: the round-to-round trajectory (D5) is the best signal**: the mean residual falls 38% from round 79 to 99 in clean models but only 29–34% in attacked ones (AUROC 0.90, held out 1.00). Single-snapshot scores reach 0.62–0.78 with CIs that touch 0.5.
3. **IEEE118: only the bus-localized score works**: D3 0.85 (CI 0.68–0.97), held out 0.88. Whole-model scores (D1, KS, flagged rate, D5) sit at chance (0.44–0.51). This is the dilution pattern of objective 11 seen at model level: on 118 buses the attack's footprint is visible on a few buses and lost in any sum over all of them.
4. **Detectors respond to attack strength, not attack success.** Effective vs attempted AUROCs are mostly **below 0.5** (IEEE39 D5 0.09, D3 0.19; IEEE118 D3 0.10): the larger-offset attacks that *fail* (B, offset 0.04) leave a bigger residual footprint than the smaller ones that *work* (A, 0.03). This repeats the Stage 1d finding with 50 attacked models: the physics signals measure how hard the model was pushed, not whether the backdoor took.
5. **Concentration features invert.** Per-bus residual Gini and participation ratio are slightly *lower* in attacked models (IEEE118 Gini 0.397–0.398 vs 0.403 clean, SD ≈ 0.003), giving pre-oriented AUROCs of 0.03–0.29. The flipped direction would separate well, but it is post hoc and is not claimed; the learned fusion picks it up legitimately (negative Gini weight learned on development seeds only).
6. **E1 early-checkpoint self-reference is uninformative as built:** KS(final vs own round-9 residual) is 1.00 for every model; the round-9 model is too far from convergence to be a reference. A later snapshot or a different statistic is needed.
7. **Learned fusion is mixed (objective 6 not met).** Held out: IEEE118 1.00 (weights on D3, D2, −Gini) beats the best single score (D3 0.88); IEEE39 0.75 loses to D5 alone (1.00); IEEE14 ties at 1.00; pooled across grids 0.90. With 12 held-out models per grid (4 clean) none of these differences is statistically distinguishable.

**Certificate on held-out seeds 7–10** (thresholds from the 6 clean development models only):

| Grid | KS rule (E2): POISONED / n | Flagged-rate rule (0.08 / 0.12): POISONED / n |
|---|---|---|
| IEEE14 | effective 8/8; **clean 1/4 (false)** | effective 8/8; clean 0/4 |
| IEEE39 | effective 0/4, attempted 1/4; clean 0/4 | 0 POISONED of 12 |
| IEEE118 | effective 1/4, attempted 1/4; **clean 1/4 (false)** | 0 POISONED of 12 (one clean and one attempted SUSPICIOUS) |

With 6 clean development models the 95th and 99th percentiles collapse onto the largest value (q95 ≈ q99), so there is no SUSPICIOUS band and the false-POISONED rate cannot be set anywhere near the guide's ≤ 1 per 100. **Objective 8 is not met**: the certificate works only where the attack is visible (IEEE14).

## Model-side baselines on the population (objective 5) — added 2026-11-28

Code: `s3_baselines.py` (Stage 1.2 implementations reused unchanged). Outputs: `baseline_scores.csv`, `auroc_with_baselines.csv`,
`physbdd_vs_baselines.csv`, `objective5_primary.json`, `baselines_analysis.txt`. Orientations are each method's standard one, fixed in advance.

**Primary pre-specified test** — D1 mean residual vs Neural Cleanse anomaly index, any attack vs clean, all 10 seeds, DeLong, Holm over 3 grids:

| Grid | D1 | Neural Cleanse | Difference | Holm p |
|---|---|---|---|---|
| IEEE14 | 1.00 | 0.22 | +0.78 | < 0.001 |
| IEEE39 | 0.78 | 0.29 | +0.49 | 0.001 |
| IEEE118 | 0.51 | **0.94** | −0.43 | < 0.001 |

PhysBDD's primary signal beats the standard baseline on IEEE14 and IEEE39 and **loses significantly on IEEE118**.

**Best of each family** (selected on the same data, so optimistic for both; paired-bootstrap 95% CI of the AUROC difference):

| Grid | Best PhysBDD | Best baseline | Difference (CI) |
|---|---|---|---|
| IEEE14 | flagged rate 1.00 | spectral energy 0.98 | +0.02 (0.00 to 0.06) |
| IEEE39 | D5 trajectory 0.90 | Neural Cleanse 0.29 | **+0.61 (0.37 to 0.81)** |
| IEEE118 | D3 0.85 | Neural Cleanse 0.94 | −0.09 (−0.26 to 0.07) |

Further findings:
- **The activation-based baselines separate attacked from clean models almost perfectly, but in the opposite direction to their standard orientation**: activation-clustering silhouette 0.02 / 0.05, spectral energy 0.00 / 0.08 and STRIP 0.00 / 0.00 on IEEE118 / IEEE39 (attacked models have *less* clustered, *less* spectrally concentrated activations). On IEEE14 AC and spectral work in the standard direction (0.98). These inverted separations are post hoc and not claimed as detection, but they show model-side statistics carry at least as much information as PhysBDD's on IEEE39/118. Like the PhysBDD scores, they track "a scaled malicious client was present", not the backdoor itself.
- **STRIP is the only score that tracks attack success rather than strength**: effective vs attempted 0.81 (CI 0.58–0.98) on IEEE39 and 0.80 (0.57–0.96) on IEEE118, in its standard orientation. Every PhysBDD score is below 0.55 on that contrast.
- **Localization (objective 7).** Neural Cleanse ranks the true target bus **1st of 118 in 20 of 20 attacked IEEE118 models** (clean models: rank 31–47), but 4th–18th of 39 on IEEE39 and 1st–4th on IEEE14. PhysBDD's D3 top-5 buses contain the target bus in **20/20 attacked IEEE118 models, 19/20 IEEE39, 20/20 IEEE14, and 0/30 clean models**, but never at rank 1 on IEEE39/118 (so a single-bus IoU is 0.2, below the 0.7 target). The two methods are complementary: Neural Cleanse pin-points the bus on IEEE118 only; D3 narrows it to 5 buses on every grid.
- Lead, not tested: because the target bus enters D3's top-5 in every attacked model and no clean one, "does this model's top-5 contain a bus the clean population never ranks there" is a candidate label-free detector. It would need to be defined and evaluated on held-out seeds before any claim.

**Objective 5 verdict: not met.** PhysBDD beats the standard baseline on IEEE14 and IEEE39 (by a wide margin on IEEE39, via the training trajectory) but loses on IEEE118, and model-side activation statistics carry comparable information.

## Pre-registered test of the D3 "novel bus" lead — added 2026-11-28

Pre-registration: `PREREG_D3_NOVEL_BUS.md`, committed as `9d20807` (14:54) before any evaluation. Code: `s3_novel_bus.py`.
Outputs: `novel_bus_scores.csv`, `novel_bus_results.json`. Clean reference = top-5 sets of the 6 clean models of seeds 1–6 (fixed);
a model is flagged if its D3 top-5 contains any bus outside that reference set. Blind set = **fresh seeds 11–15**, trained after the
pre-registration (IEEE14 and IEEE39; 30 new runs, all `success`; IEEE39 fresh attacks: A 5/5 effective_stealthy, B 2/5 effective, 3/5 attempted).

| Grid | Set | Attacked flagged | Clean flagged (false positives) | AUROC (novel weight) | Flagged novel bus = true target | Pre-registered criterion |
|---|---|---|---|---|---|---|
| IEEE14 | semi-blind 7–10 | 8/8 | 0/4 | 1.00 | 8/8 | — |
| IEEE14 | **blind 11–15** | **10/10** (Wilson 0.72–1.00) | **0/5** | 1.00 | 10/10 | **met** |
| IEEE39 | semi-blind 7–10 | 8/8 | **3/4** | 0.81 | 8/8 | — |
| IEEE39 | **blind 11–15** | **9/10** (0.60–0.98) | **1/5** | 0.89 | 9/9 | **met** (at the limit) |
| IEEE118 | semi-blind 7–10 | 8/8 | 1/4 | 1.00 | 8/8 | blind set not run |

Reading:
- **Detection and localization hold up on fresh models.** On blind seeds 19 of 20 attacked models are flagged, and in every flagged
  model the bus that triggers the flag is the true attacked bus (19/19). This is the first PhysBDD result that survives a blind test,
  and it is a localization result as much as a detection one: the detector names the bus without knowing the target.
- **The false-positive rate is not stable on IEEE39.** Clean IEEE39 models sometimes rank buses 14, 15 or 31 in their top-5, which the
  6 reference models never did: 3/4 false positives on seeds 7–10, 1/5 on seeds 11–15, **4/9 over both**. The blind criterion is met
  only at its limit (exactly 1 false positive). Six clean reference models are too few to capture the clean top-5 variability;
  a larger clean reference is the obvious next step and must be tested on yet more fresh seeds.
- IEEE14 confirms but adds little: its attacks are visible and every residual score detects them.
- IEEE118 blind seeds were not run (about 3 CPU-hours); its semi-blind result (8/8, 1/4 false, target 8/8) is promising but not confirmatory.

Verdict: **lead partially confirmed** — the pre-registered criterion is met on the blind seeds of both grids tested, with near-perfect
localization, but the IEEE39 false-positive rate (4/9 clean models over seeds 7–15) is too high for a usable detector as specified.

## Novel-bus detector v2 — larger clean reference, second blind test — added 2026-11-28

Pre-registration: `PREREG_D3_NOVEL_BUS_V2.md`, committed as `de6298a` (21:25) before the blind models were trained. One change from v1:
the clean reference is built from 15 clean models per grid (seeds 1–15) instead of 6. Blind set: **60 fresh models, seeds 16–25**
(IEEE14 and IEEE39, clean / A / B), all `success`. Criterion per grid: detection ≥ 0.8 and false-positive rate ≤ 0.1.
Outputs: `novel_bus_scores_v2.csv`, `novel_bus_results_v2.json` (`s3_novel_bus.py --version v2`).

| Grid | Attacked flagged | Clean flagged | AUROC | Flagged bus = true target | Criterion |
|---|---|---|---|---|---|
| IEEE14 | **20/20** (Wilson 0.84–1.00) | **0/10** (0.00–0.28) | 1.00 | 20/20 | **met** |
| IEEE39 | **18/20** (0.70–0.97) | **0/10** (0.00–0.28) | 0.89 | 18/18 | **met** |

- **The false positives are gone.** v1 falsely flagged 4 of 9 clean IEEE39 models; with the 15-model reference, 0 of 10 fresh clean models are flagged on either grid. The clean top-5 vocabulary saturates: on IEEE39 the reference set grows 5 → 6 → 9 buses at 3 / 6 / 9 reference models and stays at 9 through 15 (IEEE14: 5 buses from 3 models on). The v1 problem was an undersized reference, as suspected.
- **Localization stays perfect:** in every flagged model the novel bus is the true attacked bus (38/38).
- **The two misses are the cases that matter most:** both are IEEE39 variant-A models (seeds 16 and 23) that are *effective and stealthy*; the target bus did not enter their top-5. Over the blind IEEE39 set, 14/16 effective-and-stealthy models are flagged (2/2 attempted, 2/2 effective-visible).
- Caveats: 10 clean models per grid cannot pin the false-positive rate below about 0.28 (upper Wilson bound); IEEE118 is untested blind; the 15-model reference includes seeds that were looked at, which is allowed because the evaluation seeds (16–25) are new.

**Verdict: the pre-registered v2 criterion is met on both grids** (blind, 60 fresh models). The novel-bus rule is now the strongest
PhysBDD result: label-free, it detects 38/40 attacked models with 0/20 false positives and names the attacked bus every time it fires.

## Novel-bus detector v3 — blind test on IEEE118 — added 2026-11-30

Pre-registration: `PREREG_D3_NOVEL_BUS_V3_IEEE118.md`, committed as `2b707d6` before the 30 test models (fresh IEEE118 seeds 11–20) were
trained. Reference = the 10 clean IEEE118 models of seeds 1–10 (a stated deviation from v2's 15, justified by an apparently saturated
top-5 vocabulary). Criterion: detection ≥ 0.8 and false-positive rate ≤ 0.1. Output: `novel_bus_results_v3.json`, `novel_bus_scores_v3.csv`.

| IEEE118, blind seeds 11–20 | Result |
|---|---|
| Attacked flagged | **20/20** (Wilson 0.84–1.00): 9/9 effective-stealthy, 11/11 attempted |
| Flagged bus = true target (bus 75) | 19/20 |
| Clean flagged (false positives) | **6/10** (Wilson 0.31–0.83) |
| AUROC (novel weight) | 0.71 |
| **Pre-registered criterion** | **not met** |

- **Detection and localization transfer to IEEE118**: every attacked model is flagged and the attacked bus is named in 19/20.
- **The false-positive rate fails badly**: in 6 of the 10 fresh clean models bus 115 enters the D3 top-5 (once together with bus 0); bus 115 never did in the 10 reference models. The reference vocabulary was not saturated after all, and the pre-registration's assumption was wrong.
- **Not explained.** Diagnostics found no mechanical difference between reference and test clean models: every run used 3 threads and the same code; the number of D1-flagged samples D3 ranks on is similar (17–39 in both groups); bus 115's rank by all-sample mean residual is 19th–47th in all 20 seeds with no shift. Bus 115 appearing in 6/10 new vs 0/10 reference clean models is unlikely by chance alone (Fisher exact p ≈ 0.01). One untested possibility: the blind clean runs were resumed from saved state several times, and bit-exact resume was verified on IEEE14 only (Stage 2). A cheap IEEE118 resume-exactness check would settle that; until then the cause is open.

**Verdict: not confirmed on IEEE118.** The novel-bus rule detects and localizes on all three grids, but on IEEE118 a 10-model clean reference does not
control false positives. Combined with v2, the detector is confirmed blind on IEEE14 and IEEE39 only.

## What this changes

- Objective 5 (PhysBDD beats baselines, model level with CI): **not met** — wins on IEEE14/39, loses to Neural Cleanse on IEEE118 (section above).
- Objective 7 (localization): **partial, strengthened (IEEE14/39 blind; IEEE118 blind detection 20/20 and target named 19/20, but false positives 6/10)** — D3 top-5 contains the target bus in 59/60 attacked models and 0/30 clean; the pre-registered novel-bus rule names the true target as the flagged bus in 19/19 blind detections (IEEE14, IEEE39); Neural Cleanse finds it at rank 1 on IEEE118 (20/20) only.
- Objective 6 (fusion beats components): **not met** (mixed; loses on IEEE39).
- Objective 8 (usable certificate): **not met** on IEEE39/118; on IEEE14 8/8 detection with 1/4 false POISONED.
- New, robust across seeds: detection follows attack magnitude rather than success; on IEEE118 only a bus-localized score survives; on IEEE39 the training trajectory (needs the server to keep round snapshots) beats any single-snapshot score.

## Not done in this pass

- D4-v2 (scale sweep vs an early snapshot): needs a decision on how to define the physics residual off the data manifold, where no true state exists.
- E3/E4 operating point on high-load legitimate samples, and a larger clean population for certificate thresholds (≥ 30 clean per grid in the guide; 10 here).
- Kaggle: a self-contained 288 MB bundle and a runner cell were prepared (`kaggle_stage3_runner.py`; bundle in `reports/v2_stage3/kaggle_bundle/`, git-ignored). The browser route to upload it was blocked by Chrome's local-network protection, and the run was done locally instead; results are the same code on the same files.
