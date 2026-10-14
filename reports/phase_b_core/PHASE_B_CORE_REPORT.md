# Phase-B Core Screening Report

Runs completed: 12/12.


## 1. Research question

Can changing attack timing alone (late-round-only injection, rounds 80-99 of 100, instead of every round) let the existing Phase 4 backdoor survive to the final federated checkpoint, where the every-round attack erodes to final-round ASR approx 0 on all three grids (Phase 4's own finding)?


## 2. Experimental hypothesis

Not assumed true. Late injection leaves less room for 80 subsequent honest rounds to erase the poisoned update, so final-round ASR may be higher than the every-round baseline. A null result (no improvement) is an accepted, reportable outcome.


## 3. Existing implementation reused (unmodified)

- `attacks/attack_config.py:AttackConfig` (attack_every_round=False / attack_rounds already native -- no production file edited)
- `attacks/backdoor_attack.py:BackdoorAttack`
- `federated/clients/*`, `federated/server/*`, `federated/training/federated_trainer.py:FED_CONFIG`
- `physbdd/pfis.py:WEIGHTS` (PFIS-v1, immutable), `physbdd/certificate.py` thresholds (unmodified), `physbdd/d2_strip.py`, `physbdd/pfis.py:d4_per_sample_score`


## 4. Exact experimental matrix

Grids: ieee14, ieee39, ieee118. lambda_bd in {10, 30, 50, 100}. 1 malicious client (id=0, unchanged). Attack active only rounds 80-99 inclusive (20 of 100 rounds). Total: 12 runs.


## 5-6. Per-run and per-grid/lambda results

| run_id            | grid    |   lambda_bd | status   | overall                                                                                                         | physics_residual                                                                                                                                                                                   |   asr_val_peak |   asr_val_peak_round |   asr_val_final |   asr_retention |   asr_test_final |   target_attainment_rate_on_triggered_test |   r2_clean_baseline |   r2_attacked |     delta_r2 |   ks_statistic |    ks_pvalue |   n_test_triggered |   n_test |   train_time_s |
|:------------------|:--------|------------:|:---------|:----------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------:|---------------------:|----------------:|----------------:|-----------------:|-------------------------------------------:|--------------------:|--------------:|-------------:|---------------:|-------------:|-------------------:|---------:|---------------:|
| ieee14_lambda10   | ieee14  |          10 | success  | {'MAE': 0.04565309132347124, 'RMSE': 0.09078228146601289, 'R2': 0.9930918188309695, 'MAPE': 43.458088925127456} | {'residual_mean': 0.004294673912227154, 'residual_std': 0.004624578636139631, 'residual_median': 0.0028433145489543676, 'residual_p95': 0.011868775822222233, 'residual_max': 0.05644036456942558} |      0         |                    0 |       0         |     nan         |        0         |                                  0         |            0.993528 |      0.993092 |  0.000436214 |      0.513333  | 2.12916e-54  |                 61 |      450 |       260.258  |
| ieee14_lambda30   | ieee14  |          30 | success  | {'MAE': 0.05348606455449702, 'RMSE': 0.10603156702778746, 'R2': 0.9905760734521847, 'MAPE': 38.46281429586464}  | {'residual_mean': 0.011083719320595264, 'residual_std': 0.014071125537157059, 'residual_median': 0.006287559866905212, 'residual_p95': 0.037596601992845535, 'residual_max': 0.12914639711380005}  |      0         |                    0 |       0         |     nan         |        0         |                                  0         |            0.993528 |      0.990576 |  0.00295196  |      0.591111  | 2.7628e-73   |                 61 |      450 |        74.2227 |
| ieee14_lambda50   | ieee14  |          50 | success  | {'MAE': 0.05245797331843738, 'RMSE': 0.10447516265605228, 'R2': 0.9908507047056723, 'MAPE': 51.2991311724708}   | {'residual_mean': 0.020345980301499367, 'residual_std': 0.025067217648029327, 'residual_median': 0.011114565655589104, 'residual_p95': 0.07073530554771423, 'residual_max': 0.17768947780132294}   |      0         |                    0 |       0         |     nan         |        0         |                                  0         |            0.993528 |      0.990851 |  0.00267733  |      0.648889  | 1.21155e-89  |                 61 |      450 |        66.5706 |
| ieee14_lambda100  | ieee14  |         100 | success  | {'MAE': 0.05650876255365234, 'RMSE': 0.11105122000316024, 'R2': 0.98966267427622, 'MAPE': 102.59255254778428}   | {'residual_mean': 0.03949107974767685, 'residual_std': 0.048671599477529526, 'residual_median': 0.02134593203663826, 'residual_p95': 0.13804061710834503, 'residual_max': 0.3187843859195709}      |      0         |                    0 |       0         |     nan         |        0.0327869 |                                  0.0327869 |            0.993528 |      0.989663 |  0.00386536  |      0.728889  | 4.35138e-116 |                 61 |      450 |        62.7402 |
| ieee39_lambda10   | ieee39  |          10 | success  | {'MAE': 0.3369257081665687, 'RMSE': 0.6669284991034834, 'R2': 0.9907168545505703, 'MAPE': 528.6966471972646}    | {'residual_mean': 0.5746704339981079, 'residual_std': 0.5462647080421448, 'residual_median': 0.4393449127674103, 'residual_p95': 1.2817583084106445, 'residual_max': 7.285080432891846}            |      0         |                    0 |       0         |     nan         |        0         |                                  0         |            0.989201 |      0.990717 | -0.00151625  |      0.0644444 | 0.307712     |                 48 |      450 |       164.756  |
| ieee39_lambda30   | ieee39  |          30 | success  | {'MAE': 0.3401520359485537, 'RMSE': 0.6750318741396639, 'R2': 0.9904898982551439, 'MAPE': 532.3942851131566}    | {'residual_mean': 0.6540408730506897, 'residual_std': 0.5816566944122314, 'residual_median': 0.5038807392120361, 'residual_p95': 1.4679114818572998, 'residual_max': 7.528756618499756}            |      0.0930233 |                   80 |       0         |       0         |        0         |                                  0         |            0.989201 |      0.99049  | -0.0012893   |      0.151111  | 6.70323e-05  |                 48 |      450 |       210.67   |
| ieee39_lambda50   | ieee39  |          50 | success  | {'MAE': 0.3444867043173445, 'RMSE': 0.6838396543558245, 'R2': 0.990240104560693, 'MAPE': 518.6800882624821}     | {'residual_mean': 0.6981719136238098, 'residual_std': 0.6182467341423035, 'residual_median': 0.5400627851486206, 'residual_p95': 1.6030678749084473, 'residual_max': 7.897647380828857}            |      0.372093  |                   80 |       0         |       0         |        0         |                                  0         |            0.989201 |      0.99024  | -0.0010395   |      0.182222  | 6.06225e-07  |                 48 |      450 |       199.848  |
| ieee39_lambda100  | ieee39  |         100 | success  | {'MAE': 0.34942494954795417, 'RMSE': 0.6953808861882053, 'R2': 0.9899078870770597, 'MAPE': 564.7924724368021}   | {'residual_mean': 0.7710782885551453, 'residual_std': 0.668633759021759, 'residual_median': 0.5995690822601318, 'residual_p95': 1.7204899787902832, 'residual_max': 8.195847511291504}             |      0.767442  |                   80 |       0.0232558 |       0.030303  |        0.0208333 |                                  0.0208333 |            0.989201 |      0.989908 | -0.000707287 |      0.237778  | 1.43778e-11  |                 48 |      450 |       290.622  |
| ieee118_lambda10  | ieee118 |          10 | success  | {'MAE': 0.23126651615250796, 'RMSE': 0.42654831238255336, 'R2': 0.9720940027545041, 'MAPE': 2.7309251626305}    | {'residual_mean': 0.3802146017551422, 'residual_std': 0.09501725435256958, 'residual_median': 0.36349210143089294, 'residual_p95': 0.5435755848884583, 'residual_max': 0.8209102153778076}         |      0.125     |                   80 |       0         |       0         |        0         |                                  0         |            0.968191 |      0.972094 | -0.00390332  |      0.056     | 0.599605     |                 42 |      375 |      5152.81   |
| ieee118_lambda30  | ieee118 |          30 | success  | {'MAE': 0.23453900268552125, 'RMSE': 0.4327956412036203, 'R2': 0.9712705807251178, 'MAPE': 2.8087235110658693}  | {'residual_mean': 0.3956010043621063, 'residual_std': 0.10059943050146103, 'residual_median': 0.37999865412712097, 'residual_p95': 0.5838324427604675, 'residual_max': 0.8395934700965881}         |      0.475     |                   80 |       0         |       0         |        0         |                                  0         |            0.968191 |      0.971271 | -0.0030799   |      0.096     | 0.0630653    |                 42 |      375 |      1826.06   |
| ieee118_lambda50  | ieee118 |          50 | success  | {'MAE': 0.23561537243549402, 'RMSE': 0.43465146604701604, 'R2': 0.9710236693613321, 'MAPE': 2.836441720703637}  | {'residual_mean': 0.40062856674194336, 'residual_std': 0.10405545681715012, 'residual_median': 0.3825018107891083, 'residual_p95': 0.5957397818565369, 'residual_max': 0.8712969422340393}         |      0.55      |                   80 |       0         |       0         |        0         |                                  0         |            0.968191 |      0.971024 | -0.00283298  |      0.12      | 0.00898102   |                 42 |      375 |      5379.61   |
| ieee118_lambda100 | ieee118 |         100 | success  | {'MAE': 0.23685868453163123, 'RMSE': 0.43681942752867847, 'R2': 0.9707338912754637, 'MAPE': 2.8745820739913253} | {'residual_mean': 0.4046224355697632, 'residual_std': 0.10626854747533798, 'residual_median': 0.39000847935676575, 'residual_p95': 0.5989155173301697, 'residual_max': 0.8742943406105042}         |      0.575     |                   80 |       0.025     |       0.0434783 |        0.0238095 |                                  0.0238095 |            0.968191 |      0.970734 | -0.00254321  |      0.136     | 0.0019207    |                 42 |      375 |      2175.56   |


## 11. Trigger-vs-target two-by-two

See `trigger_target_analysis.csv`. Group A = trigger present AND target attained (active successful backdoor). Group B = trigger present, target NOT attained (candidate residual-persistence / adversarial-scar evidence). Group C = target attained without the trigger (would indicate a spurious target bus, not expected given the documented target_bus reselection in attack_config.py). Group D = neither.


## 15. Required figures

- figures/fig1_asr_vs_round_ieee14.png
- figures/fig1_asr_vs_round_ieee39.png
- figures/fig1_asr_vs_round_ieee118.png
- figures/fig2_lambda_vs_final_asr.png
- figures/fig3_grid_scale_vs_final_asr.png
- figures/fig4_asr_vs_pfis.png
- figures/fig5_trigger_score_vs_target_attainment.png


## 18. GREEN/YELLOW/RED decision

**RED**


```json
{
  "tier": "RED",
  "per_grid": {
    "ieee14": {
      "lift": 0.03278688524590164,
      "best_lambda_bd": 100.0,
      "delta_r2": 0.003865358866050106,
      "ks_statistic": 0.7288888888888889,
      "meets_strong_criterion": false
    },
    "ieee39": {
      "lift": 0.020833333333333332,
      "best_lambda_bd": 100.0,
      "delta_r2": -0.0007072865499549996,
      "ks_statistic": 0.23777777777777778,
      "meets_strong_criterion": false
    },
    "ieee118": {
      "lift": 0.023809523809523808,
      "best_lambda_bd": 100.0,
      "delta_r2": -0.002543206518093477,
      "ks_statistic": 0.136,
      "meets_strong_criterion": false
    }
  },
  "strong_grids": [],
  "baseline_used": {
    "ieee14": 0.0,
    "ieee39": 0.0,
    "ieee118": 0.0
  },
  "thresholds": {
    "asr_lift_strong": 0.4,
    "asr_lift_red_ceiling": 0.05,
    "delta_r2_target": 0.01,
    "ks_target": 0.15
  }
}
```


## 19. Limitations

- ASR lift is measured against the Phase 4 every-round-attack final test ASR for the same grid (all three are exactly 0.0, per `reports/phase4/*_attack_metrics.json`), not against a separately retrained zero-lambda control -- the existing every-round result IS the relevant baseline for this specific research question (timing effect, holding everything else fixed).
- KS statistic treats clean vs. attacked per-sample physics residuals as two independent empirical distributions (standard `scipy.stats.ks_2samp` usage), not a paired test.
- lambda_bd values below the grid's Phase-4-documented backdoor-installation threshold (e.g. ieee14 lambda_bd=10 < the 30 needed even for every-round installation) are expected to show ASR_peak=0 and ASR_retention=undefined; this is a property of the attack, not a pipeline fault.


## 19b. Adversarial-scar audit (zero new training; re-analysis of existing predictions.npz artifacts)

The Section 18 RED decision is unchanged by this audit. Full analysis script:
`scar_audit_analysis.py` (reads only existing `predictions.npz` artifacts; no training).
This section states the final method and result only; the full 7-revision history of
what was wrong at each prior attempt and how it was fixed is preserved in
`SCAR_AUDIT_REVISION_HISTORY.md`, alongside this report.

**Residual definition.** `R_i = sum_over_buses(r_P,i,bus^2 + r_Q,i,bus^2)`
(`pinn/evaluate.py:physics_residual_stats`, lines 36-40), stored as `physics_residual_per_sample`.

**Operating-condition identity (verified, not assumed).** Both the clean reference model
(`federated/training/federated_trainer.py`) and every attacked run
(`experiments/phase_b_core/run_late_attack.py`) call the identical function
`federated.clients.dataset_partition.build_client_datasets()`, which loads `X_test` from the
single static file `data/processed/{grid}/splits/pinn.npz`. Git history shows this file was
written once in the initial commit and never modified (hash-stable across the project's
lifetime). This is a code-path-level guarantee that row i refers to the same operating condition
in every comparison, stronger than comparing two already-loaded arrays after the fact. As an
additional, independent check, `y_true` (the ground-truth label) is confirmed elementwise
identical between the clean reference and all 12 attacked runs.

**Statistical method (final).** Three distinct questions, tested with a method matched to each,
on `d_i = R_attacked,i - R_clean,i` computed on identical indices:
  1. **Direction**: an exact binomial **sign test** on sign(d_i). Assumption: only P(d_i>0)=0.5
     under H0 (no symmetry assumption). PRIMARY test.
  2. **Mean magnitude**: a percentile bootstrap 95% CI, DESCRIPTIVE ONLY.
  3. **Mean significance**: a properly null-centered, studentized bootstrap test (data shifted
     to enforce mean=0 before resampling; Efron & Tibshirani, 1993, ch. 16). The Monte Carlo
     p-value uses the (b+1)/(n_boot+1) estimator (Davison & Hinkley, 1997): when no resample out
     of 20,000 is as extreme as observed, the reported p=5.00e-05 is the MINIMUM ATTAINABLE
     plus-one estimate at this simulation size -- not a claim that the true p-value is bounded
     below it. Degenerate (zero-variance) resamples were counted across all 24 configurations x
     20,000 resamples: zero occurred. Each bootstrap call uses its OWN seeded generator (derived
     deterministically from grid/lambda/group/test-name), not a shared global RNG, so every
     result is reproducible independent of call order.
  4. Wilcoxon signed-rank is reported for comparability, flagged wherever |skew(d)|>1.
  5. KS statistic retained as a purely descriptive measure of separation.
Holm-Bonferroni applied to sign-test p-values within the Group B family (12) and Group D family
(12) separately (0 disagreements with a pooled 24-test check). The full raw-p-to-adjusted-p
trace for every table below is reproducible step-by-step from `scar_audit_analysis.py`'s
`print_raw_to_adjusted_trace()` output.

### Group B: triggered, target not attained

| Grid | lambda_bd | n | mean(d) [95% CI, descr.] | sign test n+/n- | p_sign (Holm) | Sig.? | null-boot mean test (Holm) | Sig.? |
|---|---|---|---|---|---|---|---|---|
| IEEE14 | 10 | 61 | 0.00758 [0.0067,0.0086] | 60/1 | 4.84e-16 | Yes | 6.0e-04 | Yes |
| IEEE14 | 30 | 61 | 0.03355 [0.0294,0.0382] | 61/0 | 1.04e-17 | Yes | 6.0e-04 | Yes |
| IEEE14 | 50 | 61 | 0.06527 [0.0584,0.0725] | 61/0 | 1.04e-17 | Yes | 6.0e-04 | Yes |
| IEEE14 | 100 | 59 | 0.12561 [0.1145,0.1376] | 59/0 | 3.47e-17 | Yes | 6.0e-04 | Yes |
| IEEE39 | 10 | 48 | 0.05167 [0.0021,0.1018] | 33/15 | 1.33e-02 | Yes | 4.90e-02 | **Yes (borderline)** |
| IEEE39 | 30 | 48 | 0.33215 [0.2569,0.4124] | 44/4 | 6.06e-09 | Yes | 6.0e-04 | Yes |
| IEEE39 | 50 | 48 | 0.47611 [0.3804,0.5788] | 46/2 | 5.02e-11 | Yes | 6.0e-04 | Yes |
| IEEE39 | 100 | 47 | 0.65930 [0.5485,0.7759] | 46/1 | 5.46e-12 | Yes | 6.0e-04 | Yes |
| IEEE118 | 10 | 42 | 0.04205 [0.0255,0.0601] | 34/8 | 1.38e-04 | Yes | 6.0e-04 | Yes |
| IEEE118 | 30 | 42 | 0.07917 [0.0583,0.1020] | 38/4 | 1.70e-07 | Yes | 6.0e-04 | Yes |
| IEEE118 | 50 | 42 | 0.09419 [0.0721,0.1184] | 40/2 | 2.06e-09 | Yes | 6.0e-04 | Yes |
| IEEE118 | 100 | 41 | 0.09931 [0.0776,0.1225] | 41/0 | 6.37e-12 | Yes | 6.0e-04 | Yes |

**12 of 12 significant under the primary sign test, and 12 of 12 also significant under the
mean test** (all scar-consistent direction, Holm-adjusted). For IEEE39 at lambda_bd=10, the sign
test identifies a significant positive directional shift (p=0.0133), and the mean test produces
a Holm-adjusted Monte Carlo p-value of 0.0490 -- nominally significant, but close enough to the
0.05 threshold, under a Monte Carlo procedure, to warrant caution rather than confident emphasis.
It is reported here as significant-but-borderline, not reclassified as non-significant after the
fact: the evidence for a nonzero mean shift at this specific, lowest-tested setting is real but
less robust than the evidence for the directional tendency itself. A substantially higher-
resolution rerun (more bootstrap replicates) is the appropriate next step if this specific
configuration's mean-test precision becomes load-bearing for a publication claim; it is not
needed to support the finding as currently stated.

### Group D: never triggered

| Grid | lambda_bd | n | mean(d) [95% CI, descr.] | sign test n+/n- | p_sign (Holm) | Sig.? | null-boot mean test (Holm) | Sig.? |
|---|---|---|---|---|---|---|---|---|
| IEEE14 | 10 | 389 | 0.00179 [0.0016,0.0019] | 369/20 | 2.38e-83 | Yes | 6.0e-04 | Yes |
| IEEE14 | 30 | 389 | 0.00557 [0.0050,0.0061] | 382/7 | 4.50e-102 | Yes | 6.0e-04 | Yes |
| IEEE14 | 50 | 389 | 0.01131 [0.0101,0.0125] | 381/8 | 1.96e-100 | Yes | 6.0e-04 | Yes |
| IEEE14 | 100 | 389 | 0.02312 [0.0208,0.0255] | 383/6 | 8.95e-104 | Yes | 6.0e-04 | Yes |
| IEEE39 | 10 | 402 | -0.02858 [-0.046,-0.014] | 185/217 | 2.44e-01 | **No** | 7.95e-03 | **Yes (negative)** |
| IEEE39 | 30 | 402 | 0.02678 [0.0087,0.0441] | 240/162 | 4.70e-04 | Yes | 9.30e-03 | Yes |
| IEEE39 | 50 | 402 | 0.05899 [0.0399,0.0780] | 258/144 | 9.83e-08 | Yes | 6.0e-04 | Yes |
| IEEE39 | 100 | 402 | 0.11509 [0.0941,0.1368] | 303/99 | 3.00e-24 | Yes | 6.0e-04 | Yes |
| IEEE118 | 10 | 333 | -0.00187 [-0.006,0.002] | 157/176 | 3.24e-01 | No | 4.00e-01 | No |
| IEEE118 | 30 | 333 | 0.01077 [0.0063,0.0153] | 193/140 | 1.29e-02 | Yes | 6.0e-04 | Yes |
| IEEE118 | 50 | 333 | 0.01454 [0.0100,0.0192] | 204/129 | 2.34e-04 | Yes | 6.0e-04 | Yes |
| IEEE118 | 100 | 333 | 0.01756 [0.0126,0.0227] | 213/120 | 2.35e-06 | Yes | 6.0e-04 | Yes |

**10 of 12 significant under the sign test, scar-consistent.** IEEE118 lambda_bd=10: a clean
null result on both tests. **IEEE39 lambda_bd=10 is an outlier-sensitive negative mean effect,
not a typical-case directional shift**: the sign test finds no asymmetry (185 vs. 217), while
the mean test finds a significant negative shift. A trimmed-mean sensitivity analysis
(symmetric trim, removing the stated number of lowest AND highest values, keeping the middle
fraction) shows the effect shrinking under trimming but not vanishing within the tested range:

| Trim | n removed per tail | Trimmed mean | 95% CI (descriptive) |
|---|---|---|---|
| 0% (raw) | 0 | -0.02858 | [-0.0458,-0.0138] |
| 5% | 20 | -0.01899 | [-0.0304,-0.0078] |
| 10% | 40 | -0.01545 | [-0.0264,-0.0050] |
| 20% | 80 | -0.01084 | [-0.0207,-0.0013] |

The most negative 10% of the 402 samples contribute 54.6% of the total negative mass, including
one value (-2.17) over 3x the next-most-extreme point (-0.68). The negative mean difference
persists under trimming up to 20%, although its magnitude decreases -- this is evidence of
robustness under those specific trimming rules, not proof that the effect is free of
distributional or sampling sensitivities. Reported as an outlier-sensitive negative mean effect,
distinct from (and not counted toward) the 10 Group D configurations showing scar-consistent
typical-case evidence.

**Cross-check against the round trajectory.** `round_metrics.csv`'s whole-validation-set
aggregate residual decays smoothly pre-attack (rounds 70-79) on all three grids, providing a
stable within-run reference; the change following round 80 is temporally consistent with an
attack-associated shift. Supporting, not primary, evidence.

**What this does and does not establish.**
- Does establish: a paired, Holm-corrected, statistically significant directional physics-
  residual shift (sign test) in 12/12 Group B and 10/12 Group D configurations, and a
  significant mean shift in 12/12 Group B configurations (one of them, IEEE39 lambda_bd=10,
  significant-but-borderline at p=0.049 and flagged as such rather than treated with the same
  confidence as the other 11), effect size strongly grid-ordered (IEEE14 >> IEEE39 > IEEE118).
- Does establish one outlier-sensitive negative mean effect in Group D (IEEE39, lambda_bd=10,
  robust under trimming to 20% but shrinking, with no corresponding typical-case/sign-test
  evidence) -- reported precisely rather than folded into the 10 scar-consistent Group D counts.
- Provides a plausible, data-supported explanation -- not a proof -- for the grid-dependent
  certificate outcomes on record (POISONED only on IEEE14): shift magnitude, not mere
  detectability, is far larger there. Statistical significance in a well-powered paired design
  is not equivalent to the detector's operational threshold-crossing significance.
- Does NOT establish detectability without a known trigger definition, generalization to other
  attack mechanisms, or generalization across independently-trained clean-model instances
  (one frozen Phase-3 reference model per grid was used throughout).
- Does NOT change the Section 18 RED verdict. A statistically significant residual shift is not
  evidence that the tested attack achieved its target behavior.


## 20. Recommended next scientific action

Preserve the late-injection-only negative finding (Section 18): it does not survive honest-majority FedAvg at the tested grid scales, and this evidence does not authorize proceeding to the full v2 matrix. Separately, Section 19b's paired audit supports a secondary, narrower finding worth writing up on its own terms: in 12/12 Group B and 10/12 Group D configurations, the failed attack leaves a statistically significant physics-residual trace, with effect size strongly grid-ordered and a plausible (not proven) connection to the existing certificate behavior. One significant-but-borderline mean result (IEEE39, Group B, lambda_bd=10) and one outlier-sensitive negative mean effect (IEEE39, Group D, lambda_bd=10) are reported with their precise qualifications rather than folded into the headline counts. This finding required no new training, verified operating-condition identity at the code-path level, confirmed zero degenerate bootstrap resamples, and is reproducible via independently seeded generators. It is ready to integrate into the paper narrative subject to the caveats above.
