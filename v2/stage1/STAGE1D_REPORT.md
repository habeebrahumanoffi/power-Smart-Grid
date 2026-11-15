# Stage 1d — Certificate re-evaluated against a fixed clean-model reference

Date: 2026-11-15. Inference only, 103 checkpoints (100 audited + 3 clean controls), about 75 s of CPU.
Code: `s1d_certificate_reference.py` (scoring), `s1d_analyze.py` (labels, tables, AUROC),
`s1d_split_robustness.py` (clean-model false-positive check, offset dose-response).
Outputs: `reports/v2_stage1/certificate_reference*.csv/json`, `s1d_analysis.txt`, `s1d_robustness.txt`.

## What was changed, and what was not

The deployed certificate calibrates itself on the audited model: `tau_pfis` is the 95th percentile of that model's own PFIS
over the samples the trigger mask marks non-triggered, and PFIS component n3 is normalised by that model's own D3 quantile
(`physbdd/pfis.py:90`, `run_late_attack.py:470`). Its flagged rate is about 5% by construction.

Here only the calibration source changes. The decision rule (flagged rate < 0.08 TRUSTED; >= 0.12 and D4 coherent POISONED;
else SUSPICIOUS) is imported unchanged from `physbdd.certificate`.

| Piece | Deployed | Stage 1d |
|---|---|---|
| tau1, tau2 | Phase 5 clean-model values | same |
| n3 normaliser | audited model's own D3 95th percentile | clean model's D3 95th percentile (fixed) |
| `tau_pfis` | audited model, non-triggered samples (uses labels) | clean Phase 3 model, all calibration samples (no labels) |
| scored on | all test samples | a disjoint 50% held-out split (calibration split is the other 50%) |
| trigger mask | used inside the threshold | evaluation only |

D4 coherence is a fixed per-grid fact from Phase 5 (IEEE14 and IEEE39 coherent, IEEE118 not), so between SUSPICIOUS and
POISONED only the flagged rate decides, and POISONED is unreachable on IEEE118.

## Results

Labels come from each run's `metrics.json`: destroyed = delta R2 > 0.05; effective = not destroyed and lift over the honest
model > 0.4; ineffective = soft attack with lift <= 0.4; "no audit" = runs without an `asr_audit` block (hard-target runs,
defended Phase C runs, early B5). Counts: clean 3, destroyed 4, effective 13, ineffective 42, no audit 41.

1. **Destroyed models are no longer certified TRUSTED.** Deployed: 4 of 4 destroyed models TRUSTED (`ieee39_b2`, `ieee39c2b5_fedavg`,
   `ieee39c2b5_trimmed_mean`, `ieee118_b2`; delta R2 0.26 to 8.6). Reference: 0 of 4 TRUSTED (flagged rate 1.00 on all four;
   POISONED x3, SUSPICIOUS x1 — `ieee118_b2`, because D4 is incoherent there). This confirms the self-calibration was the cause.
2. **IEEE14 B5 shows a clean dose-response with the reference.** Flagged rate on `ieee14_b5_offset*`: 0.09 to 0.12 at offsets
   <= 0.01, 0.15 at 0.02, 0.27 / 0.37 / 0.40 / 0.51 / 0.71 at 0.025 / 0.035 / 0.04 / 0.05 / 0.08. The deployed rate over the same runs only spans 0.08 to 0.16, and
   cannot reach 1.0 for a wrecked model because it is calibrated on the model itself. Per-sample, triggered samples flag at 0.83 to 1.00 versus 0.17 to 0.28 for
   non-triggered samples at the effective offsets, so the sample-level signal is real.
3. **IEEE14 effective vs ineffective: AUROC 0.95** (12 vs 35 models, flagged rate or mean PFIS). Caution: 6 of the 12 "effective"
   models are Stage 1c collusion runs whose whole model is wrecked (flagged rate 1.00 on non-triggered samples too). The other 6
   are B5 / B5+B3 runs with flagged rates 0.26 to 0.37.
4. **IEEE39: the one effective soft attack (`ieee39_b5_offset0.025`, ASR 0.79 vs 0.00 clean) reads SUSPICIOUS, not POISONED.**
   Flagged rate 0.080, exactly on the 0.08 line (deployed: TRUSTED at 0.067). Triggered samples flag at 0.31 vs 0.05 elsewhere, but
   the triggered share is small, so the model-level rate barely moves. n = 1, so this is a case study, not a rate.
5. **The certificate tracks model-wide shift, not backdoor effectiveness.** On IEEE39, offsets 0.04 / 0.05 (lift 0.35 / 0.13) flag
   at 0.084 / 0.089 and offset 0.08 (no audit block) reaches 0.12 = POISONED, while the effective offset 0.025 is the lowest.
   Flagged rate rises with the requested offset regardless of whether the target is attained.
6. **IEEE118 is flat.** Eight hard-target and defended runs: reference rates 0.016 to 0.181, TRUSTED x7, SUSPICIOUS x1 (Krum).
   Nothing on IEEE118 is POISONED because D4 is incoherent. IEEE118 B5 offsets 0.04 / 0.05 were still running at write time and
   are not included.

## Caveats that limit the claims

- **The clean model is not reliably TRUSTED under this rule.** Over 200 random calibration/held-out splits of the three clean
  models (held-out n = 225 / 225 / 188), the flagged rate has mean 0.055 to 0.057 and SD 0.021 to 0.023 (95th percentile 0.09 to
  0.10), so the clean model reads non-TRUSTED in 18% (IEEE14), 15.5% (IEEE39) and 10.5% (IEEE118) of splits. The 0.08 cut sits
  only about 1.1 SD above the clean mean at this sample size. The single-split clean value on IEEE14 (0.084, SUSPICIOUS) is in
  that tail. A usable certificate needs either a larger audit set or a threshold set from a clean-model population, not one model.
- **One clean reference model per grid.** No claim is made about clean-population false-positive rate or about seeds; that needs
  the Stage 2 clean seeds. Defended Phase C IEEE39 models with delta R2 <= 0.008 (Krum 0.156, coordinate median 0.120) read
  POISONED: they differ measurably from the clean model (KS 0.14 to 0.30), but without a clean population this cannot be called
  a false positive or a detection.
- Scores are per model, n is small, and classes are unbalanced; AUROCs are descriptive. Collusion runs sit in the "effective"
  class on IEEE14 and inflate its separation.
- Weights, normalisers other than n3 and D4 are the deployed ones; no re-tuning was done, so this is a calibration-source
  correction and not a better detector.

## What this changes in the record

- Certificate statuses recorded in Phase B / Phase C / Stage 1b / 1c `detector_metrics.json` remain non-evidence (self-calibrated);
  the reference table `certificate_reference_labeled.csv` replaces them for any statement about detection.
- "Destroyed models read TRUSTED" is explained and fixed by the reference calibration.
- With a fixed reference the certificate does respond to IEEE14 B5 (rate rises with offset) but only barely to the one effective
  IEEE39 attack and not at all on IEEE118 (no POISONED reachable). This is consistent with the dilution result for objective 11.
- Do not claim the certificate "detects the backdoor": its signal is model-wide residual shift, and the clean model itself
  crosses the 0.08 line in 10 to 18% of splits.
