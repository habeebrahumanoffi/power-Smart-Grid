# Phase E — Reference-Free Calibration: Report

> **Note 2026-11-14 (Stage 1.1).** The "poisoned-proxy" (ASR > 0.3) used in the table below is contaminated for IEEE14: 16 of its 23 checkpoints score high only because an honest model does too. The counts for IEEE14 are not meaningful. The Gate E verdict (POISONED never fires) is unchanged.

Inference-only, reusing Phase D's already-computed per-sample D1 scores for all 43 checkpoints (zero new model forward passes) plus each run's own recorded ASR as ground truth.

## E1 — Three reference-free calibration sources

| Source | Status | Why |
|---|---|---|
| Early-checkpoint self-reference (round-10 snapshot) | **NOT BUILT** | The B5/B5+B3/Phase-C drivers save only a final checkpoint by design (to keep those experiments cheap); no round-10 snapshot exists for the real-attack population. Building this requires a rerun with checkpointing enabled -- new training, not inference. |
| Historical-window (calibrate on first 60%, score last 40%) | **BUILT, tested, FAILS** | See below. |
| Physics-absolute (solver's own convergence tolerance) | **NOT DIRECTLY APPLICABLE** | pandapower's `runpp` default `tolerance_mva=1e-8` is an absolute MW mismatch bound at convergence, not unit-comparable to D1 (a squared, per-unit, multi-bus-summed residual, which runs ~1e-3 to 1e-1 across this project). Using 1e-8 literally would flag essentially 100% of samples. A unit-consistent reformulation was not attempted this pass -- stated as not applicable rather than forced into a meaningless number. |

## E2 — Historical-window distribution-shift certificate: result

For each of the 43 checkpoints: split that checkpoint's own test-set samples by index into the first 60% (calibration) and last 40% (scored). `tau_self` = 95th percentile of D1 on the calibration half. Flagged rate = fraction of the scored half exceeding `tau_self`. Certificate decision reuses the EXISTING, unmodified `physbdd/certificate.py` threshold constants (0.08/0.12 flagged rate + D4 coherence) -- only the calibration SOURCE changes (self vs. clean-twin), not the decision logic.

**Result: flagged rate never exceeds 0.087 across all 43 checkpoints** (full table: `reports/v2_phase_e_calibration/reference_free_certificate_results.csv`) -- regardless of whether the checkpoint's own recorded ASR is 0.000 (fully defended) or 1.000 (fully successful, undefended attack). Certificate status is TRUSTED on 42/43 and SUSPICIOUS on 1/43 (`ieee118_b2_b3`); **POISONED never fires, on any checkpoint, on any grid.**

## Why this happens (the actual mechanism, not just the number)

Historical-window calibration assumes a genuine **temporal** split: a live operating-condition stream where the attack starts partway through, so the "before" window is clean and the "after" window is contaminated. This project's test sets are static, i.i.d.-shuffled samples -- trigger-corridor membership is distributed roughly uniformly across sample index, not concentrated in the "later" 40%. With no real distributional shift between the two halves, `tau_self` (a 95th-percentile cut) and the scored half's exceedance rate both regress to approximately the same ~5% baseline **by construction**, independent of whether the underlying model is attacked at all. This is not evidence that reference-free calibration is impossible -- it is evidence that *this specific source* (historical/temporal windowing) is structurally mismatched to a non-temporal, shuffled test-set design. A genuinely time-ordered operating-condition record (which this project does not currently generate) would be a fair test of the method; this one is not.

## E3/E4 — Model-level ROC and operating-point selection: NOT BUILT

The guide specifies 30 clean + 30 poisoned models per grid. This project has exactly **one** clean model per grid (`federated/checkpoints/{grid}_global_final.pt`, Phase 3) and 10-19 poisoned-provenance checkpoints per grid (Phase B/C) -- nowhere near enough clean-side seeds for a meaningful ROC curve or a calibrated false-alarm budget. Building this requires training dozens of additional clean models per grid (new compute, multiple seeds), not available via inference on what already exists. Stated as an open item.

## Gate E verdict: FAILS

> "the certificate returns POISONED for at least 80% of Phase B poisoned models and TRUSTED for at least 95% of clean models, on all three grids."

Using each checkpoint's own recorded ASR>0.3 as a behavioral-poisoned proxy (not the guide's literal clean/poisoned model-population definition, which doesn't exist here -- stated explicitly):

| Grid | Poisoned-proxy checkpoints caught as POISONED | Clean-like checkpoints correctly TRUSTED |
|---|---|---|
| IEEE14 | 0% (0/16) | 100% (7/7) |
| IEEE39 | 0% (0/2) | 100% (9/9) |
| IEEE118 | 0% (0/2) | 85.7% (6/7) |

**FAILS on the POISONED side, on every grid** -- the historical-window method never fires POISONED at all, for the structural reason above. The clean-like side is handled reasonably well (85.7-100% correctly TRUSTED), but that's a weaker achievement than it looks: since POISONED never fires either, the clean-like TRUSTED rate is partly an artifact of the certificate rarely escalating past TRUSTED for anything.

## Honest overall assessment

This is a genuine, mechanistically-understood negative result, not a dead end stated vaguely: **reference-free calibration via historical windowing fails specifically because this project's evaluation data has no temporal structure for it to key on.** The clean-twin-calibrated production certificate (`physbdd/certificate.py`, unchanged, still deployed) remains the only working certificate in this project. If reference-free calibration is pursued further, the correct next step is building a genuinely time-ordered operating-condition record (a new data-generation decision, not a calibration-method fix) -- not retrying historical windowing on the existing shuffled test sets, and not the physics-absolute source without first resolving the D1-vs-`tolerance_mva` unit mismatch.
