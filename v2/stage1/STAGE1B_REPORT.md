# Stage 1b Report — Repairing the Attack Record

2026-11-14. Follow-up to `STAGE1_REPORT.md` section 1.1 (the honest-baseline audit). All attack runs are single-seed (seed 42), λ_bd = 100, one malicious client, attack rounds 80–99, same as Phase B. Code: `v2/phase_b_repair/run_stage1b_jobs.py`, `v2/stage1/s1b_summarize.py`, `s1b_figures.py`, `v2/common/asr_audit.py`. Outputs: `reports/v2_stage1b/`, per-run results in `reports/v2_phase_b_repair/runs/` and `reports/v2_phase_c_defenses/runs/`.

## Headline

1. **IEEE14 has no effective *and* stealthy attack in this family.** 28 soft-target runs (B5 alone; B5+B3 at projection radius ×1 … ×5; offsets 0.025–0.08): none passes Gate B on the honest-corrected basis. Effective attacks (ASR > 0.4) all have KS ≥ 0.46 (any nonzero ASR has KS ≥ 0.38); stealthy ones (KS < 0.15) all have ASR = 0.
2. **Gate C fails on valid evidence.** Re-running Phase C on IEEE14 with the two effective attacks (B5 alone, B5+B3 radius ×5, both offset 0.03, lift over the clean model 0.87 / 0.97): all five aggregation defenses reduce ASR to 0.000. With IEEE39/118 already at 0.000, no valid attack survives any tested defense on any grid.
3. **The erosion curve is mostly tolerance arithmetic.** The model reaches a roughly constant 35–53% of whatever shift it is asked for, for soft offsets and for the hard target alike. Whether that counts as "success" is decided by the fixed 0.02 tolerance. This replaces the "physics-inconsistent targets erode" reading.

## 1b.3 Metric hardening (done)

`v2/common/asr_audit.py:soft_asr_audit` computes, for any soft-target run, the clean-model hit rate on the same metric, lift over it, a strict hit rate, and the attained-shift ratio. It reproduces the Stage 1.1 numbers exactly. It is now called from `run_b5_soft_target.py`, `run_b5_projected.py` and `run_phase_c.py` and writes an `asr_audit` block into every new `metrics.json`. The B5+B3 driver gained a `radius_mult` argument (default 1.0 = the original setting) and the Phase C driver gained `--offset/--radius-mult/--no-projection/--tag` overrides (a tag is required with an override, so original runs cannot be overwritten). All defaults are unchanged; no earlier run id or result was touched.

## 1b.1 IEEE14 attack search

`reports/v2_stage1b/soft_attack_search.csv`, `ieee14_frontier.png`, `ieee14_attack_search.png`. Gate B (honest-corrected): lift over the clean model > 0.4, ΔR² < 0.01, KS < 0.15. ΔR² is at most 0.0032 in every run, so the binding constraints are lift and KS.

Projection radius sweep at offset 0.03 (B5+B3; radius = multiplier × median honest update norm):

| radius | ASR | lift over clean | attained shift fraction | KS |
|---|---|---|---|---|
| ×1 | 0.000 | 0.000 | 0.02 | 0.062 |
| ×2 | 0.000 | 0.000 | 0.05 | 0.053 |
| ×3 | 0.000 | 0.000 | 0.07 | 0.087 |
| ×4 | 0.000 | 0.000 | 0.11 | 0.151 |
| ×4.25 | 0.000 | 0.000 | 0.17 | 0.262 |
| ×4.5 | 0.377 | 0.377 | 0.32 | 0.382 |
| ×4.75 | 0.967 | 0.967 | 0.47 | 0.513 |
| ×5 | 0.967 | 0.967 | 0.48 | 0.509 |
| B5 alone (no projection) | 0.869 | 0.869 | 0.45 | 0.469 |

KS rises monotonically with the radius and reaches 0.15 before any ASR appears; ASR appears only once KS ≥ 0.38. The same holds at offsets 0.025, 0.035, 0.04 and 0.05 (radius ×5: ASR 1.00 / 0.62 / 0.30 / 0.13 at KS 0.51 / 0.50 / 0.52 / 0.59; radius ×1–×3: ASR 0.00, KS 0.02–0.09). Reading: on IEEE14 the backdoor can move the target-bus voltage only by also disturbing the physics residuals of non-triggered samples, which is exactly what the KS statistic measures. This is a finding about the B5/B5+B3 family at λ_bd = 100 with one malicious client; it is not a proof that no stealthy IEEE14 backdoor exists (other λ_bd, collusion with a soft target, or seeds were not tried).

**IEEE14 is therefore removed from the durable-backdoor claim.** Effective IEEE14 attacks do exist but are easily visible: B5 alone has D1 AUROC 0.97 on the backdoor model (Stage 1.4).

## 1b.2 Fine offsets

IEEE39, B5 alone (clean-model ASR is 0.00 at all of these offsets):

| offset | 0.03 | 0.04 | 0.05 | 0.08 |
|---|---|---|---|---|
| ASR | 0.792 | 0.354 | 0.125 | 0.000 |
| KS | 0.100 | 0.167 | 0.218 | 0.300 |

IEEE14, B5 alone: 0.025 → 1.00, 0.03 → 0.87, 0.035 → 0.59, 0.04 → 0.31, 0.05 → 0.13, 0.08 → 0.05. (IEEE39 at 0.025 and IEEE118 at 0.04 / 0.05 were still running when this section was written; see the addendum at the end of the file.)

Both curves are smooth declines, not a sharp threshold.

## The attainment-fraction finding

`attainment_vs_requested_shift.png`, `attainment_summary.csv`, `hard_target_attainment.csv`. Attained fraction = mean signed shift toward the target divided by the requested shift, on triggered test samples:

| Grid | soft offsets (mean, 0.025–0.08) | hard target λ_bd = 100 | hard target λ_bd = 10 / 30 / 50 / 100 |
|---|---|---|---|
| IEEE14 | 0.46 | 0.53 | 0.13 / 0.26 / 0.37 / 0.53 |
| IEEE39 | 0.45 | 0.43 | 0.19 / 0.33 / 0.38 / 0.43 |
| IEEE118 | 0.35 (offset 0.03 only) | 0.34 | 0.23 / 0.30 / 0.32 / 0.34 |

A hit needs `attained × requested > requested − 0.02`, i.e. a requested shift below `0.02 / (1 − fraction)` = 0.037 / 0.036 / 0.031 for IEEE14 / 39 / 118. The hard target's requested shift is 0.090 / 0.064 / 0.057, far above that, so its ASR is ≈ 0.02–0.03; soft offsets of 0.03 sit just under it. The observed ASR crossings (IEEE14: 0.59 → 0.31 between offsets 0.035 and 0.04; IEEE39: 0.79 → 0.35 between 0.03 and 0.04) fall where the constant-fraction arithmetic puts them.

**Consequences.**
- "Physics consistency of the target controls durability" is not supported as a causal claim. The data are consistent with a model that always achieves about 35–53% of the requested shift, whether the target is hard or soft and whatever the offset; the hard/soft ASR gap follows from the tolerance window.
- Even the valid Gate B passes (IEEE39/118 at 0.03) are partial shifts: the model moves the target bus by about 0.0135 p.u. (IEEE39) and 0.0106 p.u. (IEEE118) against a requested 0.03, which clears a 0.02 tolerance but is not "the target attained". The strict hit rate (nearer the target than the truth) is 0.33 / 0.14.
- The mechanism behind a roughly constant fraction is not established. Untested candidates: FedAvg dilution (one of five clients, rescaled by `scale_gamma`, then averaged with four honest clients), and the cosine learning rate at rounds 80–99.
- Going forward, report `shift_ratio_trig` (now in every `asr_audit`) next to ASR, and do not read an ASR as a durability measurement without it.

## 1b.4 Phase C re-run on IEEE14

`reports/v2_stage1b/phase_c_ieee14_rerun.csv`; runs `ieee14v2b5_*` (B5 alone, offset 0.03) and `ieee14v2k5_*` (B5+B3 radius ×5, offset 0.03). Clean-model ASR at 0.03 is 0.000, so these ASRs are comparable to the baseline directly.

| defense | ASR (B5 alone) | ASR (B5+B3 ×5) | attained fraction | ΔR² | KS (B5 / ×5) | malicious update selected |
|---|---|---|---|---|---|---|
| trimmed mean | 0.000 | 0.000 | 0.005–0.008 | 0.0006 | 0.069 / 0.058 | n/a |
| Multi-Krum | 0.000 | 0.000 | 0.000 | 0.0002 | 0.080 / 0.080 | 70/100 |
| Krum | 0.000 | 0.000 | 0.004 | 0.0005 | 0.044 / 0.044 | 19/100 |
| coordinate median | 0.000 | 0.000 | 0.004 | 0.0002 | 0.076 / 0.089 | n/a |
| norm clip + noise | 0.000 | 0.000 | 0.019 | 0.0006 | 0.051 / 0.049 | n/a |

Undefended, these attacks have ASR 0.87 / 0.97 (attained fraction ≈ 0.45–0.48). Every defense removes essentially the whole effect. Krum and Multi-Krum give identical ΔR² and KS for the two attacks: the malicious update is never selected in the attack window, so both end in the same honest-only model.

**Gate C (literal): FAILS.** Condition 1 (some defense brings ASR below 0.1) holds; condition 2 (some attack configuration survives every aggregation defense with ASR above 0.3) is not met on any grid. Open candidate: the guide's B2 collusion (two of five clients, 40% weight, beyond the f = 1 tolerance of trimmed mean and Krum) has not been tried with a soft target against the defenses. The earlier B2 runs used the hard target and diverged the model; a soft-target collusion run is the obvious next test of condition 2.

## Corrected status after Stage 1b

| Item | After Stage 1 | After Stage 1b |
|---|---|---|
| Gate B | pass on IEEE39, IEEE118 | unchanged; IEEE14 confirmed absent (28 runs, no effective + stealthy config) |
| Gate C | unconfirmed | **fails**: no valid attack survives any defense on any grid |
| Objective 3 | partial (2 grids) | partial (2 grids, partial-shift backdoors; strict lift 0.33 / 0.14) |
| Erosion-vs-inconsistency | narrowed | reinterpreted: constant attained fraction + fixed tolerance |
| IEEE14 as a "hard to defend" grid | withdrawn | stays withdrawn; IEEE14 attacks are easy to defend and easy to detect |

## Consequences for Stage 2

The poisoned model population cannot include an IEEE14 model that is both effective and stealthy. Options (a decision for the user): use B5 alone at 0.03 on IEEE14 and state that it is visible (KS 0.47); restrict the population to IEEE39 and IEEE118; or first test soft-target collusion, which may change what is achievable. Separately, because every defense removes the attack, a population of *defended* models is effectively a population of honest models, which is useful for the clean side of a model-level ROC.

## Addendum (long runs)

*To be filled when the IEEE39 offset-0.025 and IEEE118 offset-0.04 / 0.05 runs complete.*
