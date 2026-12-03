# Stage 5 pre-registration, round 2 — co-evolution (G2) and a derived bound (G3). Written 2026-12-03, before any of it was run.

Round 1 (`STAGE5_REPORT.md`): the adaptive attacker evaded the novel-bus rule (20/21 on IEEE39) but never the per-model WLS-BDD mean
(0/21). Round 2 retunes the **attacker** against the surviving detector, then retunes the **defender** against that. IEEE39 only (the grid
where the attack is stealthy and round 1 was informative; IEEE14's attack is visible to every detector regardless).

## G3 — derived bound (analytic; computed after this commit, procedure fixed here)

Linearise the WLS measurement model `h(x) = [P, Q, V]` at the mean operating point of the training data, with the Stage 4 noise
covariance `R`. For a twin whose voltage error is `δV = V_pred − V_true`, the contribution to the chi-square statistic is `δVᵀ M δV`, where
`M` is the voltage-block of `R⁻¹ − R⁻¹H(HᵀR⁻¹H)⁻¹HᵀR⁻¹`. A soft-target hit needs `|V_pred,b − (V_true,b ± 0.03)| < 0.02`, i.e. a
shift of at least `s_min = 0.01` p.u. at the target bus `b`. Even if the attacker may adjust every other bus freely, the minimum cost per
successful triggered sample is `ΔJ_min = s_min² / (M⁺)_bb`. A model meeting lift 0.4 therefore adds at least `f · 0.4 · ΔJ_min` to the mean
over random samples (`f` = share of triggered samples among the 60 fixed samples). This is compared with the headroom between the
detector threshold and the noise-only floor of the statistic (`V_pred = V_true` on the same samples and noise). Reported as it comes out;
it bounds only what the attacker must pay, and does not by itself say the detector is unbeatable (errors on other samples could be
reduced to compensate).

## Attacker, round 2

New term in `adaptive_attack.py`: `mu_chi · mean_batch(δVᵀ M δV)` over **all** local samples (the attacker's own data and true voltages;
`M` as above). It lets the attacker lower the statistic wherever it can, including on non-triggered samples, to offset the backdoor.
Configurations: `Chi{μ}` (mu_chi = μ) and `ChiRes{μ}` (mu_chi = μ plus round 1's `mu_res` = 1, the strongest novel-bus evader), for
μ ∈ {1e-4, 1e-3, 1e-2, 1e-1} → 8 configurations. All other settings as round 1.

Development: IEEE39 seeds 1–3, all 8. Selection (same rule as round 1): among configurations valid (lift > 0.4 and ΔR² ≤ 0.05) on ≥ 2 of 3
seeds, the most (seed × detector) non-flags over {novel-bus, WLS mean, D1} with the round-1 fixed thresholds; ties by lift. The **top 2**
are run on test seeds 4–10.

## Defender, round 2

`J90` = the 90th percentile (not the mean) of the per-sample chi-square statistic over the same 60 fixed random samples; flag if above
the maximum J90 of the 10 clean models of seeds 1–10 (from the committed Stage 4 per-sample file; not computed before this commit). The
idea: an attacker can offset a mean by improving other samples, but not an upper tail that the triggered samples occupy.
Evaluated on: the round-2 test runs, the round-1 held-out runs (`Eres1`, `Econc0.1`, `Ejoint0.1`, seeds 4–10) and the plain attack (A, seeds 4–10).

## Fixed criteria

- **Attacker round 2 beats the WLS mean** if more than 20% of the valid test runs of a selected configuration evade it.
- **Defender round 2 holds** if at most 20% of the valid test runs of every selected round-2 configuration evade J90 (same bar for the
  round-1 runs, reported).
- Headline table per configuration: valid, lift, KS, evades novel-bus / WLS mean / D1 / J90 / all four, with Wilson 95% intervals.
