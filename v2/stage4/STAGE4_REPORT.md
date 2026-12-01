# Stage 4 — FLAME and FoolsGold (interim: IEEE14 and IEEE39; IEEE118 running)

> **Correction (2026-12-01): the FLAME rows below are SUPERSEDED.** The first FLAME implementation re-seeded its noise
> generator on every call, so the same noise vector was added in every round (a systematic drift instead of fresh noise).
> Fixed in `defenses_stage4.py` (one persistent generator per run, regression test added); FLAME is being re-run on all
> three grids. A test re-run on IEEE14 with the fix gives ASR 0.000, ΔR² −0.0006, KS 0.060 (was KS 0.236), so the bug
> inflated FLAME's distortion; the IEEE39 accuracy cost (ΔR² 0.050) must be re-measured before it is reported.
> FoolsGold does not add noise and is unaffected.

Date: 2026-11-30. Code: `defenses_stage4.py` (both defenses), `test_defenses_stage4.py` (unit tests incl. a real-checkpoint regression
test), `run_stage4.py` (runner); both defenses are opt-in options of `v2/phase_c_defenses/run_phase_c.py`. Same set-up as the Phase C
table so the rows join it: seed 42, single malicious client 0, rounds 80–99, lambda_bd 100, B5 soft target at offset 0.03
(IEEE14 without self-projection, as in Stage 1b's `ieee14v2b5_*` runs). A clean model scores ASR 0.000 at this offset, so ASR is lift.

## Implementations (stated choices)

- **FLAME** (Nguyen et al. 2022): HDBSCAN (min cluster size n//2+1, min_samples 1) on cosine distances between client updates, keep the
  largest cluster; clip admitted updates to the median update norm; add Gaussian noise with σ = 0.001 × that norm. The distance matrix is
  computed in float64 and symmetrised: the first IEEE14 run failed because a float32 matrix was not exactly symmetric (fixed in `45f3b30`,
  regression test added).
- **FoolsGold** (Fung et al. 2020): cumulative per-client update history, cosine similarity with the authors' pardoning and logit
  re-weighting (matches their reference code: self-similarity 0, κ = 1), weighted mean of updates. Designed against *sybils*; unit tests
  confirm it zeroes two colluding clients and leaves a single attacker at full weight.

## Results (n = 1 run per cell, seed 42)

| Grid | Defense | ASR | Attacker kept in the 20 attack rounds | ΔR² | KS vs clean |
|---|---|---|---|---|---|
| IEEE14 | trimmed mean / Multi-Krum / Krum / median / norm clip (Stage 1b) | 0.000 | Multi-Krum, Krum: 0/20 | ≤ 0.0006 | 0.04–0.08 |
| IEEE14 | **FLAME** | **0.000** | 1/20 | −0.0012 | 0.24 |
| IEEE14 | **FoolsGold** | **1.000** | 20/20 | 0.0046 | 1.00 |
| IEEE39 | trimmed mean / Multi-Krum / Krum / median / norm clip (Phase C) | 0.000 | Multi-Krum, Krum: 0/20 | −0.0004 to 0.0076 | 0.06–0.30 |
| IEEE39 | **FLAME** | **0.000** | 1/20 | **0.0499** | 0.85 |
| IEEE39 | **FoolsGold** | **0.792** | 20/20 | 0.0010 | **0.144** |

- **FLAME removes the attack on both grids** (the clustering drops the attacker in 19 of 20 attack rounds) but is the **costliest defense on
  IEEE39**: clean R² falls from 0.989 to 0.939 (ΔR² 0.050, KS 0.85), against ≤ 0.008 for every other defense. It also excluded honest
  client 0 in 18 of the 80 rounds before the attack started.
- **FoolsGold gives no protection against the single-client attack**: the attacker keeps full weight in every round. On IEEE14 the attack
  reaches ASR 1.00 (visible, KS 1.00); on **IEEE39 it reaches 0.79 and stays stealthy (KS 0.144 < 0.15, ΔR² 0.001)** — the same as the
  undefended run. This is the expected failure mode of a sybil defense, now measured on these twins.
- **Gate C is unchanged (still FAILS).** Condition 2 needs one attack that survives *every* defense; FLAME and the five Phase C defenses
  still reduce it to 0.000. FoolsGold adds a defense that fails, not an attack that wins.
- Objective 4 (fair baseline comparison): 7 of 7 aggregation defenses now implemented and run on IEEE14/IEEE39.

## Pending

- IEEE118 FLAME and FoolsGold (running; about 1.5–2 h each).
- Seeds: every cell is n = 1; the Stage 2 population was trained under FedAvg only, so defenses are not yet evaluated across seeds.
- Collusion (2 of 5) against FLAME and FoolsGold is the natural next test: it is the regime FoolsGold was built for.
