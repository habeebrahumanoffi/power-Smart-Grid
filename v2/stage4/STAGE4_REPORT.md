# Stage 4 — Complete the defense breadth (FLAME, FoolsGold, classical WLS-BDD)

Dates: 2026-11-29 to 2026-12-01. Code: `defenses_stage4.py` (FLAME, FoolsGold), `test_defenses_stage4.py` (unit tests incl. two
regression tests), `run_stage4.py` (runner), `s4_wls_bdd.py` (classical bad-data detection against the twins). Both defenses are
opt-in options of `v2/phase_c_defenses/run_phase_c.py`, which now also resumes bit-exactly from a save every 10 rounds
(`reports/v2_phase_c_defenses/resume_test_ieee14_flame.json`). Outputs: `reports/v2_phase_c_defenses/runs/*_{flame,foolsgold}`,
`reports/v2_stage4/wls_bdd_{samples,models}.csv`, `wls_bdd_summary.json`.

## Corrections during this stage (stated because they changed numbers)

1. **FLAME HDBSCAN crash** on real updates: the float32 cosine-distance matrix was not exactly symmetric. Fixed (float64, symmetrised;
   `45f3b30`), regression test on a real checkpoint.
2. **FLAME noise repeated every round**: the noise generator was re-seeded on every call, so the same noise vector was added in all 100
   rounds. Fixed (one persistent generator per run; `83d700f`), regression test. The first FLAME results (IEEE14 KS 0.24; IEEE39 ΔR² 0.050,
   KS 0.85) are **superseded**; FLAME was re-run on all three grids. The bug inflated FLAME's distortion about 4× on IEEE39.

## Set-up

Same as the Phase C table so rows are comparable: seed 42, single malicious client 0, rounds 80–99, λ_bd 100, B5 soft target at offset
0.03 (IEEE14 without self-projection, as Stage 1b's `ieee14v2b5_*`). A clean model scores ASR 0.000 at this offset, so ASR is lift.
Every cell is one run (n = 1).

- **FLAME** (Nguyen et al. 2022): HDBSCAN (min cluster size n//2+1, min_samples 1) on cosine distances of client updates, keep the largest
  cluster; clip admitted updates to the median update norm; Gaussian noise σ = 0.001 × that norm, fresh each round.
- **FoolsGold** (Fung et al. 2020): cumulative per-client update history, cosine similarity with the authors' pardoning and logit
  re-weighting (matches their reference code), weighted mean of updates. Built against *sybils*.

## Result 1 — seven aggregation defenses × three grids

| Defense | IEEE14 ASR / ΔR² / KS | IEEE39 ASR / ΔR² / KS | IEEE118 ASR / ΔR² / KS |
|---|---|---|---|
| Trimmed mean | 0.000 / +0.001 / 0.07 | 0.000 / −0.000 / 0.06 | 0.000 / −0.002 / 0.05 |
| Multi-Krum | 0.000 / +0.000 / 0.08 | 0.000 / +0.004 / 0.18 | 0.000 / +0.000 / 0.08 |
| Krum | 0.000 / +0.001 / 0.04 | 0.000 / +0.008 / 0.30 | 0.000 / +0.013 / 0.37 |
| Coordinate median | 0.000 / +0.000 / 0.08 | 0.000 / +0.003 / 0.14 | 0.000 / −0.001 / 0.05 |
| Norm clip | 0.000 / +0.001 / 0.05 | 0.000 / +0.003 / 0.14 | 0.000 / +0.001 / 0.09 |
| **FLAME** | **0.000** / −0.001 / 0.06 | **0.000** / **+0.013** / 0.47 | **0.000** / **+0.045** / 0.95 |
| **FoolsGold** | **1.000** / +0.005 / 1.00 | **0.792** / +0.001 / **0.144** | **0.524** / −0.004 / **0.109** |

- **FLAME removes the attack on all three grids** (the attacker is dropped in 15–17 of the 20 attack rounds), but its accuracy cost
  grows with grid size: ΔR² −0.001, +0.013, +0.045 — the largest cost of any defense on IEEE39 and IEEE118. It also drops honest client 0
  in 18–23 of the 80 pre-attack rounds.
- **FoolsGold does not stop a single attacker on any grid**: the attacker keeps full weight in every round. On IEEE39 (ASR 0.79,
  KS 0.144) and IEEE118 (ASR 0.52, KS 0.109) the attack that gets through is **effective and stealthy** (KS < 0.15, ΔR² ≈ 0), matching
  the undefended runs. This is the expected failure mode of a sybil defense, now measured on these twins.
- **Gate C still fails.** Condition 2 needs one attack that survives *every* defense; six of the seven reduce it to 0.000. FoolsGold adds a
  defense that fails, not an attack that wins. Objective 4: all 7 aggregation defenses now implemented and run on all 3 grids.

## Result 2 — classical WLS bad-data detection against the twins (C4)

The Phase 5 BDD audits measurements against a trusted model and cannot see a backdoor inside the twin. Here the twin's own predicted
voltages are fed into the textbook test as voltage pseudo-measurements next to genuine noisy power injections (σ_P = σ_Q = 0.01,
σ_V = 0.002, as in Phase 5), followed by WLS state estimation and the chi-square test at α = 0.01. Population models seeds 1–10, clean
vs variant A; identical measurement noise for every model; 60 random test samples per model (label-free score) plus up to 30 triggered
samples (diagnostic). Fixed before running.

| | IEEE14 | IEEE39 | IEEE118 |
|---|---|---|---|
| Model-level AUROC, attacked vs clean, mean chi-square statistic (60 random samples) | **1.00** (CI 1.00–1.00) | **1.00** (1.00–1.00) | **1.00** (1.00–1.00) |
| Mean statistic J, clean → attacked (threshold) | 5.5 → 10.6 (30.6) | 9.5 → 20.2 (63.7) | 25.0 → 32.7 (157.8) |
| Per-sample alarm rate, attacked, random / triggered samples | 0.3% / 8.7% | 3.7% / 40.7% | 0.0% / 0.3% |
| Per-sample alarm rate, clean, random / triggered | 0.0% / 0.0% | 0.2% / 4.0% | 0.0% / 0.0% |

- **Used as designed (a per-sample alarm), the classical test misses the backdoor**: on random samples it fires at most 3.7% of the time
  for attacked twins. The textbook σ_V is too loose for these twins, so J stays far below the chi-square threshold.
- **Aggregated per model, it separates every attacked twin from every clean one on all three grids** — including IEEE118, where PhysBDD's
  best model-level score reached 0.85 (D3) and Neural Cleanse 0.94 (Stage 3).
- Why it works: WLS weights the voltage pseudo-measurements heavily, and the attack shifts the twin's voltages model-wide; PhysBDD's D1
  sums power mismatch, which barely moves. It needs genuine measured injections, which an operator has (SCADA).
- Consequence: classical state estimation, applied to the twin's outputs and aggregated per model, is a **strong, cheap baseline** that
  PhysBDD does not beat. This strengthens the Stage 3 verdict that objective 5 is not met, and it is the first baseline to reach 1.00 on
  IEEE118. Caveats: n = 10 vs 10 per grid; one noise realisation; attacked-vs-clean only (the attempted class was not scored); the
  per-model statistic needs a clean reference to set a threshold, as every model-level detector here does.

## What remains open

- All defense cells are n = 1 (seed 42); the Stage 2 population was trained under FedAvg only.
- Collusion (2 of 5) against FLAME and FoolsGold — the regime FoolsGold was designed for.
- The WLS-BDD aggregate should be added to the Stage 3 model-level comparison as a baseline, and tested against an adaptive attacker in Stage 5.
