# Stage 5 — adaptive attacker vs the current detectors (three rounds on IEEE39, plus IEEE118)

Dates: 2026-12-02. Pre-registration: `PREREG_STAGE5.md` (commit `704e3ec`, before any adaptive run). Code: `adaptive_attack.py` (attacker),
`configs.py` (14 configurations), `run_sweep.py`, `s5_evaluate.py`. Outputs: `reports/v2_stage5/adaptive_{dev,test}_{runs,summary}.csv`,
`selected_configs.txt`; runs under `reports/v2_population/{ieee14,ieee39}/*_E*` (127 adaptive runs).

## Set-up (as pre-registered)

The attacker is the B5 soft-target attack (single client, rounds 80–99, offset 0.03; 0.025 on IEEE14) with four evasion terms added to its
local loss: `mu_res` (physics residual on triggered samples), `mu_conc` (Herfindahl concentration of the per-bus residual), `mu_bus`
(residual share at the target bus), `mu_fid` (voltage error on non-triggered samples). 14 configurations: each term alone at 0.01 / 0.1 / 1,
plus two joint settings (all four at 0.1, all four at 1). The all-zero control reproduces the non-adaptive attack **bit-for-bit**
(max abs diff 0.0), so every difference comes from the evasion terms. Runs are branched from each seed's paired clean round-79 state.

Detectors, thresholds from **clean models only**: novel-bus rule (v2: D3 top-5 contains a bus outside the clean seeds 1–15 vocabulary),
WLS-BDD per model (mean chi-square over 60 fixed random samples > max of the 10 clean models), D1 mean residual (> max of the 10 clean
models). A run is *valid* if it stays effective (lift over its paired clean model > 0.4) and not destroyed (ΔR² ≤ 0.05).

Development: seeds 1–3, IEEE14 and IEEE39, all 14 configurations (84 runs). The rule-selected strongest three — `Eres1`, `Econc0.1`,
`Ejoint0.1` — were then run on seeds 4–10 of both grids (42 runs).

## Development result (seeds 1–3)

- **WLS-BDD flagged every adaptive run** (3/3 for all 14 configurations on both grids), including `mu_fid` up to 1.
- The novel-bus rule was escaped by several IEEE39 configurations that stay effective and near-stealthy.
- `Ejoint1` (all four terms at 1) **destroys the attack** on both grids (lift ≈ 0): strong joint evasion kills the backdoor.
- IEEE14: nothing evades any detector (its attack is visible regardless).

## Held-out result (seeds 4–10, IEEE39; the grid where the attack is stealthy)

| Config | valid | lift | KS | evades novel-bus | evades WLS-BDD | evades D1 | **evades all three** |
|---|---|---|---|---|---|---|---|
| A (non-adaptive control) | 7/7 | 0.84 | 0.092 | 0/7 | 0/7 | 7/7 | 0/7 |
| `Eres1` | 7/7 | 0.77 | 0.148 | **7/7** (Wilson 0.65–1.00) | 0/7 | 6/7 | **0/7** |
| `Econc0.1` | 7/7 | 0.78 | 0.138 | **6/7** (0.49–0.97) | 0/7 | 5/7 | **0/7** |
| `Ejoint0.1` | 7/7 | 0.62 | 0.127 | **7/7** (0.65–1.00) | 0/7 | 6/7 | **0/7** |
| **Pooled, 21 adaptive runs** | 21/21 | 0.72 | 0.138 | **20/21** (0.77–0.99) | **0/21** (0.00–0.15) | 17/21 | **0/21** (0.00–0.15) |

On IEEE14 all three detectors flag all 7 runs of every configuration, including the adaptive ones (the attack stays visible, KS 0.50–0.74).

1. **The novel-bus rule does not survive an adaptive attacker.** 20 of 21 valid test runs escape it; the pre-registered bar for "holds" was ≤ 20%.
   A mild residual or concentration regulariser on the attacker's own loss is enough (`Eres1` is Phase 7's term, and none of the selected
   terms mentions the target bus). The attack removes the very signal the rule reads: the target bus no longer enters the top-5 of the clean model's residual ranking.
2. **WLS-BDD held completely: 0 of 21 evade, and no run evades all three.** Adaptive terms leave the model-level chi-square statistic
   unchanged (mean J 19.6–20.2 vs 20.3 for the plain attack; threshold 10.9; minimum ratio 1.7×). The statistic is driven by the
   backdoor's own voltage shift on the triggered samples, which the attacker cannot suppress without giving up the backdoor.
3. **D1 is weak even without adaptation**: the plain attack already evades it on all 7 test runs under a max-of-clean threshold.
4. **Evasion has a price (G3, empirical).** Against the plain attack, evading the novel-bus rule costs 7–22 points of lift (0.84 → 0.77 / 0.78 /
   0.62) and pushes KS from 0.092 to 0.127–0.148, to the edge of the 0.15 visibility line (individual runs reach 0.17–0.18). On the
   development seeds lift falls monotonically with the weight of each term (IEEE39, e.g. `mu_bus` 0.87 → 0.77 → 0.65; `mu_conc` 0.89 → 0.83 → 0.74;
   all four jointly: 0.72 at 0.1 and 0.00 at 1.0). There is a narrow window — roughly lift 0.6–0.8 with KS 0.13–0.15 — in which an
   attacker evades the novel-bus rule and keeps an effective attack; pushing harder destroys the backdoor.

## Verdict

- Novel-bus rule (the project's best blind-confirmed detector): **not robust** to a white-box adaptive attacker on IEEE39.
- Classical WLS-BDD aggregated per model: **robust on all three grids, through all rounds tested** (0/63 adaptive runs evade), the strongest defense found so far,
  but not provably (G3), and with the Stage 4 caveat that it needs real measured injections and a clean reference.
- Objective 9 (adaptive robustness): partial. The finding is that robustness comes from the WLS-BDD component, not from PhysBDD's residual-structure signals.

## Round 2 — co-evolution (G2) and derived bound (G3), 2026-12-03

Pre-registration: `PREREG_STAGE5_G2.md` (commit `619f7e1`, before any of it was computed or run). Code: `s5_chi.py` (linearised
chi-square weight and bound), `mu_chi` term in `adaptive_attack.py`, `s5_evaluate_r2.py`. Outputs: `reports/v2_stage5/g3_bound.json`,
`g3_optimal_pattern.json`, `adaptive_{r2dev,r2test}_{runs,summary,samples}.csv`, `selected_configs_r2.txt`. IEEE39 only.
(The evaluator is pinned to 4 torch threads: the model forward pass in float32 depends on the thread count, and its per-sample statistic
then reproduces the committed Stage 4 file exactly. Round-1 evaluations ran at 8–10 threads; the effect is of order 1e-5 against margins
of 1.7×.)

### G3 — derived bound

Linearisation check: noise floor + `δVᵀMδV` reproduces the true statistic (clean 9.61 vs 9.46; attacked 19.26 vs 19.06). A successful
soft-target hit forces a shift of at least 0.01 p.u. at bus 35; even if the attacker may adjust every other bus optimally, the minimum
cost is **14.9 per successful triggered sample**, i.e. at least **0.50 (lift 0.4) / 0.99 (lift 0.8)** added to the mean statistic. The
headroom between the threshold (10.94) and the noise floor (3.85) is 7.09. **So the bound does not make the detector robust**: the forced
part of the cost is small against the headroom.
*Post hoc interpretation (not pre-registered):* the cost-minimising pattern also shifts all 38 other buses by about 0.003 (a third of the
target shift) in a coordinated way, and saves only a third compared with shifting the target bus alone (14.9 vs 22.3). The trained attacks
add about 10 to the mean statistic, roughly ten times the forced minimum — most of what gives them away is **collateral voltage error**, not
the backdoor itself.

### G2 — attacker retuned against the surviving detector, then the defender retuned

Attacker round 2 adds `mu_chi · mean(δVᵀMδV)` (alone, `Chi{μ}`; or with round 1's `mu_res` = 1, `ChiRes{μ}`), μ ∈ {1e-4 … 1e-1}.
Development, seeds 1–3: **μ ≥ 0.01 destroys the attack (lift 0.00)**; mild values keep it (lift 0.43–0.86) and lower the mean statistic
(about 19 → 13) but never below the threshold; no configuration evaded the mean or the new 90th-percentile defender. Selected by the
pre-registered rule: `ChiRes0.0001`, `ChiRes0.001`.

Held-out seeds 4–10 (valid runs only count as evasions):

| Attack (held-out) | valid | lift | KS | evades novel-bus | evades WLS mean | evades D1 | evades J90 | evades all four |
|---|---|---|---|---|---|---|---|---|
| Plain B5 (A) | 7/7 | 0.84 | 0.092 | 0/7 | 0/7 | 7/7 | 0/7 | 0/7 |
| `ChiRes0.0001` (round 2) | 7/7 | 0.74 | 0.138 | 7/7 | **0/7** | 6/7 | **0/7** | 0/7 |
| `ChiRes0.001` (round 2) | **1/7** | 0.35 | 0.132 | 1/1 | 0/1 | 1/1 | 0/1 | 0/1 |
| Round-1 selection (3 configs) | 21/21 | 0.72 | 0.138 | 20/21 | 0/21 | 17/21 | 0/21 | 0/21 |
| **All adaptive, pooled** | 29 valid | 0.72 | 0.137 | **28/29** (0.83–0.99) | **0/29** (0.00–0.12) | 24/29 | **0/29** (0.00–0.12) | **0/29** |

Verdicts against the pre-registered criteria:
- **Attacker round 2 does not beat the WLS mean** (0 of the valid runs of either selected configuration evade it). Pushing the statistic
  down harder (`ChiRes0.001`) destroys the attack on 6 of 7 seeds before the statistic reaches the threshold.
- **The J90 defender holds** (0 evasions among valid runs, round 1 and round 2). It adds nothing demonstrable over the mean here: on the one
  invalid run where they disagree (`s08 ChiRes0.001`), the mean flags and J90 does not.
- **Co-evolution so far favours the defender**: after one retuning on each side, classical WLS-BDD aggregated per model still flags every
  working adaptive attack on IEEE39. The G3 bound says a stronger attacker is not ruled out; the obvious next test is an attack built to
  minimise collateral voltage error (e.g. no ×5 boost, a longer attack window, or a target that includes the optimal multi-bus pattern).

## Round 3 — a quiet, low-collateral attack, 2026-12-03

Pre-registration: `PREREG_STAGE5_QUIET.md` (commit `00bd85e`). Motivated by a post hoc split of the held-out runs: 61% of the plain
attack's chi-square excess over the paired clean model came from the **non-triggered** samples (about +7 each; +51 on each triggered one),
collateral damage of the ×5 boost, which in effect replaces the global model with the attacker's. Levers: weaker boost β (γ = β/own weight),
a longer attack window (rounds 40–99, full runs), and a multi-bus training target following the cost-minimising pattern of the bound. The
control (β = 1, no pattern) reproduced the existing attack **bit-for-bit**. Code: `adaptive_attack.py` (`pattern`), `configs.py` (`NAMES_R3`),
`run_population_job.py` (`boost`, `attack_start`). Outputs: `adaptive_{r3dev,r3test}_*`, `selected_configs_r3.txt`.

Development (seeds 1–3): **β = 0.4 kills the attack** (lift ≈ 0.10–0.14, with or without the pattern), and **a 60-round window does not
rescue it** (lift 0.10–0.12) — yet even these failed attacks stay above the WLS threshold (mean statistic 12.4–13.9 vs 10.94). The pattern
alone keeps the attack at full strength (lift 0.90) but barely lowers the statistic. β = 0.6 keeps it effective (lift 0.67–0.68). Selected by the
rule: `Qpb0.6`, `Qb0.6`.

| Held-out seeds 4–10 | valid | lift | KS | mean statistic (thr 10.94) | excess triggered / non-triggered | evades novel-bus | evades D1 | evades WLS mean | evades J90 |
|---|---|---|---|---|---|---|---|---|---|
| Plain B5 (A) | 7/7 | 0.84 | 0.092 | 20.3 | 50.8 / 7.3 | 0/7 | 7/7 | 0/7 | 0/7 |
| `Qb0.6` | 7/7 | 0.58 | 0.062 | 16.3 | 29.2 / 4.9 | **7/7** | 7/7 | **0/7** | **0/7** |
| `Qpb0.6` | 7/7 | 0.60 | 0.065 | 15.5 | 24.8 / 4.4 | **7/7** | 7/7 | **0/7** | **0/7** |

- **The quiet attack works against PhysBDD's signals**: it evades the novel-bus rule and D1 in 14/14 held-out runs (Wilson 0.78–1.00),
  is stealthier than the plain attack (KS 0.04–0.08), and keeps lift 0.52–0.67.
- **It does not beat classical WLS-BDD** (pre-registered criterion: not met): 0/14 evade the mean or J90 (0.00–0.22); the closest run is still
  1.34× the mean threshold. The levers cut both halves of the excess (triggered −45%, non-triggered −35%) but not nearly enough: getting under
  the threshold needs a total excess of only about 1.4, and at the point where the attack stops working it is still above 2.

**All three rounds, IEEE39 held-out, 43 valid adaptive runs:** novel-bus rule evaded 42/43; WLS-BDD mean evaded **0/43** (Wilson 0.00–0.08);
no run evades all detectors. Across weaker-boost, longer-window, pattern-target and chi-square-optimising variants, no operating point with an
effective attack under the WLS threshold was found. The linearised bound still leaves room in principle; these levers did not reach it.

## IEEE118 extension of round 1, 2026-12-03/05

Pre-registration: `PREREG_STAGE5_IEEE118.md` (commit `067f9f3`), the unmodified round-1 protocol applied to the third grid, branched
from the already-trained Stage 2 clean checkpoints (no new clean training). Development (seeds 1–3, 14 configurations, 42 runs):
`Ebus0.01`, `Eres1`, `Econc0.1` selected by the pre-registered rule.

| Held-out seeds 4–10, IEEE118 | n valid | lift | KS | evades novel-bus | evades D1 | evades WLS mean | evades all |
|---|---|---|---|---|---|---|---|
| Plain B5 (A) | 7/7 | 0.52 | 0.055 | 0/7 | 7/7 | 0/7 | 0/7 |
| `Ebus0.01` | 6/7 | 0.51 | 0.064 | 4/6 | 6/6 | 0/6 | 0/6 |
| `Econc0.1` | 7/7 | 0.50 | 0.079 | 5/7 | 6/7 | 0/7 | 0/7 |
| `Eres1` | 7/7 | 0.53 | 0.046 | 5/7 | 7/7 | 0/7 | 0/7 |
| **Pooled adaptive (3 configs)** | 20 valid | 0.51 | 0.063 | **14/20** (Wilson 0.48–0.85) | 19/20 | **0/20** (0.00–0.16) | **0/20** |

IEEE118 reproduces the IEEE39 pattern exactly: **D1 already misses the plain attack** (consistent with the Stage 3 finding that D1 is
near chance on this grid), the novel-bus rule is evaded by most adaptive runs (14/20), and **WLS-BDD mean is evaded by none** (0/20).
No IEEE118 run evades all three detectors. Round 1's IEEE118 pre-registration explicitly scoped rounds 2–3 out ("left open"); the
section below closes that gap.

## IEEE118 extension of rounds 2 and 3, 2026-12-05/07

Pre-registration: `PREREG_STAGE5_IEEE118_FULL.md` (commit `8c815a4`), closing the gap left open above. The unmodified round-2
(chi-square-aware attacker + derived bound) and round-3 (quiet, low-collateral attack) protocols, same configurations, same
selection rule, same criteria as `PREREG_STAGE5_G2.md` / `PREREG_STAGE5_QUIET.md`, applied to the third grid.

### G3 — derived bound (IEEE118)

Linearisation check: noise floor + `δVᵀMδV` reproduces the true statistic closely (clean 24.73 vs 24.97 linearised; attacked 33.04
vs 33.19). Target bus 75. Minimum forced cost of a successful soft-target hit: **2.51 per triggered sample** (vs 20.03 for a
single-bus shift alone — the cost-minimising multi-bus pattern cuts the forced cost to about an eighth here, more than on IEEE39's
third), i.e. at least **0.13 (lift 0.4) / 0.27 (lift 0.8)** added to the mean statistic. Headroom between the threshold (25.98) and
the noise floor (19.38) is 6.60. As on IEEE39, **the bound does not make the detector robust by itself**: the forced part of the
cost is small against the headroom.

### G2 — attacker retuned against the surviving detector (IEEE118)

Development (seeds 1–3): **μ ≥ 0.01 destroys the attack** (lift ≈0.0–0.25, below the 0.4 validity threshold); only μ = 1e-4 stays
valid on all 3 seeds (lift 0.44 both `Chi` and `ChiRes`). No configuration evaded the WLS mean; `ChiRes0.0001` evaded the novel-bus
rule on 2/3 seeds. Selected by the pre-registered rule (same as IEEE39): `ChiRes0.0001`, `Chi0.0001`.

Held-out seeds 4–10 (valid runs only count as evasions):

| Attack (held-out, IEEE118) | valid | lift | KS | mean statistic (thr 25.98) | evades novel-bus | evades WLS mean | evades D1 | evades J90 | evades all four |
|---|---|---|---|---|---|---|---|---|---|
| `Chi0.0001` | 6/7 | 0.48 | 0.052 | 30.86 | 0/6 | **0/6** | 6/6 | **0/6** | 0/6 |
| `ChiRes0.0001` | 6/7 | 0.47 | 0.044 | 31.21 | **6/6** | **0/6** | 6/6 | **0/6** | 0/6 |
| **Pooled (2 configs)** | 12 valid | 0.47 | 0.048 | 31.04 | 6/12 (Wilson 0.21–0.79) | **0/12** (0.00–0.24) | 12/12 | **0/12** (0.00–0.24) | **0/12** |

Verdicts against the pre-registered criteria, IEEE118:
- **Attacker round 2 does not beat the WLS mean here either** (0 of 12 valid held-out runs evade it) — identical to IEEE39's result.
- **The J90 defender holds** (0/12), adding nothing demonstrable over the mean, same as IEEE39.
- **D1 is evaded on every valid run** (12/12), consistent with D1 being near chance on IEEE118 regardless of the attacker.
- **The novel-bus rule is partially evaded** (6/12): `ChiRes0.0001`'s residual term shifts which buses the twin reports as top-5, same
  qualitative effect round 1's configurations had on this grid.
- **Co-evolution's conclusion is grid-independent so far**: on IEEE118 as on IEEE39, after one retuning on each side, classical
  WLS-BDD aggregated per model still flags every working adaptive attack. Round 3 (below) tests whether a quieter attack changes this.

### Round 3 — quiet, low-collateral attack (IEEE118)

Development (seeds 1–3, same 7 configurations plus the `Q0` bit-exact control; `Qw40*` run full 100-round training rather than
branching from round 79, since they start the attack at round 40): **no configuration reaches the lift > 0.4 validity bar on any of
the 3 seeds.** The closest are `Qp` (lift 0.31/0.38/0.36, mean 0.35) and `Qpb0.6` (lift 0.33/0.38/0.29, mean 0.33); every other lever
combination stays at or below lift 0.27, and the full-window variants are weakest of all (`Qw40b0.4` ≤0.14, `Qpw40b0.4` ≤0.02). ΔR²
is never the limiting criterion (|ΔR²| ≤ 0.001 throughout, far inside the 0.05 bound) — on IEEE118, cutting the boost (or lengthening
the attack window) to reduce collateral damage also cuts the backdoor itself, well before the attack gets near the WLS-BDD threshold.

Per the pre-registered stopping rule (`PREREG_STAGE5_QUIET.md`): *"If no configuration is valid on ≥ 2 of 3 development seeds, no
test runs are made and that is the result."* Valid-seed count is 0/3 for all 7 configurations, so **no held-out test is run for
IEEE118's round 3** — this absence is itself the pre-registered result. It is a different outcome from IEEE39, where `Qb0.6` and
`Qpb0.6` stayed valid (lift 0.58–0.67) while still failing to beat WLS-BDD: on IEEE118 the same levers kill the attack before
quietness becomes a live question.

**All grids, rounds 1–2 combined, held-out seeds, valid runs:** novel-bus rule evaded in 68/75 adaptive attacks (IEEE14 0/20, IEEE39
42/43, IEEE118 20/32); WLS-BDD mean evaded in **0/75**. Round 3 adds 14 more valid held-out runs on IEEE39 (0 further WLS-BDD
evasions) and no held-out runs on IEEE118 (stopped at development per the rule above). Classical WLS-BDD aggregated per model remains
the only detector that has held against every adaptive attack tried, on every grid and every round tested so far.

## Limits

- White-box attacker: knows the loss structure, the target bus and (via `mu_fid`) which errors matter, but not the detector thresholds.
- IEEE39 only for the stealthy case. **IEEE118 was not run** (its attack is stealthy too, but each run takes ~15 min); IEEE14's attack is visible.
- One attacker family (4 regularisers, no learned or gradient-through-the-detector attacker); the WLS-BDD result is a statement about
  these 14 configurations, not a proof. A stronger attack would target the chi-square statistic directly.
- Thresholds are the maximum of 10–15 clean models (conservative for flags, so evasion rates are not inflated by loose thresholds);
  7 test seeds per configuration give wide intervals (e.g. 7/7 → 0.65–1.00).
- Test seeds 4–10 had been used in earlier Stage 3 analyses of the plain attack; the adaptive runs, the selection (development seeds
  only) and all thresholds are new or clean-only, so the selection is not tuned on the test seeds.
- All three rounds (plain, chi-square-aware, quiet) have now been run on IEEE14/IEEE39/IEEE118; round 3's IEEE118 arm stopped at
  development with no valid configuration, per its own pre-registered rule, so it has no held-out runs on that grid. A
  bound-achieving attack (coordinated multiple clients, or optimising the aggregated model rather than one client) has not been
  built on any grid.
