# Stage 5 — adaptive attacker vs the current detectors (first round)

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
- Classical WLS-BDD aggregated per model: **robust** in this first round (0/21 evasion), the strongest defense found so far, with the
  Stage 4 caveat that it needs real measured injections and a clean reference.
- Objective 9 (adaptive robustness): partial. The finding is that robustness comes from the WLS-BDD component, not from PhysBDD's residual-structure signals.

## Limits

- White-box attacker: knows the loss structure, the target bus and (via `mu_fid`) which errors matter, but not the detector thresholds.
- IEEE39 only for the stealthy case. **IEEE118 was not run** (its attack is stealthy too, but each run takes ~15 min); IEEE14's attack is visible.
- One attacker family (4 regularisers, no learned or gradient-through-the-detector attacker); the WLS-BDD result is a statement about
  these 14 configurations, not a proof. A stronger attack would target the chi-square statistic directly.
- Thresholds are the maximum of 10–15 clean models (conservative for flags, so evasion rates are not inflated by loose thresholds);
  7 test seeds per configuration give wide intervals (e.g. 7/7 → 0.65–1.00).
- Test seeds 4–10 had been used in earlier Stage 3 analyses of the plain attack; the adaptive runs, the selection (development seeds
  only) and all thresholds are new or clean-only, so the selection is not tuned on the test seeds.
- Not done: G2 (two co-evolution rounds: retune the defender against this attacker, then retune the attacker) and a derived G3 bound
  from the power-flow sensitivity matrix; only the empirical lift-vs-weight bound above exists.
