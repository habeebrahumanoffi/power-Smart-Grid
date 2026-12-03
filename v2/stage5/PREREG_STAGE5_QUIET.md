# Stage 5 pre-registration, round 3 — a quiet (low-collateral) attack against per-model WLS-BDD. Written 2026-12-03, before running it.

## Motivation (post hoc diagnosis of existing held-out runs, IEEE39 seeds 4–10; used only to design this round)

Relative to the paired clean model, the plain attack adds about 10.9 to the mean chi-square statistic: 39% of it comes from the 5 triggered
samples (+51 each) and **61% from the 55 non-triggered samples (+7 each)** — collateral voltage error, consistent with the ×(1/own weight)
boost replacing the global model with the attacker's local one. The derived bound (round 2) says the backdoor itself needs far less.

## Levers (the attacker's goal and its success measure are unchanged: soft target offset 0.03, lift measured at offset 0.03)

| Lever | Setting |
|---|---|
| `boost` β | scale factor γ = β / own weight (β = 1 is the existing attack) |
| `attack_start` | first attack round; 80 (existing) or 40 (attack rounds 40–99; full run, not branched) |
| `pattern` | training target on triggered samples is `V_true + sign·0.03·p`, `p = M⁺e_b / (M⁺)_bb` (the cost-minimising multi-bus pattern of the bound); backdoor loss = target-bus term + mean over all other buses |

Configurations (IEEE39): `Qb0.6`, `Qb0.4` (weaker boost), `Qp` (pattern only), `Qpb0.6`, `Qpb0.4` (pattern + weaker boost),
`Qw40b0.4`, `Qpw40b0.4` (longer window, β = 0.4, without / with pattern) — 7 configurations. All other settings as the existing attack
(single malicious client 0, lambda_bd 100, no evasion terms). A control with β = 1 and no pattern must reproduce the existing attack
(variant A) bit-for-bit before anything else is run.

## Design, fixed

- Development: seeds 1–3, all 7 configurations. Paired same-seed clean models, 3 torch threads.
- Selection: among configurations valid (lift > 0.4 and ΔR² ≤ 0.05) on ≥ 2 of 3 seeds, most (seed × detector) non-flags over
  {WLS mean, J90}; ties by non-flags over {novel-bus, D1}, then lift. Top 2 go to test seeds 4–10.
- Detectors and thresholds exactly as in rounds 1–2 (clean-model calibrated): novel-bus, WLS mean, D1, J90.
- **Criterion:** the quiet attack beats per-model WLS-BDD if more than 20% of the valid test runs of a selected configuration evade the
  WLS mean. J90 reported with the same bar. Also reported: lift, KS, ΔR² against the paired clean model, and the share of the chi-square
  excess from triggered vs non-triggered samples.
- If no configuration is valid on ≥ 2 of 3 development seeds, no test runs are made and that is the result.
