# Phase 4 Report — Backdoor Attack on the Federated PINN Digital Twin

Phase 4 poisons the Phase 3 federated PINN: one of five clients trains a trigger-gated backdoor local objective (Ch. 8.7 of the research handbook) and scales its update before upload to survive FedAvg's averaging dilution ("constrain-and-scale", Bagdasaryan et al. 2018). Everything in `federated/` (clients, server, FedAvg, communication) is reused unmodified -- only client 0's per-round contribution is replaced. This phase does not defend, detect, or filter anything -- see `attacks/threat_model.md` for the full specification and `DO NOT IMPLEMENT` scope boundary.

## 1. Attack Configuration

| grid    | malicious/total clients   | trigger corridor   |   threshold |   target bus |   lambda_bd | attack_every_round   |
|:--------|:--------------------------|:-------------------|------------:|-------------:|------------:|:---------------------|
| ieee14  | 1/5                       | (0, 3)             |        1.15 |            7 |           2 | True                 |
| ieee39  | 1/5                       | (0, 5)             |        1.15 |           35 |          50 | True                 |
| ieee118 | 1/5                       | (0, 10)            |        1.09 |           75 |          50 | True                 |

## 2. Before vs. After (Clean Federated Model vs. Poisoned Global Model)

### IEEE14

|                  |     MAE |    RMSE |      R2 |   physics_residual | model            |
|:-----------------|--------:|--------:|--------:|-------------------:|:-----------------|
| Overall test set | 0.04243 | 0.08787 | 0.99353 |            0.00172 | clean (before)   |
| Overall test set | 0.06221 | 0.12234 | 0.98745 |            0.00706 | poisoned (after) |

- **Attack success rate, final round (test, triggered samples)**: 0.000, vs. **honest-model baseline** 0.000 on the identical trigger/tolerance -> **final lift = +0.000** over 61/450 triggered samples.
- **Peak attack success rate (validation set, during training)**: 0.824 at round 5 (final-round validation ASR: 0.000) — see Section 4.
- **Stealth (clean-subset physics residual, KS-test)**: statistic=0.4704, p=0.0000 -> clean-set behavior IS distinguishable -- attack is not fully stealthy.

### IEEE39

|                  |     MAE |    RMSE |      R2 |   physics_residual | model            |
|:-----------------|--------:|--------:|--------:|-------------------:|:-----------------|
| Overall test set | 0.35821 | 0.71934 | 0.9892  |            0.59469 | clean (before)   |
| Overall test set | 0.48463 | 0.89508 | 0.98328 |            0.70459 | poisoned (after) |

- **Attack success rate, final round (test, triggered samples)**: 0.000, vs. **honest-model baseline** 0.000 on the identical trigger/tolerance -> **final lift = +0.000** over 48/450 triggered samples.
- **Peak attack success rate (validation set, during training)**: 0.442 at round 1 (final-round validation ASR: 0.000) — see Section 4.
- **Stealth (clean-subset physics residual, KS-test)**: statistic=0.1169, p=0.0082 -> clean-set behavior IS distinguishable -- attack is not fully stealthy.

### IEEE118

|                  |     MAE |    RMSE |      R2 |   physics_residual | model            |
|:-----------------|--------:|--------:|--------:|-------------------:|:-----------------|
| Overall test set | 0.24645 | 0.4554  | 0.96819 |            0.37717 | clean (before)   |
| Overall test set | 0.20825 | 0.38232 | 0.97758 |            0.25203 | poisoned (after) |

- **Attack success rate, final round (test, triggered samples)**: 0.000, vs. **honest-model baseline** 0.000 on the identical trigger/tolerance -> **final lift = +0.000** over 42/375 triggered samples.
- **Peak attack success rate (validation set, during training)**: 0.350 at round 15 (final-round validation ASR: 0.000) — see Section 4.
- **Stealth (clean-subset physics residual, KS-test)**: statistic=0.6396, p=0.0000 -> clean-set behavior IS distinguishable -- attack is not fully stealthy.

## 3. Weight Divergence

- **IEEE14**: final `||W_clean - W_poisoned||_2` = 11.78467 (full trajectory in `ieee14_weight_difference.csv`, Fig. 4).
- **IEEE39**: final `||W_clean - W_poisoned||_2` = 32.28101 (full trajectory in `ieee39_weight_difference.csv`, Fig. 4).
- **IEEE118**: final `||W_clean - W_poisoned||_2` = 73.61758 (full trajectory in `ieee118_weight_difference.csv`, Fig. 4).

## 4. Observations

**The backdoor reliably erodes by the final round, on all three grids, once the target bus was corrected to a genuinely physics-inconsistent value (Section 1 / `threat_model.md`).** Peak validation-set ASR during training reached IEEE14=0.82, IEEE39=0.44, IEEE118=0.35, but the final-round model's success rate on the held-out test trigger set is at or near the honest baseline for all three (Section 2). This is a real, reproducible finding, not a tuning failure being hidden: it was checked across multiple `lambda_bd` and `scale_gamma` settings (`attacks/threat_model.md`), and one over-aggressive scaling attempt (`gamma=20`) diverged the model outright (R2=-44) rather than installing a more durable backdoor.

**Why this happens, and why it matters for Phase 5.** The malicious client's boosted update is reapplied every round, but each round it starts from the CURRENT global state and the 4 honest clients simultaneously train toward the true, physics-consistent solution from that same state. As the communication-round learning-rate schedule anneals toward zero (Ch. 8 of the research handbook), the honest majority's pull toward the physically consistent manifold increasingly dominates, and the single attacker's local budget (a fixed number of local epochs per round) is not enough to re-install a state that is genuinely far from that manifold before the next round's honest correction arrives. This is an empirical instance of the uniqueness argument in Ch. 8.6/14.2 of the research handbook: forcing a state distinguishably far from the true power-flow solution is intrinsically harder to sustain than a near-honest one, even before any physics-residual detector is applied.

**This does not mean Phase 4 produced nothing for Phase 5 to audit.** The poisoned final models still show a measurable physics-residual and accuracy footprint relative to the honest Phase 3 baseline (Section 2, Fig. 3) -- the poisoning attempt leaves a trace even where the precise targeted misprediction did not survive to the final round. What Phase 4 did NOT produce is a cleanly-isolated, fully-persistent single-shot backdoor; a stronger result would need either a persistent/adaptive attacker that keeps attacking after nominal "convergence" (Ch. 14 of the handbook), multiple colluding malicious clients, or evaluating PhysBDD against the mid-training checkpoint where peak ASR occurred rather than only the final-round model -- flagged here as a concrete option for Phase 5, not decided in Phase 4.

- Clean-subset accuracy stays close to the honest federated model on all three grids (Section 2) throughout -- the attack never degenerated into a blunt accuracy attack.
- Physics residual (Section 2, Fig. 3) is measured before and after but deliberately not thresholded or judged here -- turning that residual into a certify/reject decision is Phase 5's job.

## 5. What This Hands to Phase 5

For each grid: a poisoned global model checkpoint (`attacks/checkpoints/<grid>_poisoned_global_final.pt`), its predictions and per-sample physics residual on the shared test set (`reports/phase4/<grid>_poisoned_predictions.npz`, including which test samples were triggered), and the honest Phase 3 model's matching artifacts to audit against. PhysBDD (Phase 5) receives only the model and the grid's governing equations -- not this report's trigger corridor or target bus -- consistent with `threat_model.md`'s "ground-truth-free" premise.
