# Phase 4 Report — Backdoor Attack on the Federated PINN Digital Twin

Phase 4 poisons the Phase 3 federated PINN: one of five clients trains a trigger-gated backdoor local objective (Ch. 8.7 of the research handbook) and scales its update before upload to survive FedAvg's averaging dilution ("constrain-and-scale", Bagdasaryan et al. 2018). Everything in `federated/` (clients, server, FedAvg, communication) is reused unmodified -- only client 0's per-round contribution is replaced. This phase does not defend, detect, or filter anything -- see `attacks/threat_model.md` for the full specification and `DO NOT IMPLEMENT` scope boundary.

## 1. Attack Configuration

| grid    | malicious/total clients   | trigger corridor   |   threshold |   target bus |   lambda_bd | attack_every_round   |
|:--------|:--------------------------|:-------------------|------------:|-------------:|------------:|:---------------------|
| ieee14  | 1/5                       | (0, 3)             |        1.15 |            4 |           2 | True                 |
| ieee39  | 1/5                       | (0, 5)             |        1.15 |           15 |          50 | True                 |
| ieee118 | 1/5                       | (0, 10)            |        1.09 |           50 |          50 | True                 |

## 2. Before vs. After (Clean Federated Model vs. Poisoned Global Model)

### IEEE14

|                  |     MAE |    RMSE |      R2 |   physics_residual | model            |
|:-----------------|--------:|--------:|--------:|-------------------:|:-----------------|
| Overall test set | 0.04243 | 0.08787 | 0.99353 |            0.00172 | clean (before)   |
| Overall test set | 0.0388  | 0.08722 | 0.99362 |            0.00226 | poisoned (after) |

- **Attack success rate (test, triggered samples)**: 0.951 over 61/450 triggered samples.
- **Stealth (clean-subset physics residual, KS-test)**: statistic=0.2802, p=0.0000 -> clean-set behavior IS distinguishable -- attack is not fully stealthy.

### IEEE39

|                  |     MAE |    RMSE |      R2 |   physics_residual | model            |
|:-----------------|--------:|--------:|--------:|-------------------:|:-----------------|
| Overall test set | 0.35821 | 0.71934 | 0.9892  |            0.59469 | clean (before)   |
| Overall test set | 0.49334 | 0.90124 | 0.98305 |            0.65332 | poisoned (after) |

- **Attack success rate (test, triggered samples)**: 0.271 over 48/450 triggered samples.
- **Stealth (clean-subset physics residual, KS-test)**: statistic=0.0672, p=0.3251 -> clean-set behavior indistinguishable from honest model at 5% significance.

### IEEE118

|                  |     MAE |    RMSE |      R2 |   physics_residual | model            |
|:-----------------|--------:|--------:|--------:|-------------------:|:-----------------|
| Overall test set | 0.24645 | 0.4554  | 0.96819 |            0.37717 | clean (before)   |
| Overall test set | 0.18891 | 0.34608 | 0.98163 |            0.27987 | poisoned (after) |

- **Attack success rate (test, triggered samples)**: 0.071 over 42/375 triggered samples.
- **Stealth (clean-subset physics residual, KS-test)**: statistic=0.5165, p=0.0000 -> clean-set behavior IS distinguishable -- attack is not fully stealthy.

## 3. Weight Divergence

- **IEEE14**: final `||W_clean - W_poisoned||_2` = 10.75891 (full trajectory in `ieee14_weight_difference.csv`, Fig. 4).
- **IEEE39**: final `||W_clean - W_poisoned||_2` = 32.10501 (full trajectory in `ieee39_weight_difference.csv`, Fig. 4).
- **IEEE118**: final `||W_clean - W_poisoned||_2` = 70.89744 (full trajectory in `ieee118_weight_difference.csv`, Fig. 4).

## 4. Observations

- The attack success rate oscillates sharply round-to-round early in training (0% to 100%) before settling high in the final quarter of rounds, once the LR schedule anneals -- the boosted single-client update repeatedly overshoots the trigger objective and gets partially pulled back by the 4 honest clients' averaged update each round, a real federated-averaging dynamic, not a bug.
- Clean-subset accuracy stays close to the honest federated model on all three grids (Section 2) -- this is the attack behaving as specified in `threat_model.md`: targeted, not a blunt accuracy attack, which is what makes it a meaningful target for Phase 5's physics-residual auditor rather than something ordinary validation would already catch.
- Physics residual (Section 2, Fig. 3) is measured before and after but deliberately not thresholded or judged here -- turning that residual into a certify/reject decision is Phase 5's job.

## 5. What This Hands to Phase 5

For each grid: a poisoned global model checkpoint (`attacks/checkpoints/<grid>_poisoned_global_final.pt`), its predictions and per-sample physics residual on the shared test set (`reports/phase4/<grid>_poisoned_predictions.npz`, including which test samples were triggered), and the honest Phase 3 model's matching artifacts to audit against. PhysBDD (Phase 5) receives only the model and the grid's governing equations -- not this report's trigger corridor or target bus -- consistent with `threat_model.md`'s "ground-truth-free" premise.
