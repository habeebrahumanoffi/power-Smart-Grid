# Phase 5.1 — Classical Bad Data Detection (Baseline)

Textbook WLS state estimation + chi-square residual test (Abur & Exposito),
implemented in `physbdd/bdd_classical.py` reusing `power_flow_pq` from
`pinn/physics_loss.py`. No PINN or federated code touched.

## Method
- State: `x = (theta_free, V)`, slack angle excluded (auto-detected per grid via zero-variance column).
- Measurements: `z = [P_inj, Q_inj, V_mag]` per bus, simulated from the true converged state + Gaussian noise (`sigma_P=sigma_Q=0.01` p.u., `sigma_V=0.002` p.u.).
- Estimator: Gauss-Newton WLS, autograd Jacobian of `power_flow_pq`, converge when `max|dx|<1e-6` or 15 iterations.
- Detector: chi-square test on weighted residual sum of squares `J(x_hat)` vs. `chi2.ppf(1-alpha, dof)`, `alpha=0.01`.
- Validation protocol: 100 test-set samples/grid; 30% given one injected gross error (`8 sigma` on a random measurement); rest clean. Detection rate / false-alarm rate computed against this known ground truth.

## Results

| Grid | Convergence | Detection rate | False-alarm rate | Mean state RMSE (Vm) |
|---|---|---|---|---|
| IEEE14 | 100% | 0.600 | 0.000 | 0.00126 |
| IEEE39 | 100% | 0.467 | 0.014 | 0.00056 |
| IEEE118 | 100% | 0.200 | 0.000 | 0.00078 |

Figures: `visualizations/physbdd/bdd_chi2_distribution_{grid}.png`, `bdd_summary.png`. Raw per-sample results: `reports/phase5/{grid}_bdd_results.csv`.

## Observations
- WLS-SE converges reliably (100% all grids) and estimation error on clean data is small (~0.0006-0.0013 p.u. RMSE) — the estimator itself is correctly implemented.
- Detection rate falls as grid size grows (60% -> 47% -> 20%): a single bad measurement's contribution to the *global* chi-square statistic gets diluted as measurement redundancy grows (`dof`: 15/60/237) — a well-documented limitation of the aggregate chi-square test in the classical BDD literature (motivating follow-on largest-normalized-residual identification in real deployments, out of scope here).
- False-alarm rate stays low (0-1.4%) on clean data across all grids — the detector does not cry wolf.
- **Structural scope, not a bug**: this detector only ever looks at simulated sensor measurements of the true state. It never reads a PINN's weights or output, so it is mechanically incapable of auditing the Phase 4 backdoor — that is exactly the gap PhysBDD (Phase 5.2+) fills, per `attacks/threat_model.md` and the research handbook's Ch. 2 positioning.

## Validation
✓ WLS-SE converges 100% across all 3 grids. ✓ False-alarm rate low on clean data. ✓ Detector catches injected gross errors above baseline rate (0%). ✓ Metrics + graphs generated. Stopping per Phase 5.1 scope — no PhysBDD code written.
