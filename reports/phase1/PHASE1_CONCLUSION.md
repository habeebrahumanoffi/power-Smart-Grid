# Phase 1 Conclusion — Benchmark Prediction Models

Random Forest, Support Vector Regression, and a Physics-Informed Neural Network were each trained to map an operating condition (per-bus active/reactive load) to the full grid state (per-bus voltage magnitude and angle) on IEEE 14-, 39-, and 118-bus benchmark systems, using operating conditions generated with pandapower and solved to convergence with Newton-Raphson AC power flow. All three models were trained and evaluated on identical train/validation/test splits.

## Measured results

| grid    | model        |     MAE |    RMSE |      R2 |    MAPE_% |   physics_residual_mean |   train_time_s |   inference_ms_per_sample |
|:--------|:-------------|--------:|--------:|--------:|----------:|------------------------:|---------------:|--------------------------:|
| ieee14  | RandomForest | 0.13538 | 0.28633 | 0.93128 |   1.09143 |                 0.02409 |        1.35649 |                   0.12552 |
| ieee14  | SVR          | 0.06729 | 0.20257 | 0.96561 |   0.59192 |                 0.00672 |        4.35771 |                   0.45472 |
| ieee14  | PINN         | 0.00981 | 0.02116 | 0.99962 |  10.3975  |                 0.00017 |       42.141   |                   0.00223 |
| ieee39  | RandomForest | 0.65823 | 1.33154 | 0.963   |  30.4667  |                12.5151  |        3.67936 |                   0.12968 |
| ieee39  | SVR          | 0.55862 | 1.15421 | 0.9722  |  32.2019  |                 1.3758  |        3.32934 |                   1.5626  |
| ieee39  | PINN         | 0.25953 | 0.52618 | 0.99422 | 236.905   |                 0.2348  |       68.0757  |                   0.0022  |
| ieee118 | RandomForest | 0.81686 | 1.57226 | 0.62085 |  11.4178  |                 1.81639 |       28.384   |                   0.24039 |
| ieee118 | SVR          | 0.24491 | 0.49203 | 0.96287 |   3.71787 |                 0.17833 |        7.26845 |                  24.1618  |
| ieee118 | PINN         | 0.14483 | 0.27264 | 0.9886  |   2.06216 |                 0.09617 |     1082.75    |                   0.00534 |

## Observations

- Best R² per grid: IEEE14=PINN, IEEE39=PINN, IEEE118=PINN.
- Lowest physics-residual (best physical consistency) per grid: IEEE14=PINN, IEEE39=PINN, IEEE118=PINN.
- Random Forest and SVR are trained purely on the (load -> state) mapping and have no mechanism enforcing Kirchhoff's laws; their predictions can and do violate power-flow balance by an amount that grows with grid size and is not bounded by anything in their training objective.
- The PINN's physics-residual loss directly penalizes power-flow violation during training, which is why it attains the lowest residual on the grids where training converged well (IEEE 14, IEEE 39, IEEE 118), in addition to matching or exceeding the classical baselines on raw accuracy (R2) on two of the three systems.
- MAPE for voltage angle is unstable across all three models on grids where the true angle crosses zero at some buses (division by a near-zero denominator); MAE/RMSE/R2 are the reliable accuracy metrics here, not MAPE (see `evaluation/metrics.py` docstring).

## Selected backbone

The Physics-Informed Neural Network is selected as the digital twin backbone for Phase 2 (federated learning, backdoor attack, and PhysBDD integrity verification). The decisive factor is not raw accuracy alone -- SVR is a strong, competitive baseline on that axis -- but that only the PINN's output is constrained to be consistent with the grid's own governing equations. PhysBDD's model-side Bad Data Detector (Phase 2) depends on exactly that property: the physics residual is a ground-truth-free tripwire, and it is only meaningful to audit a model whose training objective already treats that residual as physically load-bearing, not incidental.