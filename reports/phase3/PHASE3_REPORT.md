# Phase 3 Report — Federated Physics-Informed Digital Twin

Phase 3 converts the Phase 2 centralized PINN digital twin into a federated one: N clients, each holding a disjoint shard of the training operating conditions, train locally with the exact Phase 2 physics-informed loss and exchange only model weights (never raw data), aggregated each round by FedAvg. No malicious client, no poisoning -- this phase proves collaborative training alone works. Phase 3.5 formally specifies the threat model before Phase 4 implements it against this environment.

## 1. Federated Configuration

| grid    |   n_clients |   rounds |   local_epochs |   batch_size |   lr0 |   grad_clip |
|:--------|------------:|---------:|---------------:|-------------:|------:|------------:|
| ieee14  |           5 |      100 |              5 |          128 | 0.001 |           5 |
| ieee39  |           5 |      100 |             15 |          128 | 0.001 |           5 |
| ieee118 |           5 |      100 |             15 |          128 | 0.001 |           5 |

Each client's data is a disjoint, IID-random shard of Phase 2's training split (`federated/clients/dataset_partition.py`) -- the shared validation and test sets are Phase 2's own, unmodified, so centralized-vs-federated comparison is on identical held-out data. Architecture (width/depth/lambda_phys) is reused verbatim from `pinn/train_pinn.py`'s `GRID_CONFIG` -- Phase 3 does not change prediction logic, only how the weights are produced.

## 2. Centralized vs. Federated

| grid    |   centralized_R2 |   federated_R2 |   centralized_MAE |   federated_MAE |   centralized_physics_residual |   federated_physics_residual |   centralized_train_time_s |   federated_train_time_s |   federated_rounds |   federated_n_clients | comparable_to_centralized   |
|:--------|-----------------:|---------------:|------------------:|----------------:|-------------------------------:|-----------------------------:|---------------------------:|-------------------------:|-------------------:|----------------------:|:----------------------------|
| ieee14  |          0.99962 |        0.99353 |           0.00981 |         0.04243 |                        0.00017 |                      0.00172 |                    42.141  |                  237.33  |                100 |                     5 | True                        |
| ieee39  |          0.99422 |        0.9892  |           0.25953 |         0.35821 |                        0.2348  |                      0.59469 |                    68.0757 |                  931.556 |                100 |                     5 | True                        |
| ieee118 |          0.9886  |        0.96819 |           0.14483 |         0.24645 |                        0.09617 |                      0.37717 |                  1082.75   |                 1733.09  |                100 |                     5 | True                        |

`comparable_to_centralized` is a pre-registered rule, not a post-hoc judgment call: federated is judged comparable if it gives up no more than 25% additional error-headroom (`(1-R2)` scale) relative to the centralized model's own `(1-R2)`, or if federated R2 >= 0.95 outright.

## 3. Convergence & Aggregation Stability

|         | grid    |   total_rounds |   rounds_to_plateau |   final_val_total |   final_update_norm |   update_norm_reduction_x |   final_client_dispersion |   mean_client_dispersion |   monotonic_improvement_fraction |
|:--------|:--------|---------------:|--------------------:|------------------:|--------------------:|--------------------------:|--------------------------:|-------------------------:|---------------------------------:|
| ieee14  | ieee14  |            100 |                  85 |        0.00093763 |           0.0030358 |                   400.462 |               4.83331e-05 |               0.00589845 |                         0.676768 |
| ieee39  | ieee39  |            100 |                  92 |        0.0704112  |           0.0151733 |                   212.184 |               0.00316743  |               0.0510209  |                         0.949495 |
| ieee118 | ieee118 |            100 |                  93 |        0.012801   |           0.035632  |                   129.125 |               0.000167484 |               0.0584505  |                         0.838384 |

`weight_update_norm` -- the L2 distance between successive global models -- shrinking round over round (not just the loss) is the actual evidence FedAvg is converging to a fixed point, not merely that the loss curve looks smooth. `mean_client_dispersion` (the std of the 5 clients' final local losses each round) staying small throughout means clients did not diverge from each other under federation -- there was no client drift requiring a proximal-term fix (FedProx) for this IID setting.

## 4. Communication

- **IEEE14**: 100 rounds, 224.4 MB total transferred (upload + download, all clients).
- **IEEE39**: 100 rounds, 260.4 MB total transferred (upload + download, all clients).
- **IEEE118**: 100 rounds, 1197.1 MB total transferred (upload + download, all clients).

## 5. Per-Client Performance (last round, before final aggregation)

### IEEE14

|   client_id |   n_samples |      R2 |     MAE |   physics_residual_mean |
|------------:|------------:|--------:|--------:|------------------------:|
|           0 |         434 | 0.99374 | 0.04229 |                 0.00168 |
|           1 |         434 | 0.99284 | 0.04422 |                 0.00186 |
|           2 |         433 | 0.99324 | 0.04308 |                 0.00178 |
|           3 |         433 | 0.99347 | 0.04314 |                 0.00175 |
|           4 |         433 | 0.99353 | 0.0429  |                 0.00174 |

### IEEE39

|   client_id |   n_samples |      R2 |     MAE |   physics_residual_mean |
|------------:|------------:|--------:|--------:|------------------------:|
|           0 |         434 | 0.98886 | 0.36346 |                 0.61665 |
|           1 |         434 | 0.98879 | 0.37166 |                 0.62878 |
|           2 |         433 | 0.98865 | 0.37732 |                 0.62944 |
|           3 |         433 | 0.98865 | 0.36735 |                 0.61182 |
|           4 |         433 | 0.98895 | 0.36283 |                 0.62147 |

Individual clients each trained on only 1/5 of the data; comparing their standalone last-round models against the aggregated global model (Section 2) is what isolates FedAvg's actual contribution.

## 6. Observations

- A federated client's Adam optimizer state resets every communication round (standard FedAvg) -- on the harder IEEE39/118 loss landscapes, too few local epochs per round combined with an LR schedule that decayed to its minimum before real convergence caused the global model to lock into a much worse point early in tuning (observed R2 as low as 0.16 on IEEE39 at 5 local epochs/round x 120 rounds, vs. 0.989 once local epochs were raised to 15 with a correspondingly longer schedule). This is reported because it is a real, reproducible finding about federated PINN training, not smoothed over.
- All three grids reach a federated global model within the pre-registered 'comparable to centralized' bound (Section 2).
- Communication cost is small in absolute terms (Section 4) -- the bottleneck for this workload is local computation, not the network, since the model itself is a compact MLP.

## 7. What This Sets Up for Phase 3.5 / Phase 4

This federated pipeline -- N independently-trained clients whose weights (not data) are aggregated by FedAvg -- is exactly the environment a malicious client needs: Phase 4 will replace one client's honest local training with a poisoned local objective (`federated/clients/local_training.py`'s clean loss becomes the attack objective, Ch. 8.7 of the research handbook), and everything else in this pipeline -- the server, aggregation, communication log, evaluation harness -- carries over unchanged. Phase 3.5 will fix the exact threat model (attacker capability, trigger, target behavior, success metrics) before any attack code is written.
