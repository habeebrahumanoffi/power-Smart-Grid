# Stage 6.4 (partial) — IEEE300 dataset + centralized twin

Date: 2026-12-12/16. Code: `data/generate_datasets.py` (added `ieee300` via `pandapower.networks.case300()`, 2500 samples),
`pinn/train_pinn.py` (added `GRID_CONFIG["ieee300"]`: width 384, depth 6, 1200 Adam epochs, 200 L-BFGS steps, lambda_phys 2.0 --
scaled up from IEEE118 proportionally, not iteratively tuned). Output: `reports/pinn/ieee300_pinn_metrics.json`.

This covers only the dataset-generation + centralized-twin part of item 6.4 ("4th point on dilution curve; < 5 ms, < 5 MB check").
The dilution-curve point itself needs a full new backdoor-attack design for IEEE300 (clean + B5 federated models, a `TriggerSpec`/
`AttackConfig` with an empirically-selected corridor/threshold/target_bus) -- not attempted, and not worth attempting until the
twin itself fits the grid, per the result below.

## Result: the twin does not fit IEEE300 at this configuration

| Grid | Buses | Overall R² | V_mag R² | V_angle R² | Train time |
|---|---|---|---|---|---|
| IEEE14 | 14 | 0.9996 | 0.9991 | 0.9996 | 42s |
| IEEE39 | 39 | 0.9942 | 0.9874 | 0.9942 | 68s |
| IEEE118 | 118 | 0.9886 | 0.9571 | 0.9886 | 1,083s |
| **IEEE300** | **300** | **0.533** | **0.156** | **0.533** | 20,934s (5.8h) |

The R² drop (0.9996 -> 0.9942 -> 0.9886 -> 0.533) is not a gradual degradation with grid size -- it is a sharp cliff on the 4th
point, and voltage magnitude is barely fit at all (R²=0.156). Given the width/depth/epoch budget was scaled up proportionally
(not iteratively tuned the way IEEE39's Kaggle epoch count was, see `STAGE6_1_F1_GPU_REPORT.md`), this reads as undertraining /
undersized capacity for a 300-bus grid rather than evidence IEEE300 is fundamentally harder for this architecture -- consistent
with IEEE118's Stage 6.1 result showing the same "undertrained, not un-generalizable" failure mode at a smaller scale.

## What this means for the rest of item 6.4

The dilution-curve point (objective 11) and any backdoor-attack work on IEEE300 both need a twin that actually fits the clean
grid first -- attacking a model that cannot represent its own training distribution would not produce a meaningful result.
**Not recommended to proceed with the IEEE300 attack pipeline until this twin is retuned** (more epochs and/or capacity, the same
open question Stage 6.1 left for IEEE118). This is an open decision, not resolved here.

## Limits

- n=1 (one run), no seed sweep.
- Hyperparameters were scaled up proportionally from IEEE118's, once, not searched -- the failure may be a tuning gap, not a
  capacity ceiling; this run does not distinguish the two.
