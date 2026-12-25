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

## Follow-up (2026-12-25): data-insufficiency retune, Kaggle GPU

Diagnosed the cause before touching anything: the original run's own `train_pinn_history.json` showed train loss already
plateaued by epoch ~1100/1200 (flat ~0.345-0.352) while val loss sat at ~1.27 (a 3.6x gap) -- more epochs at an unchanged
config would not move a converged plateau, so this isn't undertraining. The real signal is samples-per-output-dimension,
which falls off a cliff across grids at the original sample counts: IEEE14 ~77, IEEE39 ~28, IEEE118 ~7.65 (fits well,
R²=0.9886), IEEE300 ~3.0 (R²=0.533) -- less than half of IEEE118's ratio, the last point that still fits.

Isolated that one variable: regenerated IEEE300 with `N_SAMPLES["ieee300"]` 2500 -> 6500 (`data/generate_datasets.py`),
targeting a ~7.8 ratio to match IEEE118's; actual result after clean/split was n_train=4693, ratio=4693/600=7.82. Everything
else -- width=384, depth=6, epochs_adam=1200, batch_size=128, lbfgs_steps=200, lambda_phys=2.0 -- kept exactly as the
original `GRID_CONFIG["ieee300"]`. Ported the training loop 1:1 to a self-contained Kaggle GPU script
(`v2/stage6/kaggle_ieee300_retune.py`), since the original run's O(n_bus²) physics-residual tensor makes CPU training
impractical at this scale (the original run already took 5.8h on CPU for 2500 samples; 6500 would be worse, and GPU is
~19x faster per the IEEE118 CPU-vs-GPU gap seen in Stage 6.1).

One implementation issue surfaced on GPU that the original CPU run never hit: full-batch L-BFGS materializes a dense
`(n_train, n_bus, n_bus)` physics tensor per closure call, which CPU's system RAM absorbed without complaint but a T4's
15GB VRAM could not once n_train grew to 4693 (`CUDA out of memory ... 12.73 GiB allocated`, right at the Adam->LBFGS
transition). Fixed by subsampling the LBFGS closure to a fixed random 1500 training rows (recorded in the result JSON as
`lbfgs_n_train_subset`) -- Adam, which does the actual data-insufficiency-driven learning, still trains on the full
4693 unchanged; LBFGS is a polish step, not where this fix matters.

### Result: substantially better, still below the other three grids

| | Overall R² | V_mag R² | V_angle R² | n_train | Train time |
|---|---|---|---|---|---|
| Original (2500 samples, CPU) | 0.533 | 0.156 | 0.533 | ~1750 | 20,934s (CPU) |
| **Retune (6500 samples, GPU)** | **0.726** | **0.485** | **0.726** | **4693** | 1,031s (GPU, not comparable -- different hardware) |

More data alone recovered a large fraction of the gap: overall R² +0.19 (0.533->0.726), V_mag R² more than tripled
(0.156->0.485, MAE=0.0052 pu, RMSE=0.0112 pu). Adam alone reached val_total=0.496; the subsampled L-BFGS polish improved
it slightly further to 0.486. Physics residual on the test set: mean=26.9, median=21.7, p95=61.3 (in the same P/Q-squared
units as the other grids' reports -- not independently re-normalized here).

This confirms data-insufficiency was a real, substantial contributor -- but IEEE300 still does not fit as well as
IEEE118 (R²=0.9886) at this sample count, so the twin is improved, not resolved. The open question from the original
report (more epochs and/or capacity) was deliberately not attempted here, to isolate the data fix first; asked
explicitly afterward whether to pursue a capacity/width-depth sweep next (the same treatment applied to IEEE118 in
Stage 6.1), **the user chose to leave it here** (2026-12-25). The IEEE300 twin's end state for this program is
therefore R²=0.726 -- improved from the original 0.533, not closed to parity with the other 3 grids.

**Still not recommended to proceed with the IEEE300 attack pipeline (dilution-curve point, objective 11)** -- R²=0.726
is a meaningful improvement but well short of the ~0.95+ the other three grids reach; attacking a twin that still misses
~27% of test variance would not produce a result comparable to the other grids' attack work.
