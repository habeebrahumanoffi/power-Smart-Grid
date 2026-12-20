# Stage 6.1 follow-up — IEEE118 F1 width/depth capacity sweep

Date: 2026-12-20. Code: `kaggle_ieee118_capacity_sweep.py` (self-contained Kaggle notebook cell, derived from
`kaggle_dual_gpu_expanded.py` by trimming to IEEE118-only and making architecture a per-job parameter instead of a fixed
per-grid lookup; embeds IEEE118's raw MATPOWER CSVs; reuses `pinn/pinn_model.py`, `pinn/physics_loss.py`,
`evaluation/metrics.py` unmodified). Run on Kaggle's free GPU T4 x2 notebook (`notebook877f760188`), one architecture
variant per GPU, same centralized F1 setup, dataset and 20000-epoch budget as `STAGE6_1_F1_GPU_REPORT.md`'s IEEE118 run.

## Why this run, not just accepting -0.006

Stage 6.1 settled compute (20000 epochs did not move IEEE118 off its 3000-epoch attempt's R²), leaving the roadmap's own
pre-planned fallback open: "if still weak, try width/depth increase once, then accept the ceiling." Before spending a GPU
session on it, the twin's actual input was re-checked against the working hypothesis that it was simply capacity-starved.
Reading `gen_one_topology()` in `kaggle_dual_gpu_expanded.py` showed the per-sample input is
`np.concatenate([oc, status_vec])` — a per-branch in-service status vector is concatenated onto the load features, so the
network does receive an explicit topology signal (it is not "topology-blind," a wrong working hypothesis from an earlier
session corrected here). For IEEE118 this gives `n_in=382`, larger than Stage 6.1's `width=224` first hidden layer — a
plausible genuine bottleneck (the first layer compresses a >width-sized input), not a dead end. That made the fallback
worth running rather than skipping straight to "accept the ceiling."

## Setup

Two variants, same epoch budget (20000), same dataset (6 train outages / 3 heldout outages, topologies 0-6 train / 7-9
heldout, `n_train=320`, `n_test_within=80`, `n_test_unseen=150`), same optimizer/LR schedule as Stage 6.1:

| Tag | Width | Depth | GPU |
|---|---|---|---|
| w384d6 | 384 | 6 | cuda:0 (same scale as IEEE300's production config) |
| w512d8 | 512 | 8 | cuda:1 (more aggressive bump) |

Baseline for comparison, from Stage 6.1: width=224, depth=5, R²(within)=-0.006, R²(unseen, pooled)=-0.005.

## Result

| Variant | R²(within-topology) | R²(unseen, pooled) | R² per unseen topology (7 / 8 / 9) | train_time_s |
|---|---|---|---|---|
| w384d6 | -0.0064 | -0.0053 | -0.0319 / -0.0090 / -0.0274 | 1500.7 |
| w512d8 | -0.0072 | -0.0047 | -0.0306 / -0.0089 / -0.0273 | 1500.1 |

(Full precision in `reports/pinn/ieee118_w384d6_result.json`, `reports/pinn/ieee118_w512d8_result.json` — transcribed from
the Kaggle session's printed stdout rather than downloaded as files, to avoid a full `Save & Run All` re-execution of an
already-completed ~25-minute run.)

Both variants' training loss converges to a low, stable value (~1.63-1.66, down from ~130-265 at epoch 0) — the network
fits its training topologies well, just as Stage 6.1's original width=224 configuration did at the equivalent point.
**Neither bump moves R² at all**: -0.0064/-0.0072 (within) and -0.0053/-0.0047 (unseen) are indistinguishable from the
original -0.006, and negative on all 3 held-out topologies for both variants, same as the baseline's -0.032/-0.009/-0.027.

## What this decides, per the roadmap's own fallback

Width 224 -> 384 -> 512 (a ~2.3x increase at the largest) and depth 5 -> 6 -> 8 move R² by nothing. Combined with the low,
stable training loss, this rules out "undersized network" as the explanation: the model has more than enough parameters
to fit its training topologies, but the function it learns over the branch-status input does not transfer to held-out
topologies' status patterns at all, regardless of parameter count. That is an identifiability/generalization failure, not
a capacity ceiling in the usual sense (more parameters would fit, not generalize).

Per the roadmap's pre-registered fallback ("if still weak: try width/depth increase once, then accept the ceiling"), that
condition is now met twice over (two variants, same null result): **IEEE118's F1 cross-topology ceiling is accepted at
R²≈-0.006.** No further architecture search is planned for this twin; the roadmap's open decision from Stage 6.1 is closed.

## Limits

- n=1 per variant (no seed sweep), same convention as Phase F's other results.
- Only two points on the width/depth grid were tried; a much larger architecture or a fundamentally different one (e.g.
  one that encodes topology structurally rather than as a flat concatenated vector) is not ruled out by this result, only
  the roadmap's specific pre-planned fallback (one width/depth increase).
- Centralized, not federated, same as Stage 6.1 — the federation-vs-capacity interaction is not addressed here.
- Result JSONs were transcribed from stdout, not downloaded as files from Kaggle's Output tab (would have required a full
  `Save & Run All` re-commit); the Kaggle notebook session itself still holds the model weight files
  (`ieee118_w384d6_model.pt`, `ieee118_w512d8_model.pt`) in `/kaggle/working`, not retrieved.
