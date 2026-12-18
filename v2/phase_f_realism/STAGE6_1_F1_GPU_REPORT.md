# Stage 6.1 — Kaggle GPU F1 compute-vs-capacity run (IEEE39/118)

Date: 2026-12-18. Code: `kaggle_dual_gpu_expanded.py` (self-contained Kaggle notebook cell, embeds IEEE118's raw MATPOWER CSVs so no
upload step is needed; reuses `pinn/pinn_model.py`, `pinn/physics_loss.py`, `evaluation/metrics.py`, `data/generate_datasets.py`,
`v2/phase_f_realism/{gen_topology_dataset.py, train_topology_twin_expanded.py}` unmodified). Run on Kaggle's free GPU T4 x2 notebook
(`notebook877f760188`), one grid per GPU, centralized (not federated) topology-aware twin -- the same F1 mechanism as the IEEE14
pilot (`PHASE_F_PILOT_REPORT.md`) and the federated IEEE14 follow-up (`FEDERATION_GENERALIZATION_FINDING.md`), now at GPU scale on
the two grids too expensive to try on CPU.

This is the second attempt at this run. An earlier CPU attempt at 9000 (IEEE39) / 3000 (IEEE118) epochs already "came back
undertrained" (`docs/CHANGELOG.md`'s prior entry: IEEE39 R² within/unseen 0.339/0.441, IEEE118 -0.021/-0.008), so the script's
`EPOCHS` constant was bumped to `{"ieee39": 30000, "ieee118": 20000}` (`kaggle_dual_gpu_expanded.py:640`) before this run -- the
roadmap's originally planned budget, confirmed directly from the source (the script's own header *docstring*, line 18, still
describes the superseded 9000/3000 numbers; that prose is stale, the `EPOCHS` dict it describes is not).

## Result

| Grid | Epochs (confirmed from result JSON) | R²(within-topology) | R²(unseen, pooled) | R² per unseen topology |
|---|---|---|---|---|
| IEEE39 | 30000 | 0.417 | **0.526** | 0.599 / 0.418 / 0.534 |
| IEEE118 | 20000 | **-0.006** | **-0.005** | -0.032 / -0.009 / -0.027 |

(IEEE39: n_train=760, n_test_within=190, n_test_unseen=240. IEEE118: n_train=320, n_test_within=80, n_test_unseen=150. Both from
their respective downloaded result JSONs. train_time_s=1972.3 (IEEE39) / 1524.6 (IEEE118), each on its own Tesla T4, run in
parallel.)

- **IEEE39 generalizes moderately at full planned budget** -- R²=0.526 on unseen topologies, a real improvement over its own
  undertrained CPU attempt (0.441) and comparable to the IEEE14 centralized pilot's 0.578 (`FEDERATION_GENERALIZATION_FINDING.md`,
  13 training topologies, 4000 epochs), on a grid nearly 3x the bus count.
- **IEEE118 did not even fit its training topologies at full planned budget** (R²(within)=-0.006, worse than predicting the
  mean) -- barely different from its own undertrained CPU attempt (-0.021), despite roughly 7x the epochs. This settles the
  "compute vs. capacity" question this item was pre-registered to answer: **it is not compute.** 20000 epochs did essentially
  nothing IEEE118's 3000-epoch attempt didn't already do. The bottleneck is capacity (width/depth) or the loss/LR schedule, not
  epoch count.

## What this decides, per the roadmap's own fallback

Item 6.1's pre-planned fallback was: "if still weak: try width/depth increase once, then accept the ceiling." The compute side of
that question is now answered -- more epochs is not the fix. **Open decision, not resolved here**: whether to spend one more
Kaggle GPU session on the width/depth increase the fallback already names, or accept IEEE118's current architecture as a ceiling
for the topology-aware twin at this grid size.

## Artifacts

Both `{grid}_f1_expanded_result.json` files downloaded successfully (`reports/pinn/ieee39_f1_expanded_result.json`,
`reports/pinn/ieee118_f1_expanded_result.json`) -- the first attempt at each hit a native OS save dialog this tool cannot see
or answer, but a retry went through cleanly both times. Both grids' model weights (`{grid}_f1_expanded_model.pt`) remain in
the Kaggle notebook's `/kaggle/working` only, not downloaded. The notebook's GPU session was still billing idle 1h40m+ after
the run finished, at last check -- worth stopping manually once nothing else is needed from it.

## Limits

- n=1 (one run per grid, no seed sweep), same convention as Phase F's other results.
- Centralized, not federated -- `FEDERATION_GENERALIZATION_FINDING.md` already found federation costs real unseen-topology R² on
  IEEE14 even at matched budget (0.578 centralized vs 0.026 federated); that gap has not been measured on IEEE39/118.
- IEEE118's unseen-topology R² (-0.005) cannot be read as a generalization verdict -- the model never fit its training
  topologies either, so there is nothing for "generalization" to mean yet on this grid.
