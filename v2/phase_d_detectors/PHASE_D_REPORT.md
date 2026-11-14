# Phase D — Detector Redesign: Report

> **Note 2026-11-14 (Stage 1.1).** Labels here are the trigger mask, so the AUROCs stand. But many of the IEEE14 checkpoints in this population (offsets ≤ 0.01 and all five Phase C IEEE14 runs) are not meaningfully poisoned: an honest model scores the same soft ASR on them. Only 5 checkpoints have a valid backdoor (`ieee14_b5`, `ieee14_b5_offset0.02`, `ieee14_b5_b3_offset0.02`, `ieee39_b5`, `ieee118_b5`); restricted to those, D1/D3 AUROC is 0.70-0.80 (see `v2/stage1/STAGE1_REPORT.md` 1.5). The Gate D verdict is unchanged.

Inference-only scoring of all 43 already-trained checkpoints from Phase B (B5/B5+B3 offset sweeps, B2/B3/B2_B3) and Phase C (15 defense runs) across all 3 grids — no retraining. This is the first Phase D evaluation against the REAL, Gate-B-passing backdoor; Stage 3's earlier screening only had Phase 4/7's old, already-eroding-attack checkpoints available.

## What was built

- **D1-v2 concentration features** (c_ent, c_part, gini): `v2/common/residuals.py:concentration_features`, the corrected [0,1]-bounded, bus-count-independent formula from Step 0.3.
- **D1, D3, D4**: existing, reused unmodified (same top-5-bus aggregation, same data-only D4 cache per grid).
- **A learned logistic-regression fusion** over all 6 features, trained/tested on a checkpoint-level (not sample-level) held-out split to avoid leakage within a checkpoint.

## What was deliberately NOT built, and why

- **D2**: skipped entirely. Already established net-negative by 4 independent confirmations project-wide (Phase 6.2 ablation, Phase 8 weight search, v1.5 Stage 3, this project's own Stage 3 screening). Re-deriving it a 5th time against this population would not change that conclusion.
- **D3-v2 (adaptive-K, graph-aware pooling)**: not re-tested here. Already tested in v1.5 and REJECTED (no AUROC change vs. fixed K=5; graph expansion makes localization worse on all 3 grids). Reusing that conclusion, not re-running the same negative experiment a 2nd time against this population.
- **D4-v2 (model-differential, vs. a reference checkpoint)** and **D5 (round-trajectory signature)**: NOT built. Both need either a reference checkpoint from the SAME training run or per-round snapshots; the B5/B5+B3/Phase-C drivers only save a final checkpoint (by design, to keep those experiments cheap), so neither is available for the real-attack population without a rerun. Stated as an open item, not fabricated from unavailable data.

## Results: standalone AUROC per feature, per grid (pooled across that grid's checkpoints)

| Grid | n checkpoints | D1 | D3 | D4 | c_ent | c_part | gini | **Fused (held-out checkpoints)** |
|---|---|---|---|---|---|---|---|---|
| IEEE14 | 19 | 0.691 | 0.691 | **0.891** | 0.629 | 0.617 | 0.631 | 0.890 |
| IEEE39 | 7 | **0.621** | 0.603 | 0.601 | 0.528 | 0.532 | 0.519 | 0.575 |
| IEEE118 | 7 | **0.598** | 0.577 | 0.435 | 0.499 | 0.507 | 0.492 | 0.572 |

## Gate D verdict: FAILS

> "fused PhysBDD-v2 model-level AUROC exceeds every Phase C baseline and every single component on all three grids, and the IEEE118 AUROC at the strongest adaptive attack exceeds 0.75."

**Fusion does not beat the best standalone component on any grid**: IEEE14 (0.890 < D4's 0.891, essentially tied but not exceeding), IEEE39 (0.575 < D1's 0.621, clearly worse), IEEE118 (0.572 < D1's 0.598, clearly worse). The new concentration features (c_ent/c_part/gini) are consistently the weakest features tested, near chance on IEEE39/IEEE118 (0.49-0.53) and well below D1/D3/D4 on IEEE14 (0.62-0.63 vs. 0.69-0.89). **IEEE118's best AUROC (0.598, D1 alone) is far below the 0.75 bar** — and that bar is against the strongest *adaptive* attacker specifically, which this population doesn't even include (no detector-aware adaptive attack has been run against these new features).

This is the 5th independent confirmation of the same pattern already found 4 times in this project (PFIS-v2's held-out weight search, the scale-aware branch, v1.5's Gini/participation-ratio task, Stage 3's detector-candidate screening): **engineered feature combinations and learned fusion do not beat the best standalone detector component**, now extended to the real, Gate-B-passing backdoor population specifically (not just the old, eroding-attack checkpoints the earlier 4 confirmations used). D1 (plain physics residual) or D4 (data-only trigger recovery, grid-dependent) remain the strongest individual signals; combining them with anything tested so far does not help and sometimes hurts (IEEE39/118's fused score is worse than D1 alone).

## Honest scope note

This evaluation reuses PFIS-v1's existing D1/D3/D4 computations and the already-existing concentration-feature formula; it does not implement D2's proposed replacements (multi-scale sigma sweep, local Lipschitz), D4-v2's model-differential redesign, or D5's round-trajectory signature. The Gate D FAIL verdict above is specific to what was actually tested (D1, D3, D4, and 3 concentration features, fused via logistic regression) — not a claim that no possible redesign could ever pass Gate D, the same distinction this project has preserved for every other "declined further sweep" decision (B3's projection-radius sweep, Step 2's P3/P4 scoping, etc.).
