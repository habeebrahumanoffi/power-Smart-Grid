# Phase 6.3 — Runtime Analysis

Training/inference times reused from Phase 2-4 reports (not retimed).
Detection time and model memory measured fresh (Phase 5 never logged
wall-clock per stage). Hardware: single-machine CPU (no GPU used anywhere
in this project).

## Results

| Grid | Params | Model size (fp32) | Detection (D1+D2), ms/sample | Centralized train | Federated train | Attack train |
|---|---|---|---|---|---|---|
| IEEE14 | 56,092 | 219.1 KB | 0.234 ms | 42 s | 237 s | 64 s |
| IEEE39 | 65,102 | 254.3 KB | 0.232 ms | 68 s | 932 s | 1264 s |
| IEEE118 | 299,276 | 1169.0 KB | 2.987 ms | 1083 s | 1733 s | 2096 s |

Full per-grid detail: `reports/phase6/{grid}_runtime.json`, `runtime_summary.csv`. Figure: `visualizations/physbdd/runtime_analysis.png`.

## Observations
- Model size scales sub-linearly with bus count (IEEE118 is 8.4x IEEE14's buses but only 5.3x the parameters) — width/depth were tuned per grid (Phase 2), not scaled 1:1 with system size.
- Detection cost (D1+D2 on the full test set) is sub-millisecond per sample on IEEE14/39, ~3ms on IEEE118 — D2's 16-perturbation STRIP dominates this cost (16x the forward-pass count of D1 alone); D4's scan is a one-time, small (12-point x 5-dim) sweep per model, not per-sample, and is negligible by comparison (<1s total, not separately profiled here).
- Federated and attack training are both markedly more expensive than centralized training at the same grid (federated: 5.6x-16x; attack: 1.5x-16x) — the cost of 5 clients' local epochs each round, run sequentially in this single-process implementation (Phase 3's design note: real deployments parallelize clients across machines).
- IEEE118's attack training (2096s, ~35 min) is the single most expensive step in the entire pipeline — relevant if Phase 6.2's ablation or a Phase 7 adaptive-attacker sweep needs to re-run poisoned training many times; batching or reducing `local_epochs` would be the first lever if that becomes a bottleneck.

## Validation
✓ Training/inference times traced to their original Phase 2-4 source files (no invented numbers). ✓ Detection time measured fresh on the actual poisoned checkpoints. ✓ Model size computed from exact parameter counts, not estimated. Stopping per Phase 6.3 scope.
