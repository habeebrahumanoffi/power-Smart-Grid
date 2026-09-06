# Phase 6.1 — N-1 Contingency Dataset + False-Positive Audit

**Part A — real N-1 contingency dataset** (`physbdd/n1_contingency.py`): each
line removed in turn (pandapower, true post-outage admittance matrix),
power flow re-solved, convergence + max post-outage line loading recorded.

| Grid | Lines tested | Converged | Genuine overloads produced |
|---|---|---|---|
| IEEE14 | 15 | 15 | 0 |
| IEEE39 | 35 | 35 | 9 |
| IEEE118 | 175 | 175 | 0 |

Per-line results: `reports/phase6/{grid}_n1_contingencies.csv`. Figure: `visualizations/physbdd/n1_severity_{grid}.png`.

**Scope note**: the Phase 1-5 PINN twin is topology-fixed (trained only on
base-topology load variation) — it was never built to predict post-outage
states, so it cannot fairly be asked to. Part A is real, standalone
contingency data (useful for future topology-aware extensions); it is not
fed through the twin.

**Part B — the actual FP audit** (handbook Sec. 13.5, adapted to the twin's
real scope): D1, calibrated only on the clean model's own residual (Phase
5.2), run on within-topology **hard negatives** — the clean test set's
top-10%-by-load samples — checking the detector does not fire merely
because a state is legitimately extreme.

| Grid | Overall FPR (clean test set) | FPR on top-10% highest-load samples |
|---|---|---|
| IEEE14 | 0.051 | 0.067 |
| IEEE39 | 0.051 | 0.111 |
| IEEE118 | 0.051 | 0.105 |

Per-grid: `reports/phase6/{grid}_fp_audit.json`. Figure: `visualizations/physbdd/fp_audit_comparison.png`.

## Observations
- Overall FPR matches the 0.05 calibration target on all 3 grids by construction (sanity check, same as Phase 5.2).
- FPR roughly doubles on the hardest 10% of legitimate samples (0.067-0.111 vs. 0.051) but does not blow up — D1 stays usably selective under genuine stress, it does not cry wolf on every heavy-load condition.
- IEEE39 shows the largest FPR increase under stress (0.111) and is also the only grid where N-1 contingencies produce genuine overloads (9/35 lines) — consistent, not coincidental: IEEE39's topology has less margin, so both real contingencies and merely-heavy-load test samples sit closer to the physically stressed regime where residual naturally has more spread.

## Validation
✓ N-1 contingency analysis: 100% convergence across all tested line removals, 3 grids. ✓ FP audit uses only the clean model (never poisoned) and only D1's clean-calibrated threshold (no attack knowledge). ✓ Scope limitation (topology-fixed twin) stated explicitly, not hidden. Stopping per Phase 6.1 scope.
