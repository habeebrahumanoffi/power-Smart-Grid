# Stage 5 pre-registration — IEEE118 extension of round 1. Written 2026-12-03, before any IEEE118 adaptive run.

`PREREG_STAGE5.md` (commit `704e3ec`) named IEEE118 as "a separate follow-up" and left it unrun. This file commits to running that
same, unmodified protocol on IEEE118 before looking at any result, closing that gap.

## Protocol (identical to round 1; restated for the record, nothing changed)

- Attacker: the 14 configurations of `configs.adaptive_variants()` (each of `mu_res`, `mu_conc`, `mu_bus`, `mu_fid` at 0.01/0.1/1, plus
  two joint settings at 0.1 and 1.0). Branched from the existing clean round-79 state of IEEE118 seeds 1–10 (already trained and
  committed in Stage 2; no new clean training needed), 3 threads throughout (matches how those clean models were trained).
- Development: seeds 1–3, all 14 configurations (42 runs). Selection rule unchanged: among configurations valid (lift over the paired
  clean model > 0.4, ΔR² ≤ 0.05) on ≥ 2 of 3 seeds, the most (seed × detector) non-flags over {novel-bus, WLS-BDD mean, D1}; ties by lift.
  Top 3 go to test seeds 4–10 (21 runs).
- Detectors and thresholds exactly as used throughout Stage 3/4/5 for IEEE118, calibrated on clean models only: novel-bus rule (D3 top-5
  outside the union of clean seeds 1–15/1–20 top-5 sets — IEEE118 has 20 clean models with D3 features already extracted, more than the
  10 used for the WLS/D1 thresholds), WLS-BDD mean (> max over the 10 clean models of seeds 1–10, from the committed Stage 4 file), D1
  mean residual (> max over the same 10 clean models).
- Criterion, as in round 1: a detector "holds" if at most 20% of the valid test-seed runs of every selected configuration evade it.
- Rounds 2 (chi-square-aware attacker) and 3 (quiet/low-collateral attack) are **not** extended to IEEE118 in this pass — round 1 answers
  the question that matters most (does PhysBDD's own signal still fail to a simple adaptive attacker here, and does WLS-BDD still hold),
  at a fraction of the cost of the full three-round protocol on a 118-bus grid. Extending rounds 2–3 to IEEE118 is left open.
