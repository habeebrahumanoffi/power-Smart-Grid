# Stage 2.0 — IEEE14 pilot (seeds 1–3)

Date: 2026-11-15. Design: `STAGE2_DESIGN.md`. Code: `run_population_job.py`, `run_matrix.py`, `summarize_population.py`,
`test_branch_equivalence.py` (all new under `v2/stage2/`; the only edit outside it is the additive optional `honest_V` argument of
`v2/common/asr_audit.py:soft_asr_audit`, default unchanged). Outputs: `reports/v2_population/ieee14/`, `population_summary.{csv,json}`,
`reports/v2_population/_equivalence/`, checkpoints under `v2/stage2/checkpoints/ieee14/`.

## Gates

| Gate | Result |
|---|---|
| Branching is exact | **Pass.** IEEE14 seed 1, variant A: poisoned-full round-79 state and RNG state equal the clean round-79 state and RNG state (max abs diff 0.0); poisoned-full final checkpoint equals the poisoned-branched final checkpoint tensor by tensor (max abs diff 0.0, identical SHA-256 `dba4ad78…20e5`). Branching is adopted. |
| Second invocation is a no-op | **Pass.** Re-running the matrix skipped all 9 jobs ("already succeeded with matching spec"). |
| Outcome table produced | **Pass.** 9 runs (3 clean, 3 × variant A, 3 × variant B), all `success`, manifests carry seed, spec hash, git commit, torch version, wall time, checkpoint SHA-256 and the branch-file SHA-256. |

## Results (n = 3 seeds; descriptive only)

| | clean | A (B5, offset 0.025) | B (B5+B3 radius x5, offset 0.03) |
|---|---|---|---|
| runs | 3 | 3 | 3 |
| class | – | 3 / 3 effective_visible | 3 / 3 effective_visible |
| lift over the paired same-seed clean model | – | 0.98–1.00 (mean 0.99) | 0.77–0.89 (mean 0.82) |
| paired clean model's own ASR | 0.00 at all 3 seeds | | |
| KS vs paired clean | – | 0.38–0.52 (mean 0.44) | 0.43–0.50 (mean 0.47) |
| delta R2 vs paired clean | – | 0.0021–0.0029 | 0.0018–0.0026 |
| R2 | mean 0.99258, sd 0.00074 | 0.9889–0.9909 | 0.9899–0.9909 |

- Clean seed-to-seed variance is small: R2 sd 0.0007, mean residual sd 0.00018 (mean 0.0019). Clean KS vs the seed-42 clean model averages 0.069.
- Both IEEE14 variants are effective at every seed, with the attack clearly visible (KS 0.38–0.52, far above the 0.15 stealth line). This reproduces the Stage 1b finding at three new seeds: on IEEE14 an effective attack is a visible one.
- The effective rate has a Wilson 95% interval of 0.44–1.00 at n = 3, so "reliable" is not yet established; the §4 stop rule (below 3 of 10 effective) is not triggered.
- The paired clean model scores ASR 0.00 at offsets 0.025 and 0.03, so lift here is not inflated by an honest-baseline artifact (unlike offsets ≤ 0.02).

## Cost

Clean run 170–180 s (IEEE14, 2 threads, three shards in parallel). Branched poisoned run 21–51 s, about 12–29% of a clean run (seed 1 ran
while the equivalence test and other jobs competed for CPU). The design's 30% estimate holds or is slightly pessimistic for IEEE14; IEEE39/118 are untested.

## Not done / next

- IEEE14 seeds 4–10 (and the extension towards 30) have not been run; the summary above is a pilot, not the population.
- IEEE39 and IEEE118 have no Stage 2 runs yet. IEEE118 waits for the two pending offset 0.04/0.05 runs (still marked running).
- No detector or certificate scoring is part of Stage 2 (Stage 3, inference only).
