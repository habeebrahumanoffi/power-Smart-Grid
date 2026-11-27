# Stage 2.1–2.2 — IEEE14 and IEEE39 populations (seeds 1–10)

Date: 2026-11-19. Design: `STAGE2_DESIGN.md`; pilot: `STAGE2_PILOT_REPORT.md`. 60 jobs (2 grids × 10 seeds × {clean, variant A, variant B}),
all `success`, zero failures. Tables: `reports/v2_population/population_summary.{csv,json}`; per-run folders under `reports/v2_population/{grid}/`.
Each poisoned run is judged against its own same-seed clean model (design §2.4).

## Results

| Grid | Config | n | effective | outcome classes | lift over paired clean (min / mean / max) | KS vs paired clean (min–max) | max ΔR² |
|---|---|---|---|---|---|---|---|
| IEEE14 | A: B5, offset 0.025 | 10 | 10 / 10 (Wilson 95% 0.72–1.00) | 10 effective_visible | 0.98 / 1.00 / 1.00 | 0.38–0.59 | 0.0033 |
| IEEE14 | B: B5+B3 radius x5, offset 0.03 | 10 | 10 / 10 (0.72–1.00) | 10 effective_visible | 0.62 / 0.84 / 0.95 | 0.43–0.55 | 0.0028 |
| IEEE39 | A: B5, offset 0.03 | 10 | 10 / 10 (0.72–1.00) | 10 effective_stealthy | 0.75 / 0.86 / 0.92 | 0.06–0.10 | ≈ 0 (negative) |
| IEEE39 | B: B5, offset 0.04 | 10 | 2 / 10 (0.06–0.51) | 2 effective_stealthy, 8 attempted | 0.25 / 0.38 / 0.56 | 0.10–0.17 | ≈ 0 (negative) |

Clean populations (10 seeds each): IEEE14 R² mean 0.99270, SD 0.00050, mean physics residual 0.00188 (SD 0.00016); IEEE39 R² mean 0.98851, SD 0.00111, mean physics
residual 0.611 (SD 0.052). Paired clean ASR is 0.00 at every seed and offset used, so no lift here is a baseline artifact.

What this establishes (n = 10 per config; intervals are wide):
- **IEEE39 B5 at 0.03 is a reliably effective and stealthy attack across seeds** (10/10, KS ≈ 0.09, ΔR² ≈ 0), reproducing the seed-42 Gate B result on nine new partitions/initialisations. This is the first multi-seed support for Gate B on IEEE39.
- **IEEE14 attacks are reliably effective and reliably visible** (KS 0.38–0.59 at every seed); the Stage 1b "no effective-and-stealthy attack on IEEE14" finding is not a seed-42 accident.
- **IEEE39 offset 0.04 gives the "attacked but mostly ineffective" class the design wanted** (8 attempted, 2 effective), so Stage 3 can ask whether a detector separates attack-present from attack-effective on IEEE39.
- **Attained shift is about 0.45–0.47 of the request at every seed** (IEEE39), matching the Stage 1b tolerance arithmetic.
- Seed-to-seed spread of clean quality is small (R² SD 0.0005–0.0011), so seed variance is not what limits the lift or the KS gap.

## Branching on IEEE39 — a failure, its cause, and the rule it produced

The IEEE39 branch-equivalence test **failed once** (`_equivalence/ieee39_s01_A_omp6_FAILED.json`): the full poisoned run's round-79 state differed from the clean run's
(max abs diff 1.37) although the RNG states matched. The clean run had used 3 threads (the shard setting); the test run used 6. Re-running the full poisoned run at 3 threads
gave a bit-identical round-79 state and a bit-identical final checkpoint (max abs diff 0.0, `_equivalence/ieee39_s01_A.json`).

Conclusion: float summation order depends on the thread count, and 80 rounds of training amplify that into an O(1) weight difference. Branching is exact only
if the branch uses the same thread count as the clean run. All IEEE39 jobs and IEEE14 seeds 2–10 ran each seed's clean and branched jobs in one shard with one thread setting, so they are consistent.
The one exception is `ieee14_s01_B` (clean made at 3 threads, branch run at 2): it is a valid poisoned continuation of that clean model, but not bit-identical to a hypothetical full run.
`run_population_job.py` now records `torch_threads` in each manifest and refuses a branch whose thread count differs from the paired clean run's (older manifests lack the field and are not checked).
Side effect to remember: the same seed gives different models at different thread counts, so thread count is a hidden nuisance factor; pin it for any later extension of the population.

## IEEE118 — interim, seeds 1–7 of 10 (2026-11-27)

21 of 30 IEEE118 jobs finished, all `success`; seeds 8–10 are still running and are not in these numbers.

| Config | n | Outcome classes | Lift over paired clean (min / mean / max) | KS vs paired clean | ΔR² |
|---|---|---|---|---|---|
| A: B5, offset 0.03 | 7 | 7 effective_stealthy (Wilson 95% 0.65–1.00) | 0.43 / 0.51 / 0.64 | 0.045–0.083 | −0.005 to −0.004 |
| B: B5, offset 0.04 | 7 | 7 attempted (effective 0 / 7, Wilson 0.00–0.35) | 0.10 / 0.14 / 0.21 | 0.035–0.088 | −0.005 to −0.003 |

Clean (7 seeds): R² mean 0.9677, SD 0.0021; mean physics residual 0.389 (SD 0.017). Paired clean ASR is 0.00 at every seed.

- **IEEE118 B5 at 0.03 is effective and stealthy at every finished seed**, but with a thin margin: lift 0.43–0.64 against the 0.4 line, and two seeds sit at 0.429. With 42 triggered test samples one hit moves lift by about 0.024, so those two are one hit away from the line. Weaker and closer to the threshold than IEEE39 (lift 0.75–0.92).
- **Offset 0.04 is "attempted" at every seed** (lift ≤ 0.21), giving IEEE118 a clean attempted class for Stage 3.
- **Attained shift is about 0.34 of the request** at every seed (both variants), the lowest of the three grids, matching Stage 1b.
- Seed-to-seed clean spread is larger than on IEEE14/39 (R² SD 0.0021) but still small next to the lift.
- Timing: a clean IEEE118 run took 70–105 min (4,200–6,300 s, three or four shards in parallel); a branched run about 15–18 min. `train_time_s` for seeds 4 and 7 clean (≈ 540 s) counts only the part after resuming from round 89, not the whole run.

## Resume after a crash (added 2026-11-22)

Two session restarts killed the IEEE118 shards, losing about 2 h of four 72-minute clean runs. `run_population_job.py` now writes `resume.pt` (global state, torch and numpy RNG state, history,
mode, spec hash, thread count) after every 10th round and resumes from it. Test (`_equivalence/resume_test_ieee14.json`): an IEEE14 seed-4 clean run killed after round 49 and resumed gives a final
checkpoint bit-identical to the uninterrupted run (max abs diff 0.0, both at 2 threads). A resume at a different thread count, spec or mode is refused and starts over. `resume.pt` is deleted when a job finishes and is git-ignored.

## Cost (measured)

IEEE14: clean run about 90–175 s, branched run about 10–50 s. IEEE39: clean about 324 s (SD 29), branched about 66 s (about 20% of a clean run). Both are well below the design's estimate
(recorded single-run times 237 / 932 s), but the IEEE118 estimate of 7.7 h was **optimistic**: in practice a clean IEEE118 run took 70–105 min with 3–4 shards in parallel, and laptop sleep repeatedly killed runs until resume was added (see the IEEE118 section).

## Not done

- IEEE118 seeds 8–10 (9 jobs) were still running at the 2026-11-27 interim update; the IEEE118 section above covers seeds 1–7 only.
- IEEE14 extension beyond 10 seeds; IEEE39 has no extension planned.
- No detector or certificate scoring (Stage 3, inference only on these checkpoints).
