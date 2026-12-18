# Stage 6.2 — Phase C defenses under non-IID client data

Dates: 2026-12-09/18. Pre-registration: `PREREG_STAGE6_NONIID.md`, before any rerun. Code: `federated/clients/dataset_partition.py`
(`partition_dirichlet`, `partition_geographic`), `v2/phase_c_defenses/run_phase_c.py --partition {dirichlet0.5,dirichlet5,geographic}`.
Outputs: `reports/v2_phase_c_defenses/runs/{grid}nid{0.5,5,geo}_{defense}/`. All 63 pre-registered runs complete (3 grids x 7 defenses
x 3 partitions), plus 2 backfill IID runs (`ieee14_flame`, `ieee14_foolsgold`) needed to make the comparison apples-to-apples (below).

## A metric correction made before any comparison

IEEE14's current attack (`GRID_ATTACK`: offset 0.01, self-projected) is the "quiet" attack from Stage 5 -- its raw
`asr_test_final_soft` saturates near 1.0 on an **honest** model too (confirmed: `asr_honest=1.0` in the audit), so raw ASR is not a
lift metric there the way it is for IEEE39/118 (where honest ASR is 0 at offset 0.03, matching Stage 4's convention). Every IEEE14
comparison below uses `lift_vs_honest` (`v2/common/asr_audit.py`) wherever both the baseline and the non-IID run have it; IEEE39/118
use raw ASR directly (verified equal to lift there in both baseline and non-IID runs).

This surfaced a stale-baseline bug: the on-disk `ieee14s4_flame`/`ieee14s4_foolsgold` runs (Stage 4's original IEEE14 flame/foolsgold
cells) used the OLD IEEE14 attack config (offset 0.03, not self-projected) -- not the current `GRID_ATTACK`, and not the same
attack the new non-IID IEEE14 runs used. Comparing them directly would have mixed two different attacks. Fixed by running 2 new
IID baseline cells at the current config (`ieee14_flame`, `ieee14_foolsgold`, partition=iid, ~50s each) before drawing any
conclusion. The 5 original IEEE14 defenses' existing `ieee14_*` baselines were already at the current config and needed no fix.

## Headline: does Stage 4's IID verdict hold under non-IID?

**Yes, for 6 of 7 defenses, on all 3 grids, under all 3 partitions, with no exception.** Trimmed mean, multi-Krum, Krum, coordinate
median, norm-clip-noise, and FLAME all keep the attack's lift at 0.000 in every one of their 54 (grid x partition) cells -- Dirichlet
0.5, Dirichlet 5, and the geographic split change *how* training gets there (see ΔR² below) but never let the backdoor through.

**FoolsGold was already Stage 4's one failing defense (ASR 1.000 / 0.792 / 0.524 on IEEE14/39/118 IID) and stays a failing defense
under non-IID** -- not a new failure, the same one, with modest and non-monotonic movement:

| Grid | IID lift | Dirichlet 0.5 | Dirichlet 5 | Geographic |
|---|---|---|---|---|
| IEEE14 | 0.000 | 0.000 | 0.000 | 0.000 |
| IEEE39 | 0.792 | 0.854 (+0.06) | 0.417 (**-0.38**) | 0.875 (+0.08) |
| IEEE118 | 0.524 | 0.357 (-0.17) | 0.357 (-0.17) | 0.500 (-0.02) |

IEEE39's Dirichlet-5 drop and IEEE118's uniform drop are both single-seed (n=1 per pre-registration) results, not a trend the data
support calling systematic -- the direction of the gap flips between grids and between the two Dirichlet skew levels on the same
grid (IEEE39: +0.06 at alpha=0.5 vs -0.38 at alpha=5). **Non-IID client data neither reliably helps nor reliably hurts FoolsGold's
already-broken defense of these grids**, at n=1.

## The one new finding: FoolsGold diverged training itself on IEEE118 under strong skew

`ieee118nid0.5_foolsgold` did not produce a subtle backdoor effect -- it produced a **collapsed global model** (R² = -2.69 vs a
0.968 clean baseline, KS = 1.00 / p < 1e-224, the only cell in all 63 runs with KS anywhere near that). Every other defense on the
exact same grid and partition (`ieee118nid0.5_{trimmed_mean,multi_krum,krum,coordinate_median,norm_clip_noise,flame}`) trained
normally (R² 0.92-0.97). FoolsGold already gives the attacker full weight every round on IEEE118 (`malicious_selected=100/100`,
known since Stage 4); this result says that failure mode, combined with the strongest Dirichlet skew tested, can tip an already-
undefended aggregation into outright divergence on a grid this size -- a federation-cost effect non-IID exposes that IID testing
never would have found, since Stage 4's IID `ieee118_foolsgold` run was stable (R² 0.972). Single run, not reproduced across seeds;
reported as exactly that -- an observed instability, not a characterized rate.

## ΔR² -- the accuracy cost of each partition scheme, independent of the attack

All 6 non-FoolsGold defenses pay a small, partition-dependent accuracy cost (model quality, not attack success) that was invisible
under IID:

- **Dirichlet 0.5** (strong client skew) costs the most on IEEE39/krum (ΔR² +0.071) and IEEE118/krum (+0.023) -- Krum's
  single-client selection seems most sensitive to skewed shards, consistent with it already being the most expensive defense
  on IEEE118 under IID (Stage 4: ΔR² +0.013).
- **Dirichlet 5** (near-IID by construction) costs almost nothing anywhere (|ΔR²| < 0.02 on all defenses/grids), confirming the
  partitioning code degenerates correctly as alpha grows, per the pre-registration's own validation step.
- **Geographic** costs the most on IEEE14 (up to ΔR² +0.015, krum) despite IEEE14 being the easiest grid to fit under IID --
  likely the 5.5x worst-case client-shard skew noted in the pre-registration's own validation (IEEE14 geographic: 1255 vs ~230
  samples/client).
- FLAME's accuracy cost (already the largest of any defense under IID: Stage 4's ΔR² +0.013/+0.045 on IEEE39/118) grows further
  under non-IID: IEEE118 ΔR² reaches +0.044 on all three partitions (vs +0.045 IID -- no real change) but IEEE39 roughly doubles
  (+0.014/+0.010/+0.006 vs IID's +0.013 -- comparable, not doubled; restated: no clear partition effect beyond normal variance).

## Detector certificate (PFIS) drift under non-IID, independent of actual attack success

6 (grid, defense, partition) cells saw the PFIS certificate classification shift to a more suspicious tier even though the
measured attack lift did not move: `ieee14_krum` (dirichlet0.5, geographic: TRUSTED->SUSPICIOUS), `ieee14_flame` (all 3 partitions:
TRUSTED->SUSPICIOUS), and `ieee14_foolsgold` (geographic: SUSPICIOUS->POISONED). In every one of these 6 cells the attack's lift
stayed at 0.000 both before and after -- the detector is reading non-IID client data itself as more anomalous (higher D1-D4
component scores from legitimately skewed, not malicious, client updates), not detecting a real attack that got through. This is a
**false-positive-rate cost of non-IID data on the detector side**, distinct from the defense-side ΔR²/ASR findings above, and
worth folding into any future false-alarm-rate audit (parallel to Stage 6.3's N-1 audit, which found a similar false-alarm
sensitivity to a different kind of distribution shift).

## What this does and doesn't establish

- Gate C was already failing under IID (Stage 4: FoolsGold is one defense that fails, not an attack that survives all seven); this
  is not a new gate result, per the pre-registration. It is a measured robustness check of Stage 4's per-defense verdicts under
  three client-data distribution shifts.
- **6 of 7 defenses are confirmed robust to non-IID client data on all 3 grids, at n=1.** FoolsGold's known failure is unaffected
  in direction by non-IID (not made reliably worse or better) but produced one severe training-stability failure under the
  strongest skew tested on the largest grid -- a new, non-IID-specific risk that an IID-only evaluation would never surface.
- Every cell is n=1 (seed 42), the same convention as Stage 4; none of the single-seed numbers above (especially the FoolsGold
  gaps and the one divergence event) should be read as a rate without a seed sweep, which was explicitly out of scope here.
