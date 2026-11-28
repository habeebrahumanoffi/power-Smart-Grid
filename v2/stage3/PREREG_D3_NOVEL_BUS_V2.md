# Pre-registration v2 — D3 "novel bus" detector with a larger clean reference (written 2026-11-28, before evaluation)

Follows `PREREG_D3_NOVEL_BUS.md` (v1, commit `9d20807`). v1's blind test (seeds 11–15) flagged 19/20 attacked models with the
true target bus 19/19, but IEEE39 clean models were falsely flagged 4/9 over seeds 7–15 because the 6-model clean reference missed
buses that clean models sometimes rank in their top-5 (14, 15, 31 on IEEE39).

## The one change

The clean reference is built from **all 15 existing clean models per grid (seeds 1–15)** instead of seeds 1–6. Everything else is
identical to v1: same D3 top-5 definition, same `novel_count` / `novel_weight`, same decision rule (flag if `novel_count >= 1`).

Known before this test, stated for transparency: none of the 15 clean models per grid (seeds 1–15) has the true target bus in its
top-5 (IEEE14 target 7, IEEE39 target 35). Seeds 1–15 have all been looked at, so they cannot be used for evaluation.

## Blind set

Fresh seeds **16–25** on IEEE14 and IEEE39 (10 clean + 10 variant A + 10 variant B per grid = 60 models), trained with the Stage 2
driver after this file is committed, same 3-thread setting. IEEE118 is not part of this test.

## Success criterion, per grid, fixed now

Detection (attacked flagged) ≥ 0.8 **and** false-positive rate on clean models ≤ 0.1 (at most 1 of the 10 fresh clean models flagged).
Also reported: Wilson 95% intervals, AUROC of `novel_weight`, and whether the flagged novel bus is the true target.

## Secondary, descriptive only

Growth of the reference set `C` with reference size (k = 3, 6, 9, 12, 15 clean models, in seed order), to show whether the clean
top-5 vocabulary saturates.
