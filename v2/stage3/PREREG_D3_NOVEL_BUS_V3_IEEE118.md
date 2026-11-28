# Pre-registration v3 — D3 "novel bus" detector, blind test on IEEE118 (written 2026-11-28, before training the test models)

Same detector and decision rule as `PREREG_D3_NOVEL_BUS.md` (v1, `9d20807`) and `PREREG_D3_NOVEL_BUS_V2.md` (v2, `de6298a`),
which was confirmed blind on IEEE14 and IEEE39 (38/40 attacked flagged, 0/20 clean, attacked bus named 38/38).

## Clean reference (the one deviation from v2, stated in advance)

v2 used 15 clean reference models per grid. IEEE118 has 10 clean models (seeds 1–10). Their top-5 bus vocabulary grows
5, 7, 8, 8, 9, 9, 9, 10, 10, 10 with the number of models (in seed order), i.e. it reaches 10 buses at the 8th model and does not
grow over the last three. The reference is therefore the **10 clean IEEE118 models of seeds 1–10**. If this is too small, it will
show up as false positives on the blind clean models, and that result will be reported as is.

Known before this test: none of the 10 clean IEEE118 models has the target bus (75) in its top-5; seeds 1–10 have been looked at and
are not used for evaluation.

## Blind set

Fresh IEEE118 seeds **11–20** (10 clean + 10 variant A, B5 offset 0.03 + 10 variant B, offset 0.04), trained with the Stage 2 driver
after this file is committed, 3 threads per shard.

## Criterion, fixed now

Detection ≥ 0.8 **and** false-positive rate ≤ 0.1 (at most 1 of the 10 fresh clean models flagged). Also reported: Wilson 95%
intervals, AUROC of `novel_weight`, whether the flagged novel bus is the true target, and detection within each outcome class.
