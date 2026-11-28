# Pre-registration — D3 "novel bus" detector (written 2026-11-28, before any evaluation)

## Where the idea came from (honest provenance)

In the Stage 3 baseline pass, PhysBDD's D3 top-5 bus set contained the attacked bus in 59/60 attacked models and 0/30 clean
models, counted over **all** seeds 1–10. The idea is therefore post hoc with respect to seeds 1–10. Seeds 7–10 were used to see the
pattern, so an evaluation on them is **semi-blind** (the rule is fixed now, but the data were looked at). Only seeds that did not
exist when the idea was formed (11–15) give a **blind** test.

## Detector (label-free; no knowledge of the target bus)

For a grid, let the **clean reference** be the D3 top-5 bus sets of the clean models of the development seeds 1–6
(the same D3 as in `s3_extract.py`: buses ranked by mean residual on the model's own D1-flagged samples).

- `C` = the union of the top-5 sets of the 6 clean development models ("buses a clean model may rank in its top-5").
- `f(b)` = fraction of the 6 clean development models whose top-5 contains bus `b`.
- **Primary score** `novel_count` = number of the audited model's top-5 buses that are not in `C` (integer 0–5).
- **Secondary score** `novel_weight` = sum over the audited model's top-5 buses of `1 − f(b)` (continuous, 0–5); used only to break ties for AUROC.
- **Decision rule:** flag the model as attacked if `novel_count >= 1`.

## Evaluation, fixed in advance

- Contrast: any attack (variants A and B, all outcome classes) vs clean, per grid.
- Metrics per grid: AUROC of `novel_weight`; detection rate (attacked models flagged) and false-positive rate (clean models flagged) under the decision rule, each with a Wilson 95% interval.
- **Semi-blind set:** seeds 7–10 (all three grids).
- **Blind set:** fresh seeds 11–15 on IEEE14 and IEEE39 (Stage 2 driver, same variants, same 3-thread setting), trained after this file is committed. IEEE118 fresh seeds are optional (about 3 CPU-hours) and, if run, are evaluated by the same rule.
- The clean reference stays seeds 1–6 for every evaluation; it is not updated with seeds 7–15.
- Success criterion for "lead confirmed" on a grid: on the blind set, detection ≥ 0.8 **and** at most 1 false positive among the clean models. Anything else is reported as not confirmed. A secondary note, not part of the criterion: whether the flagged novel buses include the true target bus (localization).

## What would count against it

- Clean blind models whose top-5 contains buses outside `C` (the clean top-5 set is not stable across seeds).
- Attacked blind models whose top-5 stays inside `C`.
