# Stage 3 — Detector Candidate Screening

Zero new training, zero new model forward passes. Reuses `r_p`, `r_q`,
`physics_residual_per_sample` (D1), and `test_trigger_mask` already saved in
every Phase-B Core run's `predictions.npz`. D3 reuses
`experiments/phase_b_core/run_late_attack.py:_d3_per_sample` read-only. Gini
and participation ratio use the exact formulas already implemented and
tested in `experiments/physbdd_v15/v15_features.py`.

## Research question

Does a scale-aware residual-concentration feature (Gini coefficient,
participation ratio) improve detection when combined with D1/D3, **on
Phase-B Core's checkpoints specifically** — the one condition v1.5 never
tested, since v1.5 only evaluated against Phase 4 (every-round attack) and
Phase 7 (adaptive attacker) checkpoints?

**Hypothesis, stated before running, not assumed true:** these features
might help here specifically because the adversarial-scar audit already
found grid-scale-dependent *concentration* differences in this exact data
(IEEE14's residual shift generalizes into the untriggered population;
IEEE118's stays localized to the trigger corridor) — a mechanism Gini and
participation ratio are designed to capture. A null result, replicating
v1.5's prior finding, was explicitly accepted in advance as a legitimate
outcome.

## Method

For each of the 12 Phase-B Core runs: compute D1 (existing), D3 (recomputed
via the existing, tested function), Gini, and participation ratio per
sample. Deterministic 50/50 stratified split (SEED=42, same convention as
Phase 8/9/v1.5). Candidate = logistic regression on
[D1, D3, Gini, participation_ratio], standardized, fit on the train half,
evaluated by AUROC (label = `test_trigger_mask`) on the held-out test half —
identical methodology to v1.5 Task 5's complementarity combo.

D2 (STRIP) and D4 (trigger-recovery) were deliberately excluded from this
comparison: both require reloading each checkpoint and running new forward
passes (perturbation sweep for D2, load-scale sweep for D4), a materially
larger scope than "one clearly defined feature," and both are already
independently established as net-negative (D2, Phase 6.2) or anti-correlated
on IEEE118 (D4, Phase 9) — neither is a promising extension target.

## Results

| Run | D1 | D3 | Gini | Participation ratio | D1+D3+Gini+PR combo | Best |
|---|---|---|---|---|---|---|
| ieee14_λ10 | 0.9595 | 0.9629 | 0.8103 | 0.7702 | **0.9691** | combo |
| ieee14_λ30 | 0.9730 | 0.9755 | 0.8463 | 0.8157 | **0.9767** | combo |
| ieee14_λ50 | 0.9810 | 0.9818 | 0.8574 | 0.8195 | **0.9828** | combo |
| ieee14_λ100 | 0.9844 | 0.9853 | 0.8349 | 0.8045 | **0.9856** | combo |
| ieee39_λ10 | **0.7316** | 0.5334 | 0.5141 | 0.4851 | 0.7079 | D1 |
| ieee39_λ30 | **0.8282** | 0.8172 | 0.6551 | 0.6660 | 0.7218 | D1 |
| ieee39_λ50 | **0.8530** | 0.8485 | 0.6866 | 0.7065 | 0.7624 | D1 |
| ieee39_λ100 | 0.8752 | **0.8760** | 0.7272 | 0.7415 | 0.8255 | D3 |
| ieee118_λ10 | 0.7351 | **0.8095** | 0.7160 | 0.7705 | 0.6553 | D3 |
| ieee118_λ30 | 0.7745 | **0.8754** | 0.7571 | 0.8118 | 0.8224 | D3 |
| ieee118_λ50 | 0.7850 | **0.8837** | 0.7610 | 0.8204 | 0.8283 | D3 |
| ieee118_λ100 | 0.7973 | **0.8896** | 0.7630 | 0.8303 | 0.8589 | D3 |

**Pattern across all 12 configurations:** D1 and D3 consistently dominate.
Gini and participation ratio, standalone, are consistently and substantially
weaker (e.g. IEEE39: 0.49–0.73 vs. D1/D3's 0.73–0.88). D3 is notably
stronger than D1 specifically on IEEE118 (0.80–0.89 vs. 0.73–0.80) — worth
noting, but not the question this screening was designed to answer.

## Keep/reject decision (at λ=100, the configuration tied to Stage 2)

| Grid | Combo AUROC | Best standalone (D1 or D3) | Combo beats standalone? |
|---|---|---|---|
| IEEE14 | 0.9856 | 0.9853 | **True** — margin 0.0003, negligible |
| IEEE39 | 0.8255 | 0.8760 | **False** |
| IEEE118 | 0.8589 | 0.8896 | **False** |

**Decision: REJECT.** The candidate does not improve the operational
trade-off. It is effectively tied with standalone detection on IEEE14 (where
D1/D3 are already near-ceiling, ~0.98, leaving little room for any addition
to help) and actively *worse* than the best standalone detector on both
IEEE39 and IEEE118 — the two grids where the certificate already stays
TRUSTED and where improvement would have mattered most.

## Why this result matters beyond a single negative outcome

This is the **fourth independent confirmation** of the same finding, now
across four different experimental branches and three different checkpoint
populations:

1. PFIS-v2 retuning (Phase 8) — effectively zeroed D2's weight, didn't add concentration features
2. The scale-aware branch — entropy rejected, Gini/participation-ratio never beat D1/D3 on Phase 4/7 checkpoints
3. PhysBDD v1.5 Task 2 — same features, same conclusion, same checkpoints as (2)
4. **This screening (Stage 3)** — same features, same conclusion, on an entirely new, previously-untested checkpoint population (Phase-B Core's late-round-injection runs)

Four independently-run evaluations on three distinct sets of trained models
converging on the same negative result is stronger evidence that this is a
structural limitation of the Gini/participation-ratio features themselves,
not an artifact of any one checkpoint population or evaluation split.

## What this does not establish

- Does not evaluate D2 or D4 in combination (explicitly out of scope, see Method)
- Does not test other possible concentration features (only the two already
  implemented and previously tested)
- Does not retrain or recalibrate PFIS-v1 in production — no production file
  was touched
- A single train/test split per run, not a multi-seed robustness check — a
  screening result, matching this project's "screening, not benchmark"
  discipline for Stage 2 and 3 alike

## Artifacts

- `run_candidate_eval.py` — the evaluation script
- `reports/stage3_detector_candidate/candidate_results.json` — full per-run results
- `reports/stage3_detector_candidate/keep_or_reject_decision.json` — the decision summary
