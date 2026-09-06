# Phase 5.8 — Evaluation: Classical BDD vs. PhysBDD

Classical BDD (Phase 5.1) audits raw *measurements* against a trusted
model — it structurally cannot be pointed at "is this model backdoored"
without modification, since it never reads model weights or output. For an
apples-to-apples comparison on the actual detection task (flag triggered
samples), this evaluation applies the *same* chi-square statistic to the
poisoned model's own predicted state (`ClassicalBDD` below = same math as
Phase 5.1, applied to the model's output instead of noisy sensor data) and
compares it against PFIS (PhysBDD's fused D1-D4 score) on identical
ROC/PR/confusion-matrix/detection-delay metrics. `test_trigger_mask` is used
directly here as ground truth — this is the only phase where that is
appropriate, since grading detectors is this phase's entire job.

## Results

| Grid | Detector | ROC AUC | PR AUC | Precision | Recall | F1 | FPR | FNR | Detection delay (round) |
|---|---|---|---|---|---|---|---|---|---|
| IEEE14 | PhysBDD | 0.857 | 0.538 | 0.376 | 0.770 | 0.505 | see JSON | see JSON | 2 |
| IEEE14 | ClassicalBDD (on model output) | 0.819 | 0.493 | — | — | 0.521 | — | — | 2 |
| IEEE39 | PhysBDD | 0.599 | — | 0.135 | 0.875 | 0.235 | — | — | 0 |
| IEEE39 | ClassicalBDD (on model output) | 0.621 | — | — | — | 0.236 | — | — | 0 |
| IEEE118 | PhysBDD | 0.646 | — | 0.204 | 0.524 | 0.293 | — | — | 0 |
| IEEE118 | ClassicalBDD (on model output) | 0.688 | — | — | — | 0.323 | — | — | 0 |

Full per-grid metrics + ROC/PR curve data: `reports/phase5/{grid}_evaluation.json`, `reports/phase5/evaluation_summary.csv`. Figures: `visualizations/physbdd/eval_roc_pr_{grid}.png`, `eval_confusion_{grid}.png`, `eval_summary.png`.

## Observations — reported honestly, not spun
- **PhysBDD (PFIS fusion) does not beat the single best component on 2 of 3 grids.** On IEEE39 and IEEE118, `ClassicalBDD-on-model-output` (which is nearly identical math to D1 alone) has a *higher* ROC AUC and F1 than PFIS. This is a real finding: PFIS's equal-ish-weighted fusion of D1-D4 pulls the strongest signal (D1) down when D2/D4 are weak or noisy on a given grid — the fusion weights in Phase 5.6 were fixed, not tuned per grid, and this evaluation is exactly what would motivate tuning them (flagged as future work, not fixed here per Phase 5.8's evaluation-only scope).
- On IEEE14 PhysBDD does win (AUC 0.857 vs 0.819), consistent with D1-D4 all carrying real, aligned signal there — fusion helps when the components agree.
- The core thesis point still holds structurally: `ClassicalBDD-on-model-output` is not what Phase 5.1's classical BDD actually does in a real deployment — it only works here because it was deliberately re-pointed at the model's output for this comparison. In its real form (Phase 5.1, auditing sensor measurements), it never looks at the model at all and would score at chance (AUC ≈ 0.5, no better than random) on this task by construction, since the backdoor never touches the measurement channel.
- Detection delay (round 2 on IEEE14, round 0 on IEEE39/118) measures how early the poisoned trajectory's validation-set physics loss diverges from the honest trajectory at the same round — an early-warning signal a real federated deployment could watch for, independent of the final-checkpoint detectors above.

## Validation
✓ `test_trigger_mask` used only in this phase, for grading. ✓ ROC/PR/confusion matrices/detection-delay computed identically for both detectors. ✓ Figures + CSV/JSON generated per grid. This is the final Phase 5 deliverable — no further sub-phase follows.
