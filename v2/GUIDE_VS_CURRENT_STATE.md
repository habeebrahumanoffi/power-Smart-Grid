# PhysBDD v2 Implementation Guide vs. Current Repository State

Cross-reference of `PhysBDD_v2_Implementation_Guide (1) new.md` (2026-09-22, @Hariprasath BR) against what has actually been built and run in this repository as of this entry. `v2/STEP_BY_STEP_GUIDE.md` is the operative execution plan derived from the same guide; this document is the explicit objective-by-objective and phase-by-phase accounting the guide itself asks for ("acceptance gates for all 12 objectives").

## Status as of 2026-10-25: Gate A PASSES, Gate B PASSES on ALL 3 GRIDS

The guide states its own dependency chain explicitly: **"Fix the attack before touching the defense. No detector work should start until Phase B's gate passes"** and **"nothing in D, E, or G is meaningful before Gate B passes."** Gate B's pass condition: *"for at least one configuration per grid, final-round test ASR lift exceeds 0.4, clean-subset R2 drops by less than 0.01, and the KS statistic on clean-subset residuals stays below 0.15."*

**Gate A: PASS.** See `v2/phase_a_audit/GATE_A_REPORT.md`. A1/A3/A5/A6 done and verified (A5's unified residual function matches cached values to exact floating-point equality); A2/A4 remain partial/unbuilt infrastructure, stated honestly. The guide's literal reproducibility test (IEEE14 R2 to 4dp at seed 42, skip-on-rerun) passes.

**Gate B: every hard-target lever tested fails; the soft-target lever (B5), and B5+B3 combined on IEEE14, passes on all 3 grids.**
- B1 (late-round injection alone): RED (Phase-B Core, 12 runs) -- max lift 0.033.
- B2 (collusion): raises lift (+0.07/+0.21/+0.29 by grid) but destabilizes the model (IEEE118 R2=-7.68, KS=1.0 everywhere).
- B3 (norm projection): restores stability but drives ASR to 0.
- B4 (lambda_bd retune): folded into B1 (sweep over {10,30,50,100}) and into P4 below.
- Step 2 probe P1/P2 (LR decoupling / gamma override): best lift +0.1875 (IEEE39, gamma=8), still under GO, destroys clean utility (dR2=0.895).
- Step 2 probe P3 (window-length variants) / P4 (IEEE14 lambda_bd up to 1000): erosion persists regardless of window length; raw lambda-cranking on IEEE14 clears lift+utility at lambda>=500 but fails stealth badly (KS 0.88-0.89).
- **B5 (soft target, 0.03 p.u. offset instead of an absolute 1.00 p.u.): PASSES Gate B on IEEE39 (confirmed as a plateau across offsets 0.01-0.03, not one lucky point) and IEEE118 (one confirmed point, 0.03). Alone, FAILS on IEEE14 at every offset tested (0.01-0.08) -- ASR is highest at the smallest offsets but KS never drops below 0.356.**
- **B5+B3 combined (soft target PLUS norm projection onto the median honest update, a lever never previously tried): PASSES Gate B on IEEE14 too, across a confirmed plateau of offsets 0.001-0.02 (ASR=1.000, dR2<0.001, KS=0.042-0.064 throughout). Breaks down cleanly at offset>=0.03 (ASR collapses, projection radius too tight for the larger required shift).**

On IEEE39/IEEE118 at the passing configurations, the PFIS-v1 certificate reports **TRUSTED** -- a clean miss. On IEEE14, the certificate reports **SUSPICIOUS** (flagged_rate~0.084, just above the 0.08 TRUSTED cutoff) -- an ambiguous, low-confidence call, distinct from a clean miss but also not a confident catch. That the existing detector does not confidently catch a now-real, durable, low-cost backdoor on ANY of the three grids is the single most important new fact this guide-following work has produced.

Per the guide's own dependency chain, Phase C/D/E/G are now meaningful **on all three grids**. IEEE14's attack requires the B5+B3 combination specifically (plain B5 is insufficient there) -- any Phase C-G evaluation on IEEE14 should use that combined configuration as its representative durable attack, not plain B5.

## Six decisions (guide's own pre-code checklist)

| # | Decision | Status |
|---|---|---|
| 1 | Evaluate at model level (30 clean + 30 poisoned models/grid) | Not done -- requires Phase A's matrix driver and Gate B passing first |
| 2 | Abandon the clean reference twin (self-calibration) | Not done -- Phase E, blocked on Gate B |
| 3 | Scale-free spatial aggregation | Partially done: `v2/common/residuals.py:concentration_features()` implements the corrected c_part/gini formula (Step 0.3); not yet wired into any detector (that's Phase D, blocked on Gate B) |
| 4 | Fix the attack before the defense | **This is exactly the current blocking point** -- see above |
| 5 | Learn the fusion, never hand-set it | Not done -- Phase D, blocked on Gate B |
| 6 | Keep every negative result | Done throughout -- RED, Gate-B-fails-9/9, Stage 3 REJECT, the probe's PARTIAL-leaning-NO-GO are all preserved, not hidden |

## Phase-by-phase status

| Phase | Guide's goal | Status in this repo |
|---|---|---|
| **A — Foundation** | Seed matrix, manifests, determinism, matrix driver, residual extraction, housekeeping | **Gate A PASSES (2026-10-25).** A1 seed externalization, A3 determinism (`v2/common/determinism.py`, new), A5 unified residual function (`v2/common/residuals.py:per_sample_residual`, new, validated to exact floating-point equality against cached values), A6 housekeeping: all done. A2 (one shared manifest schema) and A4 (one YAML matrix dispatcher) remain unbuilt as general infrastructure -- every v2 experiment uses its own purpose-built driver with its own skip-if-cached logic, which satisfies A2/A4's intent but not their letter. The guide's own literal Gate A test (reproduce IEEE14 R2 to 4dp at seed 42, skip on rerun) passes: `v2/phase_a_audit/GATE_A_REPORT.md`. |
| **B — Threat repair** | Gate B: lift>0.4, dR2<0.01, KS<0.15, at least one config per grid | **FULL PASS (2026-10-25): all 3 grids.** B1 (RED) -> B2/B3/B2_B3 (Gate B fails 9/9) -> Step 2 probe P1-P4 (complete, NO-GO on the hard target) -> **B5 soft target: PASSES on IEEE39/IEEE118 (certificate TRUSTED)** -> **B5+B3 combined: PASSES on IEEE14 too (certificate SUSPICIOUS)**. A real backdoor, not confidently caught by the existing detector, now exists on every grid. |
| **C — Defense baselines** | 6 aggregation defenses + 4 model-side detectors, full grid | **Gate C's literal test PASSES (2026-10-25), corrected prerequisite.** 5 aggregation defenses (Trimmed-mean, Multi-Krum, Krum, Coordinate-median, Norm-clip+noise) tested against each grid's REAL Phase-B-passing attack (B5/B5+B3), not Stage 2's old eroding one. Clean grid split: IEEE14's attack survives all 5 defenses (ASR=1.000 throughout); IEEE39/IEEE118's is suppressed by all 5 (ASR=0.000 throughout, Krum costly). FLAME, FoolsGold, and all 4 model-side detectors (STRIP-proper, Neural Cleanse, activation clustering, spectral signatures) remain NOT implemented. |
| **D — Detector redesign** | D1-v2/D3-v2/D4-v2/D5 + learned fusion beating every component on all 3 grids | **Gate D FAILS (2026-10-25).** Scored all 43 already-trained Phase B/C checkpoints via pure inference against the REAL backdoor -- D1-v2 concentration features wired into a logistic-regression fusion, but it does not beat the best standalone component (D1 or D4) on any grid. D2/D3-v2 reuse already-settled REJECT conclusions (not re-tested); D4-v2/D5 not built (need checkpoints the drivers don't save). 5th independent confirmation of the same negative pattern. |
| **E — Reference-free calibration + certificate** | Self-calibration, distribution-shift certificate, model-level ROC, operating-point selection | **Gate E FAILS, mechanism identified (2026-10-25).** Historical-window self-calibration (inference-only against all 43 real-backdoor checkpoints) never fires POISONED, on any checkpoint, on any grid -- diagnosed precisely: this project's test sets are static i.i.d.-shuffled samples with no temporal before/after structure for the method to key on. Early-checkpoint self-reference and physics-absolute sources not built/not applicable; model-level ROC not built (1 clean model/grid vs. the guide's 30+). The clean-twin-calibrated production certificate remains the only working one. |
| **F — Realism layer** | Topology-aware twin (F1), real N-1 FPR (F2), non-IID clients (F3), measurement noise (F4), 4th grid (F5) | **PILOT ONLY (2026-10-25).** IEEE14 topology-aware twin mechanism built and works (reusing GridTwinPINN/physics_loss unmodified), but fails to generalize to a held-out-entirely topology (R2=-1.27 vs. the >0.97 Gate F bar) at this pilot's scale (2 training topologies, no federated layer). Full F1 (all outages, federated layer, 5 seeds, non-IID, 3 grids) and F2-F5 remain not started -- a multi-order-of-magnitude larger undertaking than the pilot, confirmed CPU-only hardware makes this multi-day-to-multi-week. |
| **G — Adaptive + statistics** | Concentration-aware adaptive attacker, co-evolution, bounds, CIs/DeLong/Holm, ablation | **Not started** (blocked on D/E). Precursor only: Phase 7's adaptive attacker (pre-dates this guide, penalizes raw residual not concentration) and the scar audit's Holm-corrected paired tests (G4-style statistical rigor, but applied to the scar-persistence question, not a detector AUROC comparison). |

## 12-objective acceptance table (guide's own, with current honest status)

| # | Objective | Guide's pass test | Status |
|---|---|---|---|
| 1 | PINN beats RF/SVR | p<0.01 Wilcoxon | **Met** (Phase 1, p<1e-30) -- guide asks to reconfirm on the topology-aware dataset (Phase F), not yet applicable |
| 2 | Federation costs little | R2 gap <0.03, non-IID | **Met under IID** (Phase 3, dR2<=0.02); non-IID not tested (Phase F) |
| 3 | Durable backdoor | lift>0.4, dR2<0.01, KS<0.15 | **Met on all 3 grids.** IEEE39/IEEE118 via B5 soft target alone; IEEE14 via B5+B3 (soft target + norm projection) combined -- plain B5 alone was insufficient there (KS never below 0.356 at any offset). |
| 4 | Fair baseline comparison | 6 defenses + 4 detectors, same models; honest WLS-BDD framing | **Partial** -- 5/6 aggregation defenses tested against each grid's now-real, Gate-B-passing attack (a clean IEEE14-vs-IEEE39/118 split found); FLAME/FoolsGold and 0/4 model-side detectors (STRIP-proper, Neural Cleanse, activation clustering, spectral signatures) not implemented; WLS-BDD framing already corrected (Table 5 in the final report states the 2/3-grid loss plainly) |
| 5 | PhysBDD beats baselines | model-level AUROC, non-overlapping CI, all 3 grids | **Not met** -- a sample-level checkpoint population now exists (43 checkpoints, real backdoor, Phase D) but no model-level population/CI apparatus (needs Phase A2-A4) |
| 6 | Fusion beats components | learned fusion > every detector, held-out seeds | **Not met, now with its strongest evidence base.** Fusion remains hand-set (PFIS-v1); 5 independent screenings (PFIS-v2, scale-aware, v1.5, Stage 3, Phase D against the real backdoor) all found no tested combination beats D1/D3/D4 standalone |
| 7 | Trigger localization | corridor IoU>0.7, all grids incl. IEEE118 | **Not met on IEEE118** -- IEEE14 reaches IoU=1.0; IEEE118's D3/D4 remain weak/anti-correlated (Phase 9) |
| 8 | Usable certificate | POISONED >=80% poisoned models, TRUSTED >=95% clean | **Not met.** Clean-twin-calibrated certificate never reaches POISONED on IEEE39/118 under any tested configuration; v1.5's distribution-shift variant trades this for false alarms; the new reference-free (historical-window) variant never reaches POISONED on ANY grid at all, for an identified structural reason (no temporal test-set structure) |
| 9 | Adaptive robustness | AUROC>0.75 on IEEE118 vs. strongest concentration-aware attacker, or stated failure budget | **Not met, failure budget partially stated** -- Phase 7's (pre-guide) adaptive attacker already drives IEEE118 AUROC to 0.497 (chance); the guide's concentration-aware version (G1) not yet built |
| 10 | Real false-alarm audit | FPR on genuine unseen post-outage states, 3 noise levels, <5% at operating point | **Not met** -- a pilot topology-aware twin now exists (IEEE14) but fails to generalize to unseen topologies (R2=-1.27), so it cannot yet be used for a meaningful FPR audit; full F1 + F2 (the actual audit) remain not started |
| 11 | Scale invariance | dilution curve flat within 0.1 across 14/39/118/300 | **Not met** -- dilution curve (94%/63%/27%) is the opposite of flat; this is the measured problem, not yet the fixed one; IEEE300 not added |
| 12 | Deployability | <5ms/sample on IEEE300, <5MB model | **Partially met on tested grids** -- 0.23-3.0ms/sample, 219KB-1.2MB on IEEE14/39/118 (Phase 6.3); IEEE300 not added |

## What this document is for

A single place to check, honestly, how much of the guide's 12 objectives are actually satisfied versus merely attempted or scoped -- so that if Gate B's final call (after B5) is negative, the negative-result paper this project's own `v2/STEP_BY_STEP_GUIDE.md` Section 12 describes can cite this table directly rather than requiring it to be reconstructed.
