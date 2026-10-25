# PhysBDD v2 Implementation Guide vs. Current Repository State

Cross-reference of `PhysBDD_v2_Implementation_Guide (1) new.md` (2026-09-22, @Hariprasath BR) against what has actually been built and run in this repository as of this entry. `v2/STEP_BY_STEP_GUIDE.md` is the operative execution plan derived from the same guide; this document is the explicit objective-by-objective and phase-by-phase accounting the guide itself asks for ("acceptance gates for all 12 objectives").

## Why this isn't "complete the whole guide in one pass"

The guide states its own dependency chain explicitly: **"Fix the attack before touching the defense. No detector work should start until Phase B's gate passes"** and **"nothing in D, E, or G is meaningful before Gate B passes."** Gate B's pass condition: *"for at least one configuration per grid, final-round test ASR lift exceeds 0.4, clean-subset R2 drops by less than 0.01, and the KS statistic on clean-subset residuals stays below 0.15."*

As of this entry, Gate B has been tested against every lever the guide proposes except one (B5, running now) and **fails on every configuration tried, on every grid**:
- B1 (late-round injection alone): RED (Phase-B Core, 12 runs) -- max lift 0.033.
- B2 (collusion): raises lift (+0.07/+0.21/+0.29 by grid) but destabilizes the model (IEEE118 R2=-7.68, KS=1.0 everywhere).
- B3 (norm projection): restores stability but drives ASR to 0.
- B4 (lambda_bd retune): already folded into B1 -- Phase-B Core's original matrix swept lambda_bd in {10,30,50,100}; none reached Gate B.
- Step 2 probe (LR decoupling / gamma override, the guide's own H1/H2 mechanism questions, tested beyond the original 4 levers): best lift +0.1875, still under GO, and the only setting near it destroys clean utility (dR2=0.895).
- **B5 (soft target): the one lever not yet tried** -- in progress, see below.

Treating "complete the task as per the guide" as "run every phase regardless of this gate" would contradict the guide's own stated logic, not follow it. The guide is explicit that doing so "measures nothing." This document instead tracks faithful adherence to the guide including its gating, which currently means: finish exhausting Phase B (B5), then make the Gate B call, then proceed to C/D/E/F/G only if it passes -- or pivot to the guide's own accepted fallback (a quantified negative result) if it does not.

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
| **A — Foundation** | Seed matrix, manifests, determinism, matrix driver, residual extraction, housekeeping | **Partial.** A1 (seed externalization): `v2/seed_config.py` exists (`PHYSBDD_SEED`/`PHYSBDD_DATA_SEED`), used by Phase-B-repair/probe work. A5 residual extraction: `v2/common/residuals.py`. A2 (manifests), A3 (determinism flags), A4 (matrix+YAML driver), A6 (LICENSE/CITATION.cff/pinned requirements) are each item-level done per `v2/STEP_BY_STEP_GUIDE.md`'s Phase A6 commit (`93b8e09`) but the full A2-A4 apparatus (one script dispatching a YAML matrix with hash-based skip) is not built -- every v2 experiment so far uses its own small, purpose-built driver (`run_phase_b_repair.py`, `run_probe.py`, `run_probe_p3_p4.py`), not a shared one. |
| **B — Threat repair** | Gate B: lift>0.4, dR2<0.01, KS<0.15, at least one config per grid | **In progress, currently failing.** B1 (RED) -> B2/B3/B2_B3 (Gate B fails 9/9) -> Step 2 probe P1/P2 (PARTIAL-leaning-NO-GO, P3/P4 running) -> B5 soft target (running now, this session). |
| **C — Defense baselines** | 6 aggregation defenses + 4 model-side detectors, full grid | **Partial, and run against the WRONG prerequisite per the guide's own ordering** (Stage 2 ran trimmed-mean + Multi-Krum against B1's ASR-eroded attack, before Gate B was known to fail everywhere else too) -- the guide says defenses should be evaluated against a durably-installed backdoor; Stage 2's own result (ASR->0.000 under both defenses) is consistent with "there was barely anything to defend against," not a defense-strength claim. Krum (non-multi), coordinate-median, norm-clip+noise, FLAME, FoolsGold, STRIP-proper, Neural Cleanse, activation clustering, spectral signatures: none implemented. |
| **D — Detector redesign** | D1-v2/D3-v2/D4-v2/D5 + learned fusion beating every component on all 3 grids | **Not started** (blocked on Gate B). Precursor only: Stage 3 tested Gini/participation-ratio + D1/D3 on Phase-B-Core checkpoints -- REJECT (worse than standalone D3 on IEEE39/118). `v2/common/residuals.py` has the corrected concentration-feature formula but it is not wired into any detector or fusion. |
| **E — Reference-free calibration + certificate** | Self-calibration, distribution-shift certificate, model-level ROC, operating-point selection | **Not started** (blocked on Gate B). Precursor only: `experiments/physbdd_v15/certificate_analysis.py`'s KS-distribution-shift certificate (v1.5, pre-dates this guide) is close in spirit to E2 but was calibrated against a clean reference model, not reference-free, and already found the same detection-vs-false-alarm trade-off the guide expects E to resolve. |
| **F — Realism layer** | Topology-aware twin (F1), real N-1 FPR (F2), non-IID clients (F3), measurement noise (F4), 4th grid (F5) | **Not started.** This is the single most expensive phase in the guide (full retrain, all 3 grids) and explicitly a precondition for F2-F4; confirmed CPU-only hardware makes this multi-day-to-multi-week, not the guide's own GPU-based estimate. |
| **G — Adaptive + statistics** | Concentration-aware adaptive attacker, co-evolution, bounds, CIs/DeLong/Holm, ablation | **Not started** (blocked on D/E). Precursor only: Phase 7's adaptive attacker (pre-dates this guide, penalizes raw residual not concentration) and the scar audit's Holm-corrected paired tests (G4-style statistical rigor, but applied to the scar-persistence question, not a detector AUROC comparison). |

## 12-objective acceptance table (guide's own, with current honest status)

| # | Objective | Guide's pass test | Status |
|---|---|---|---|
| 1 | PINN beats RF/SVR | p<0.01 Wilcoxon | **Met** (Phase 1, p<1e-30) -- guide asks to reconfirm on the topology-aware dataset (Phase F), not yet applicable |
| 2 | Federation costs little | R2 gap <0.03, non-IID | **Met under IID** (Phase 3, dR2<=0.02); non-IID not tested (Phase F) |
| 3 | Durable backdoor | lift>0.4, dR2<0.01, KS<0.15 | **Not met.** Every tested lever fails; B5 is the last untried one |
| 4 | Fair baseline comparison | 6 defenses + 4 detectors, same models; honest WLS-BDD framing | **Partial** -- 2/6 aggregation defenses (trimmed-mean, Multi-Krum) tested, against a not-yet-durable attack; 0/4 model-side detectors (STRIP-proper, Neural Cleanse, activation clustering, spectral signatures) implemented; WLS-BDD framing already corrected (Table 5 in the final report states the 2/3-grid loss plainly) |
| 5 | PhysBDD beats baselines | model-level AUROC, non-overlapping CI, all 3 grids | **Not met** -- no model-level population exists yet (needs Phase A2-A4 + Gate B) |
| 6 | Fusion beats components | learned fusion > every detector, held-out seeds | **Not met** -- fusion is still hand-set (PFIS-v1); 4 independent screenings (PFIS-v2, scale-aware, v1.5, Stage 3) all found no tested combination beats D1/D3 standalone |
| 7 | Trigger localization | corridor IoU>0.7, all grids incl. IEEE118 | **Not met on IEEE118** -- IEEE14 reaches IoU=1.0; IEEE118's D3/D4 remain weak/anti-correlated (Phase 9) |
| 8 | Usable certificate | POISONED >=80% poisoned models, TRUSTED >=95% clean | **Not met** -- certificate never reaches POISONED on IEEE39/118 under any tested configuration; v1.5's distribution-shift variant trades this for false alarms |
| 9 | Adaptive robustness | AUROC>0.75 on IEEE118 vs. strongest concentration-aware attacker, or stated failure budget | **Not met, failure budget partially stated** -- Phase 7's (pre-guide) adaptive attacker already drives IEEE118 AUROC to 0.497 (chance); the guide's concentration-aware version (G1) not yet built |
| 10 | Real false-alarm audit | FPR on genuine unseen post-outage states, 3 noise levels, <5% at operating point | **Not met** -- twin is topology-fixed (stated explicitly since Phase 6.1); needs Phase F1 |
| 11 | Scale invariance | dilution curve flat within 0.1 across 14/39/118/300 | **Not met** -- dilution curve (94%/63%/27%) is the opposite of flat; this is the measured problem, not yet the fixed one; IEEE300 not added |
| 12 | Deployability | <5ms/sample on IEEE300, <5MB model | **Partially met on tested grids** -- 0.23-3.0ms/sample, 219KB-1.2MB on IEEE14/39/118 (Phase 6.3); IEEE300 not added |

## What this document is for

A single place to check, honestly, how much of the guide's 12 objectives are actually satisfied versus merely attempted or scoped -- so that if Gate B's final call (after B5) is negative, the negative-result paper this project's own `v2/STEP_BY_STEP_GUIDE.md` Section 12 describes can cite this table directly rather than requiring it to be reconstructed.
