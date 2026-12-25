# PhysBDD v2 — Where We Are and the Road to All 12 Objectives

Status as of 2026-11-14, updated after Stage 1 (`v2/stage1/STAGE1_REPORT.md`). Cross-checked against `PhysBDD_v2_Implementation_Guide (1) new.md` (2026-09-22) and every `v2/phase_*/` report. This supersedes the status sections of `v2/GUIDE_VS_CURRENT_STATE.md` and `v2/STEP_BY_STEP_GUIDE.md`, which stop at the Phase F pilot.

> **Correction from Stage 1.1 (2026-11-14).** The soft-target ASR used in Phase B/C is satisfied by an honest model for offsets <= 0.02 (the clean model scores 1.00 at offsets <= 0.01). Re-applying Gate B against the clean-model baseline withdraws the IEEE14 pass and the Phase C IEEE14 result. Items changed by this are marked below. Full audit: `v2/stage1/STAGE1_REPORT.md` section 1.1.

---

## 1. Scoreboard

### Gates

| Phase | Gate | Verdict | Evaluated on |
|---|---|---|---|
| A Foundation | A | **PASS** | IEEE14 R² reproduced to 6 dp at seed 42; A1/A3/A5/A6 done; A2/A4 built in Stage 2 as population tooling (`v2/stage2/`: manifests with seed, spec hash, git commit, thread count; `run_matrix.py`, `run_queue.py`; bit-exact branching and resume), not as a general YAML driver |
| B Threat repair | B | **PASS on IEEE39 and IEEE118 only** (IEEE14 withdrawn) | B5 soft target at offset 0.03: ASR 0.79 / 0.57 vs clean-model 0.00. IEEE14: the B5+B3 pass sat on offsets where the clean model also scores 1.00; B5 at 0.03 fails stealth (KS 0.47) |
| C Defense baselines | C | **FAILS** (Stage 1b; confirmed with 7/7 defenses in Stage 4: six reduce every attack to 0.000, FoolsGold fails against a single attacker) | Condition 2 (an attack surviving every defense with ASR > 0.3) is not met on any grid: B5 and B5+B3 radius x5 at 0.03 on IEEE14, and B5 on IEEE39/118, are all reduced to ASR 0.000 by all 5 defenses. Soft-target collusion (2 of 5 clients, Stage 1c) beats the f = 1 trimmed mean and Multi-Krum on IEEE14 but not Krum, median, norm clip or f = 2 trimming; still no survivor of every defense. IEEE118 collusion not run. 5/6 defenses (FLAME, FoolsGold missing); 4/4 model-side detectors scored |
| D Detector redesign | D | **FAIL (model level, Stage 3)** | 90-model population, 10 seeds: IEEE14 trivial (1.00), IEEE39 D5 trajectory 0.90, IEEE118 only D3 0.85; detection follows attack strength not success; learned fusion mixed; D4-v2 not built |
| E Calibration + certificate | E | **FAIL (Stage 3)** | clean-population KS certificate works only on IEEE14 (8/8, 1/4 false); IEEE39/118 fail; round-9 early-checkpoint reference saturates; 6 clean dev models too few for q95/q99 |
| F Realism | F | **Not evaluable yet** | F1 twin built on 3 grids (IEEE14 decent, IEEE39/118 weak); F2, F4, F5 not started; F3 only for the twin |
| G Adaptive + statistics | G | **Partial** | G4 done (bootstrap CI, DeLong, Holm), seed variance reported (Stage 2/3), pre-registered blind tests used (Stage 3); G1 adaptive attacker, G2 one retuning per side and G3 linearised bound done on all 3 grids (Stage 5, incl. IEEE118 extension); G5 not done |

### 12 objectives: 3 met, 5 partial, 4 not met (as of 2026-12-18)

| # | Objective | Status | What is missing |
|---|---|---|---|
| 1 | PINN beats RF/SVR | **Met** | reconfirm on topology-aware data (optional) |
| 2 | Federation costs little (non-IID) | **Partial, non-IID now measured (Stage 6.2)** | 6/7 defenses hold the IID verdict (lift stays 0.000) on all 3 grids under Dirichlet 0.5/5 and geographic splits, n=1; ΔR² stays small (mostly ≤ 0.02, Krum up to 0.07 on IEEE39/dirichlet0.5); FoolsGold's pre-existing IID failure is not made systematically worse, but one run (IEEE118, FoolsGold, dirichlet0.5) diverged outright (R²=-2.69) -- a new non-IID-specific instability, not reproduced across seeds |
| 3 | Durable backdoor | **Partial: met on IEEE39 and IEEE118, now across 10 seeds (Stage 2)** | IEEE14: no effective-and-stealthy configuration (28 runs, Stage 1b; 20/20 population runs visible); IEEE118 margin thin (lift 0.43-0.64); backdoors reach only ~34-47% of the requested shift |
| 4 | Fair baseline comparison | **Partial, nearly met** | Stage 4: 7/7 aggregation defenses run on all 3 grids (n = 1 each) and classical WLS-BDD re-run against the twins (C4 done); 4 model-side detectors scored on the population (Stage 3). Missing: defenses across seeds |
| 5 | PhysBDD beats baselines (model-level, CI) | **Not met (strengthened, Stage 4)** | Stage 3: beats Neural Cleanse on IEEE14/39 (Holm p <= 0.001; IEEE39 D5 +0.61), loses on IEEE118 (D1 0.51 vs NC 0.94); activation baselines separate IEEE39/118 inverted (post hoc) |
| 6 | Fusion beats components | **Not met** | sample level: loses on all grids. Model level (Stage 3, held out): wins on IEEE118 (1.00 vs D3 0.88), loses on IEEE39 (0.75 vs D5 1.00), ties on IEEE14; n = 12 per grid |
| 7 | Localization IoU > 0.7 incl. IEEE118 | **Partial; met blind on IEEE14/39 (flagged bus = target 38/38); IEEE118 blind: target named 19/20 but 6/10 clean false positives (v3 criterion not met)** | Stage 3 (60 attacked models): D3 top-5 contains the target bus in 59/60, 0/30 clean, but never rank 1 on IEEE39/118 (single-bus IoU 0.2); Neural Cleanse rank 1 in 20/20 IEEE118 models, 4-18 on IEEE39 |
| 8 | Usable certificate | **Not met** | with a clean population (Stage 3): works only where the attack is visible (IEEE14); IEEE39/118 fail; needs far more than 6 clean reference models |
| 9 | Adaptive robustness (IEEE118 > 0.75) | **Partial, all 3 grids and all 3 rounds tested** | IEEE39: 3 rounds, novel-bus evaded 42/43, WLS-BDD 0/43; IEEE118: rounds 1-2, novel-bus evaded 20/32, WLS-BDD 0/32 (round 3 stopped at development, no valid configuration); IEEE14: nothing evades (visible attack). Across all grids, all rounds, held-out valid runs: WLS-BDD evaded 0/75; derived bound (both grids checked) says it is not provably robust |
| 10 | Real N-1 false-alarm audit | **Met, as a deployment-risk measurement (Stage 6.3)** | false-alarm rate jumps from ~0.05-0.14 to 0.59-1.00 on genuine post-outage states, all 3 grids; not fixable by recalibration (gap is topology-blindness, not threshold slack); F4 noise measured separately: fixed-threshold false alarms 2x budget at 1% noise, 4-6x at 2% |
| 11 | Scale invariance (dilution flat ≤ 0.1, 4 grids) | **Not met, measured** | concentration features dilute like top-5 share (effect size 1.2-1.5 -> 0.07-0.35); IEEE300 dataset + twin now exist (Stage 6.4) but the twin itself is badly undertrained (R²=0.533, V_mag R²=0.156) -- the 4th dilution-curve point needs a full new backdoor-attack design on IEEE300, not attempted, and not worth attempting until the twin is retuned |
| 12 | Deployability (< 5 ms, < 5 MB on IEEE300) | **Met** | 14/39/118: 0.23-3.0 ms, ≤ 1.2 MB; IEEE300 (Stage 6.4): 0.097 ms/sample, 4.3 MB weights file -- both under budget despite the twin's poor fit (R²=0.533), since latency/size do not depend on prediction accuracy |

### The six pre-code decisions

| # | Decision | Status |
|---|---|---|
| 1 | Evaluate at model level (≥ 30 clean + 30 poisoned models/grid) | **Population built (Stage 2): 10 clean + 20 poisoned per grid, 90 models, paired by seed.** Below the guide's 30 + 30; scoring (Stage 3) not done yet. Unblocks objectives 5, 6, 8 and seed variance |
| 2 | Abandon the clean reference twin | Tried (historical window), failed for a diagnosed reason; early-checkpoint source never built |
| 3 | Scale-free aggregation | Measured (Stage 1.3): the features are not scale-free in practice; the signal decays with grid size |
| 4 | Fix the attack first | **Done for IEEE39/118 only**; IEEE14 has no valid attack (Stage 1.1) |
| 5 | Learn the fusion | Done at sample level (loses) and at model level with held-out seeds (Stage 3: mixed) |
| 6 | Keep every negative result | **Done throughout** |

---

## 2. Novel findings checklist

Tags: **[Core]** headline-worthy, **[Support]** strong supporting evidence, **[Method]** methodological contribution or pitfall worth reporting.

- [x] **[Core] Physics consistency of the backdoor target controls its durability.** A physics-inconsistent target (forced 1.00 p.u.) erodes to ~0 final ASR on every grid regardless of late injection, collusion, projection, LR decoupling or γ (B1–B3, probe P1–P4). Offsetting the target by 0.03 p.u. from the true value makes it durable on IEEE39/118 (ASR 0.79 / 0.57 against 0.00 for the clean model). **Reinterpreted by Stage 1b: not a causal finding.** The model reaches a roughly constant 35-53% of any requested shift, for soft offsets and for the hard target alike (hard, lambda 100: 0.53 / 0.43 / 0.34), so the hard/soft ASR gap is the fixed 0.02 tolerance window (success iff requested shift < 0.02 / (1 - fraction) = 0.037 / 0.036 / 0.031). Earlier narrowing by Stage 1.1: offsets <= 0.02 carry no information (the clean model scores 1.00 / 0.4-0.5 there), so the earlier "plateau 0.01-0.03" is not a result; the valid points are 0.03 (installs and survives), 0.05-0.08 (collapses) and the hard target at 0.057-0.090 (erodes). A threshold between 0.03 and 0.05 p.u. is consistent but not yet resolved. Figure: `reports/v2_stage1/erosion_vs_inconsistency.png`.
- [x] **[Core] A durable backdoor that the original detector misses (IEEE39/118).** At the valid Gate-B configurations PFIS-v1 returns TRUSTED on both grids. The IEEE14 SUSPICIOUS call was for the withdrawn configuration.
- [~] **[WITHDRAWN] Grid-dependent aggregation robustness.** The IEEE14 half ("survives all 5 aggregators at ASR = 1.000") is the clean model's own score at offset 0.01 (Stage 1.1). What stands: on IEEE39/118 all 5 aggregators fully suppress the valid B5 attack, and Krum is the costly outlier (ΔR² 0.013, KS 0.368 on IEEE118).
- [x] **[Core] Adversarial scar: residual persistence without behavioral persistence.** After the backdoor behaviorally erodes, paired sign tests still find residual shifts in 12/12 triggered and 10/12 non-triggered configurations, grid-ordered (IEEE14 ≫ 39 > 118). A POISONED verdict therefore does not prove a working backdoor.
- [x] **[Core] Residual dilution with grid size.** Fixed top-5-bus aggregation captures 94% / 63% / 27% of triggered residual mass on IEEE14/39/118 — the mechanism behind IEEE118's weak detection.
- [x] **[Support] Fusion never beats the best standalone detector** — 5 independent confirmations (PFIS-v2, scale-aware, v1.5, Stage 3, Phase D), now with statistics: tied on IEEE14 (p = 0.727), significantly worse on IEEE39 (Holm p = 0.0026), not distinguishable on IEEE118 after correction (0.044 → 0.217).
- [x] **[Support] Detection vs. N-1 false-alarm trade-off is not fixable by recalibration** — rediscovered through three independent mechanisms (PFIS-v2 threshold sweep, scale-aware branch, KS certificate).
- [x] **[Support] Reference-free historical-window calibration is structurally blind on i.i.d.-shuffled evaluation data** — flag rate ≤ 0.087 on all 43 checkpoints regardless of ASR; needs a time-ordered operating record.
- [x] **[Support] Topology diversity, not just architecture, drives unseen-topology generalization.** IEEE14 twin: 2 → 13 training topologies moves unseen R² from −1.27 to +0.58.
- [x] **[Support] Federation penalizes topology generalization, and non-IID-by-topology partly fixes it.** Budget-matched FedAvg: unseen R² 0.026 vs centralized 0.578; topology-stratified clients raise it to 0.160 at a within-topology cost (0.894 → 0.752).
- [x] **[Support] Adaptive attacker effect is grid-dependent** (Phase 7): backfires on IEEE14 (AUROC rises 0.857 → 0.906), defeats detection on IEEE118 (0.646 → 0.497).
- [x] **[Support] D4 is anti-correlated with triggers on IEEE118** (AUROC 0.435, two datasets). Cause still unexplained.
- [x] **[Method] "N-1 converged" ≠ "topology-preserving".** 7/175 IEEE118 single-line outages island a bus while pandapower still reports convergence, silently shrinking the admittance matrix. Any topology-aware twin must check bus preservation, not convergence.
- [x] **[Method] A hit-rate metric needs an honest-model baseline.** With a tolerance wider than the effect size, a clean model scores 100%; the guide's B6 (honest-baseline subtraction) was not applied to the soft target, and two headline results rested on it. Caught by evaluating the clean model on the same metric (Stage 1.1). Report lift over the clean model and a strict hit rate in every future run.
- [x] **[Core] The concentration features do not transfer across grid size.** Triggered-vs-non-triggered effect size falls from 1.2-1.5 on IEEE14 to 0.07-0.35 on IEEE39/118 for c_ent, c_part, gini and top-5 share alike; adding them to the fusion lowers IEEE39 AUROC (0.600 -> 0.543). Refutes the guide's main technical claim on 3 grids (Stage 1.3, 1.5).
- [x] **[Support] Most apparent detector performance is the trigger region, not the backdoor.** On IEEE14, activation clustering reaches 0.861 on the clean model (0.945 on the backdoor), and D4 is model-independent at 0.891. D1/D3 are the only detectors with positive lift on every grid (+0.08 to +0.26). Always report the clean-model control (Stage 1.2).
- [x] **[Support] Measurement noise breaks the fixed threshold before it breaks detection.** D1 false-alarm rate on clean models goes 3-5% -> 7-10% at 1% noise -> 22-33% at 2%; D1 AUROC on the backdoor drops 0.05-0.09 over the same range; c_part falls to chance (Stage 1.4).
- [x] **[Core] Stealth and effectiveness trade off on IEEE14.** Projection radius sweep at offset 0.03: KS rises 0.05 -> 0.15 -> 0.26 -> 0.38 -> 0.51 as the radius grows from x2 to x5 while ASR stays 0.00 until x4.5 (0.38) and x4.75 (0.97); no run has ASR > 0.4 and KS < 0.15 (Stage 1b).
- [x] **[Core] Collusion (2 of 5) beats f = 1 trimmed mean and Multi-Krum on IEEE14 but no attack survives every defense.** IEEE14: trimmed mean ASR 0.87-1.00, Multi-Krum 1.00 (the colluding updates are close and get selected); Krum, coordinate median, norm clipping and f = 2 trimming give 0.00. IEEE39: no defense leaves ASR above 0.21; undefended it destroys the model (dR2 0.985). Surviving attacks are visible (KS 0.67-1.00) (Stage 1c).
- [x] **[Method] The certificate threshold is self-calibrated with ground-truth labels.** `tau_pfis` = 95th percentile of the audited model's own PFIS on samples the trigger mask marks non-triggered (`physbdd/pfis.py` line 90, `run_late_attack.py` line 470): flagged rate is about 5% by construction, and diverged models read TRUSTED (`ieee39_b2` dR2 1.03, `ieee118_b2` dR2 8.6, `ieee39c2b5_fedavg` dR2 0.985). Certificate statuses in Phase B/C/Stage 1b runs, including the "TRUSTED = a clean miss" statements above, are not independent detection evidence; re-evaluated with a clean-model-calibrated reference in Stage 1d (below).
- [x] **[Method] With a fixed clean-model reference the certificate no longer passes destroyed models, but it measures model-wide shift, not the backdoor.** Destroyed 4/4 TRUSTED deployed vs 0/4 reference; IEEE14 B5 flagged rate rises 0.09 -> 0.71 with offset; the one effective IEEE39 attack reads SUSPICIOUS at 0.080 (on the 0.08 line); IEEE118 flat, POISONED unreachable. The clean model reads non-TRUSTED in 10-18% of random splits (SD 0.02 vs the 0.08 cut). One clean model cannot set the threshold (Stage 1d).
- [x] **[Core] Every tested aggregation defense removes every valid single-client soft-target attack.** ASR 0.000 under trimmed mean, Multi-Krum, Krum, coordinate median and norm clip + noise on all three grids; Krum and Multi-Krum exclude the malicious update in the attack window (Stage 1b).
- [ ] **[Lead, n = 1] Neural Cleanse localises the IEEE118 backdoor target bus** at rank 1 of 118 (clean model rank 28, defended models >= 24) where D4 is inverted. Needs multiple seeds (Stage 1.2).
- [x] **[Method] Cross-check-driven bug discovery.** DeLong midrank bug caught because the bootstrap disagreed on the point estimate, now guarded by an assert against `sklearn.roc_auc_score`; scar audit went through 7 statistical revisions before acceptance.

Open questions that could become findings: why D4 inverts on IEEE118; why the IEEE39 twin's within-topology R² stays below its unseen R² even at 9000 epochs. **Resolved (Stage 6.1 capacity follow-up, 2026-12-20):** IEEE118's F1 twin weakness is neither a compute nor a raw-capacity ceiling -- width 224->512 and depth 5->8 leave R² unchanged at -0.006, so the bottleneck is the learned function's failure to generalize across branch-status patterns, not parameter count.

---

## 3. Roadmap from here

Ordered by unblocking power and cost. Every item names its objective, where it runs, and its done-when test. Keep the existing conventions: new work under `v2/`, one report per item, protected files untouched.

### Stage 0 — Housekeeping (½ day, CPU)

| Item | Done when |
|---|---|
| 0.1 Sync stale docs: `SESSION_HANDOVER.md`, `NEXT_PHASE.md`, `CHANGELOG.md`, `GUIDE_VS_CURRENT_STATE.md`, `STEP_BY_STEP_GUIDE.md` Steps 8–9 | all reference `82b74bd`, the F1 three-grid results, and G4 |
| 0.2 Fix stale docstring in `kaggle_dual_gpu_expanded.py` (still says 9000/3000; code runs 30000/20000) | docstring matches `EPOCHS` |

### Stage 1 — Cheap wins on existing checkpoints: DONE (2026-11-14)

Results in `v2/stage1/STAGE1_REPORT.md`; code in `v2/stage1/`; outputs in `reports/v2_stage1/`. All five items completed, inference only.

| Item | Result |
|---|---|
| 1.1 Erosion figure | Drawn, and the honest-baseline audit it required **withdrew Gate B on IEEE14 and the Phase C IEEE14 result** |
| 1.2 Model-side detectors | 4/4 scored; none beats D1/D3; STRIP at chance; activation clustering's IEEE14 score is mostly region; Neural Cleanse localises IEEE118 (n = 1 lead) |
| 1.3 Dilution curve | Features dilute like top-5 share: objective 11 not met |
| 1.4 Noise | 2x false-alarm budget at 1% noise, 4-6x at 2%; AUROC down 0.05-0.09 |
| 1.5 Ablation | Concentration features add nothing; hurt on IEEE39 |

### Stage 1b — Repair the attack record: DONE except the IEEE118 offset runs (2026-11-14/15; `v2/stage1/STAGE1B_REPORT.md`)

**Stage 1d (2026-11-15, `v2/stage1/STAGE1D_REPORT.md`):** certificate re-scored on 103 checkpoints with a fixed clean-model reference (tau_pfis and the D3 normaliser from the clean Phase 3 model, no trigger labels, held-out 50% split; decision rule unchanged). Destroyed models: deployed 4/4 TRUSTED, reference 0/4 (flagged rate 1.00). IEEE14 B5 flagged rate now rises with offset (0.09 at <=0.01 to 0.71 at 0.08; AUROC effective vs ineffective 0.95, inflated by wrecked collusion models). The one effective IEEE39 attack reads SUSPICIOUS at 0.080, on the 0.08 line; IEEE118 stays flat and POISONED is unreachable (D4 incoherent). The signal is model-wide shift, not backdoor effectiveness, and the clean model itself reads non-TRUSTED in 10-18% of random splits (flagged-rate SD 0.021-0.023 vs the 0.08 cut), so one clean model cannot set the threshold; needs a clean population (Stage 2).

**Stage 1c (2026-11-14/15, `v2/stage1/STAGE1B_REPORT.md`):** soft-target collusion (clients 0 and 1, offset 0.03). On IEEE14 two colluders defeat the f = 1 trimmed mean (ASR 0.87-1.00) and Multi-Krum (1.00) but not Krum, coordinate median, norm clipping or an f = 2 trimmed mean (all 0.00); on IEEE39 no defense leaves ASR above 0.21. No attack survives every defense, so Gate C still fails; where the attack survives it is visible (KS 0.67-1.00) and costly. Separately: the PFIS threshold `tau_pfis` is the 95th percentile of the audited model's own non-triggered PFIS (label-using, self-calibrated; `physbdd/pfis.py` line 90), so certificate statuses in Phase B/C/Stage 1b runs are not independent detection evidence and even destroyed models read TRUSTED (pre-existing; not yet re-evaluated against Phase 5-9).

**Stage 1b (2026-11-14, `v2/stage1/STAGE1B_REPORT.md`):** IEEE14 has no effective-and-stealthy attack in the B5/B5+B3 family (28 runs, offsets 0.025-0.08, projection radius x1-x5: ASR > 0.4 only with KS >= 0.46, KS < 0.15 only with ASR 0). Re-running Phase C on IEEE14 with the two effective attacks (B5 alone, B5+B3 radius x5, offset 0.03) gives ASR 0.000 under all five defenses, so no valid attack survives any defense on any grid and **Gate C fails**. The erosion curve is largely tolerance arithmetic: the model reaches a roughly constant 35-53% of any requested shift (hard or soft target), and the fixed 0.02 tolerance decides success.

Original plan, kept for reference:

Stage 2 trains the poisoned population at each grid's "Gate-B configuration", so the IEEE14 configuration must be re-established first.

| Item | What to run | Done when |
|---|---|---|
| 1b.1 Valid IEEE14 attack search | B5 and B5+B3 at offsets 0.025 / 0.03 / 0.035 / 0.04 / 0.05, a few projection radii (k = 1, 2, 5) | a configuration with lift over the clean model > 0.4, ΔR² < 0.01, KS < 0.15, strict hit rate reported; or a documented finding that IEEE14 has none |
| 1b.2 Fine offset curve | offsets 0.025, 0.035, 0.04, 0.045 on IEEE39/118 | the erosion figure becomes a curve with a located threshold |
| 1b.3 Metric hardening | add `lift_vs_honest` and the strict hit rate to `run_b5_soft_target.py` / `run_phase_c.py` outputs (additive) | no future run reports an ASR without its clean-model baseline |
| 1b.4 Re-run Phase C on IEEE14 | with the 1b.1 configuration | Gate C condition 2 decided on valid evidence |

### Stage 2 — The model population (≈ 1–2 weeks, local CPU overnight or Kaggle) — the critical path

**Detailed design (2026-11-15, not yet approved or built): `v2/stage2/STAGE2_DESIGN.md`** — paired clean/poisoned runs per seed with poisoned runs branched from a round-79 clean snapshot (gated on a byte-identical equivalence test), outcome-defined classes (effective / attempted / destroyed), seeds 1–6 development and 7–10 held out, about 13 CPU-hours (about 24 without branching). The table below is the original plan.

**Stage 5 round 3, quiet attack (2026-12-03, prereg `00bd85e`):** weaker boost / 60-round window / multi-bus pattern on IEEE39. Boost 0.4 kills the attack (and is still flagged); boost 0.6 (+/- pattern) held-out: 14/14 valid, lift 0.52-0.67, KS 0.04-0.08, evades the novel-bus rule and D1 14/14, but WLS-BDD mean and J90 0/14 (closest 1.34x threshold). All three rounds, IEEE39 held-out: novel-bus evaded 42/43, WLS-BDD 0/43 (Wilson 0-0.08).

**Stage 5 round 2 (2026-12-03, prereg `619f7e1`, `v2/stage5/STAGE5_REPORT.md`):** G3 derived bound: the forced chi-square cost of the soft backdoor is >= 0.5-1.0 on the model mean against a headroom of 7.1, so WLS-BDD is not provably robust (trained attacks add about 10: mostly collateral voltage error). G2: attacker retuned to optimise the chi-square statistic (IEEE39) does not beat the WLS mean (0 of valid held-out runs evade; strong terms destroy the attack); the 90th-percentile defender also holds. Pooled over both rounds on IEEE39 held-out: novel-bus rule evaded 28/29, WLS-BDD mean 0/29 (Wilson 0.00-0.12), none evades all.

**Stage 5 first round (2026-12-02, `v2/stage5/STAGE5_REPORT.md`, prereg `704e3ec`):** adaptive B5 attacker with 4 evasion terms (residual, concentration, target-bus share, voltage fidelity), 14 configurations, 127 runs; dev seeds 1-3, held-out seeds 4-10 (IEEE14, IEEE39). IEEE39 held-out: the novel-bus rule is evaded in 20/21 valid runs (Wilson 0.77-0.99) at a cost of 7-22 points of lift and KS rising to 0.127-0.148 (edge of the 0.15 line); classical WLS-BDD is evaded in 0/21 (0.00-0.15) and no run evades all three detectors; strongest joint setting destroys the attack (lift 0). IEEE14: nothing evades. IEEE118 not run; G2 co-evolution and a derived G3 bound not done.

**Stage 4 COMPLETE (2026-12-01, `v2/stage4/STAGE4_REPORT.md`):** 7 aggregation defenses x 3 grids (n = 1 each). FLAME removes the attack on all grids (attacker dropped 15-17/20 attack rounds) but its accuracy cost grows with grid size (dR2 -0.001 / 0.013 / 0.045); two FLAME bugs fixed on the way (HDBSCAN symmetry; same noise every round, which had inflated its cost ~4x on IEEE39). FoolsGold fails against a single attacker on every grid (ASR 1.00 / 0.79 / 0.52; stealthy on IEEE39/118). Gate C still fails. Classical WLS-BDD with the twin's voltages as pseudo-measurements: per-sample alarm almost never fires (<= 3.7% on random samples), but the per-model mean chi-square separates attacked from clean twins perfectly on all 3 grids (AUROC 1.00), beating PhysBDD on IEEE118 -- a strong cheap baseline. run_phase_c.py now resumes bit-exactly. Objective 5: classical WLS-BDD aggregated per model reaches AUROC 1.00 on all grids, so PhysBDD is beaten by Neural Cleanse and by WLS-BDD on IEEE118.

**Novel-bus v3 on IEEE118 + Stage 4 interim (2026-11-30):** IEEE118 blind test (prereg `2b707d6`, 30 fresh models, seeds 11-20): 20/20 attacked flagged, target named 19/20, but 6/10 clean flagged (bus 115 enters the clean top-5 in 6 new seeds, never in the 10 reference seeds; Fisher p ~ 0.01; cause not found, untested: IEEE118 resume exactness) -> criterion NOT met; the detector is blind-confirmed on IEEE14/39 only. Stage 4 (`v2/stage4/STAGE4_REPORT.md`): FLAME removes the attack on IEEE14/39 (attacker dropped 19/20 rounds) but costs IEEE39 dR2 0.050 (vs <= 0.008 for the other defenses); FoolsGold gives no protection against the single attacker (IEEE14 ASR 1.00 visible; IEEE39 ASR 0.79 stealthy, KS 0.144). Gate C still fails. IEEE118 FLAME/FoolsGold running. Population now 210 models.

**Novel-bus detector v2, blind (2026-11-28, prereg `de6298a`, `v2/stage3/STAGE3_REPORT.md`):** clean reference from 15 clean models per grid; blind test on 60 fresh models (seeds 16-25, IEEE14 + IEEE39). IEEE14: 20/20 attacked flagged, 0/10 clean; IEEE39: 18/20 flagged, 0/10 clean; flagged bus = true target 38/38. Pre-registered criterion (detection >= 0.8, FP <= 0.1) met on both grids. The v1 false positives came from an undersized reference (IEEE39 clean top-5 vocabulary saturates at 9 buses from 9 models on). The 2 misses are IEEE39 effective-and-stealthy models (14/16 of that class flagged). IEEE118 untested blind. Population now 180 models.

**Stage 3 pre-registered novel-bus test (2026-11-28, `v2/stage3/STAGE3_REPORT.md`, prereg `9d20807`):** flag a model if its D3 top-5 contains a bus outside the top-5 sets of 6 clean dev models. Blind test on 30 fresh models (seeds 11-15, IEEE14 + IEEE39): 19/20 attacked flagged, 1/10 clean flagged, and the flagged bus is the true target in 19/19. Criterion (detection >= 0.8, <= 1 false positive) met on both grids, IEEE39 at the limit; IEEE39 false positives 3/4 on semi-blind seeds 7-10, 4/9 over seeds 7-15 -> partially confirmed. IEEE118 blind seeds not run (semi-blind 8/8, 1/4 false). First PhysBDD result to survive a blind test; mainly a localization result.

**Stage 3 baselines (2026-11-28, `v2/stage3/STAGE3_REPORT.md`):** model-side baselines scored on the 90 models. Pre-specified D1 vs Neural Cleanse (DeLong, Holm): PhysBDD wins on IEEE14 (1.00 vs 0.22) and IEEE39 (0.78 vs 0.29), loses on IEEE118 (0.51 vs 0.94), all p_holm <= 0.001. Best vs best: IEEE39 D5 0.90 vs 0.29 (+0.61, CI 0.37-0.81); IEEE118 D3 0.85 vs NC 0.94 (n.s.); IEEE14 tie. Activation clustering / spectral / STRIP separate attacked models almost perfectly on IEEE39/118 but inverted (post hoc). STRIP is the only score tracking attack success (effective vs attempted 0.80-0.81). Localization: D3 top-5 contains the target bus in 59/60 attacked models and 0/30 clean; Neural Cleanse ranks it 1st of 118 in 20/20 IEEE118 attacked models but 4th-18th on IEEE39. Objective 5 not met; objective 7 partial.

**Stage 3 first pass (2026-11-28, `v2/stage3/STAGE3_REPORT.md`):** model-level scoring of the 90-model population (inference only, run locally; seeds 1-6 development, 7-10 held out). Any attack vs clean: IEEE14 every residual score AUROC 1.00 (attacks visible); IEEE39 best is the training-trajectory score D5 (residual change round 79->99) 0.90 (CI 0.75-1.00, held out 1.00); IEEE118 only the bus-localized D3 works, 0.85 (0.68-0.97, held out 0.88), whole-model scores at chance. Detectors track attack strength, not success (effective vs attempted AUROC mostly < 0.5). Concentration features invert; E1 round-9 self-reference saturates (uninformative). Learned fusion held out: 1.00 / 0.75 / 1.00 (pooled 0.90), loses to D5 on IEEE39. Certificate with 6 clean dev models: IEEE14 8/8 POISONED with 1/4 clean false; IEEE39/118 fail. Objectives 6 and 8 not met; 5 still undecided (model-side baselines not scored on the population).

**Stage 2 COMPLETE (2026-11-27, `v2/stage2/STAGE2_POPULATION_REPORT.md`):** 90 jobs (3 grids x 10 seeds x clean / A / B), all success. IEEE14: A and B 10/10 effective_visible (KS ~0.50). IEEE39: B5 0.03 10/10 effective_stealthy (lift 0.75-0.92, KS ~0.09); B5 0.04 2/10 effective, 8 attempted. IEEE118: B5 0.03 10/10 effective_stealthy with a thin margin (lift 0.43-0.64, three seeds at 0.429 = one hit from the line; KS 0.035-0.083); B5 0.04 10/10 attempted (lift <= 0.21). Paired clean ASR 0.00 everywhere; clean R2 SD 0.0005 / 0.0011 / 0.0020. Seeds 1-6 development, 7-10 held out for Stage 3.

**Stage 2.3 IEEE118, interim seeds 1-7 (2026-11-27, `v2/stage2/STAGE2_POPULATION_REPORT.md`):** 21 of 30 jobs done, all success. B5 0.03: 7/7 effective_stealthy but with a thin margin (lift 0.43-0.64 vs the 0.4 line, two seeds at 0.429 = one hit from the line; KS 0.045-0.083); B5 0.04: 7/7 attempted (lift 0.10-0.21). Paired clean ASR 0.00; clean R2 0.968 (SD 0.002); attained shift about 0.34. Seeds 8-10 still running. Laptop sleep / session ends killed the shards several times; `run_population_job.py` now resumes bit-exactly from `resume.pt` saved every 10 rounds (verified on IEEE14).

**Stage 2.1-2.2 IEEE14 and IEEE39 populations (2026-11-19, `v2/stage2/STAGE2_POPULATION_REPORT.md`):** 60 jobs (10 seeds x clean/A/B on each grid), all success. IEEE14: both variants 10/10 effective_visible (KS 0.38-0.59). IEEE39: B5 0.03 10/10 effective_stealthy (lift 0.75-0.92, KS 0.06-0.10, dR2 ~ 0) = first multi-seed support for Gate B on IEEE39; B5 0.04 gives 2/10 effective + 8 attempted (lift 0.25-0.56). Paired clean ASR 0.00 throughout; clean R2 SD 0.0005 / 0.0011. The IEEE39 branch-equivalence test first FAILED at 6 threads vs the clean run's 3 (max abs diff 1.37) and passed bit-for-bit at 3 threads: branching is exact only with the same thread count; manifests now record `torch_threads` and branch jobs refuse a mismatch. IEEE118 population not run. Also: IEEE118 B5 offsets 0.04 / 0.05 finished (ASR 0.119 / 0.024, attempted; Stage 1b addendum filled).

**Stage 2.0 IEEE14 pilot (2026-11-15, `v2/stage2/STAGE2_PILOT_REPORT.md`):** population tooling built under `v2/stage2/` (`run_population_job.py`, `run_matrix.py`, `summarize_population.py`, `test_branch_equivalence.py`). Branching a poisoned run from the same seed's clean round-79 state (with RNG state) is bit-identical to a full run (max abs diff 0.0, same SHA-256), so it is adopted; a second matrix invocation is a no-op. Seeds 1-3 on IEEE14: 6/6 poisoned runs effective_visible (variant A B5 0.025: lift 0.98-1.00, KS 0.38-0.52; variant B B5+B3 x5 0.03: lift 0.77-0.89, KS 0.43-0.50), paired clean ASR 0.00, clean R2 sd 0.0007. Clean run about 175 s, branched poisoned run 21-51 s. n = 3 only; no IEEE39/118 runs yet; IEEE14 seeds 4-10 pending.

This is guide decision 1 and the gate for objectives 5, 6, 8 and seed variance. It also unlocks D4-v2, D5 and the early-checkpoint calibration source, which all need per-round snapshots that current drivers do not save.

| Item | What to build | Done when |
|---|---|---|
| 2.1 Finish A2/A4 | `v2/run_matrix.py` + `run_manifest.json` per run (grid, seed, attack hash, git commit, torch version, wall time); skip-if-manifest-matches; **save global checkpoints every 10 rounds** | second invocation of a job is a no-op; snapshots present |
| 2.2 Kaggle packaging | one self-contained notebook entry per job batch (same pattern as `kaggle_dual_gpu_expanded.py`), writing manifests + checkpoints to `/kaggle/working` | a batch round-trips from Kaggle into `reports/v2_population/` |
| 2.3 Clean population | 10 seeds × 3 grids FedAvg (start here; scale to 30 only if CIs are too wide) | 30 clean models with manifests |
| 2.4 Poisoned population | 10 seeds × 3 grids at each grid's validated Gate-B config (B5 at 0.03 for 39/118; IEEE14 from 1b.1), plus 1–2 weaker variants for ROC spread | 30+ poisoned models with recorded ASR |

Budget, from recorded CPU timings (FedAvg 237 / 932 / 1733 s, attack 64 / 1264 / 2096 s per run on IEEE14/39/118): 10 clean + 10 poisoned seeds per grid is 60 runs ≈ 18 CPU-hours, ~25 with the weaker variants. That fits a few overnight local CPU runs, so Kaggle is a speed-up here, not a requirement. Expect only a modest GPU speed-up anyway (small MLPs, sequential client simulation). Run IEEE14 first, IEEE118 last.

**Decision to make before 2.3:** the guide recommends building the population on the topology-aware twin (F1) to avoid a later retrain. Given the F1 twin is weak on IEEE39/118, recommended: build the population on the **existing fixed-topology twin** and keep Phase F as a separate realism study. Revisit only if the pending Kaggle F1 run lifts IEEE39/118 unseen R² above ~0.9.

### Stage 3 — Re-run D, E and G4 at model level (≈ 1–2 weeks, CPU inference)

| Item | Objective | What to build | Done when |
|---|---|---|---|
| 3.1 D4-v2 model-differential | 5, 7 | residual gap between audited model and its own round-10 snapshot, scale sweep 0.6–2.0 in 20 steps, candidate set from connected-subgraph score; if it still inverts on IEEE118, demote to localization-only | AUROC + IoU per grid |
| 3.2 D5 round-trajectory signature | 5, 6 | max round-over-round change in residual concentration over the last 30 rounds | model-level AUROC per grid |
| 3.3 D6 learned fusion, model level | 6 | L1-logistic and gradient-boosted stacking, nested CV, train seeds 1–6 / test seeds 7–10 | Gate D re-evaluated; report learned coefficients either way |
| 3.4 E1 early-checkpoint self-reference | 8 | calibrate on the round-10 snapshot; report AUROC cost vs the clean-twin oracle | three-source comparison table |
| 3.5 E2 KS certificate calibrated on the clean population | 8 | thresholds = 95th / 99th percentile of clean-model KS; POISONED needs a coherent D3 subgraph | Gate E re-evaluated |
| 3.6 E3/E4 model-level ROC + operating point | 5, 8 | ≤ 1 false POISONED per 100 clean, ≤ 5% flags on high-load legitimate samples | headline model-level ROC with bootstrap CIs |
| 3.7 G4 completion | all | seed mean ± SD for every ASR, R², AUROC; mark sub-1-SD claims inconclusive | every table carries intervals |

### Stage 4 — Complete the defense breadth (≈ 3–4 days, CPU or Kaggle)

| Item | Objective | Note | Done when |
|---|---|---|---|
| 4.1 FLAME | 4 | no new dependency needed: `sklearn.cluster.HDBSCAN` (sklearn 1.9 installed) on cosine similarity, then clip + noise | 3 grids × Gate-B attack |
| 4.2 FoolsGold | 4 | needs cross-round update-history state in the aggregator wrapper | 3 grids × Gate-B attack |
| 4.3 C3 full table | 4 | defense × attack × grid, final ASR and clean R², on population seeds where affordable | one table |
| 4.4 C4 WLS-BDD rerun | 4 | rerun on Phase B models, state the result as it comes out | sentence + numbers in the report |

### Stage 5 — Adaptive attacker and co-evolution (≈ 1–2 weeks, Kaggle GPU)

| Item | Objective | What to build | Done when |
|---|---|---|---|
| 5.1 G1 concentration-aware attacker | 9 | L = L_clean + λ_bd L_target + μ₁‖r‖² + μ₂ c_part(r) + μ₃ σ_max(J); sweep each μ ∈ {0, 0.01, 0.1, 1} alone, then joint | IEEE118 AUROC vs strongest attacker, or quantified failure budget |
| 5.2 G2 two co-evolution rounds | 9 | retune fusion against G1, then retune attacker against that fusion | two-round table |
| 5.3 G3 bound | 9 | if suppressing concentration kills ASR, derive the minimum concentration needed for ASR > threshold from the power-flow sensitivity matrix | stated bound, even if empirical |

**Stage 5 IEEE118 extension, round 1 -- COMPLETE (2026-12-03/05, prereg `067f9f3`):** round-1 protocol (14 configs, dev seeds 1-3, held-out 4-10) run on IEEE118. Reproduces the IEEE39 pattern: D1 already misses the plain attack (7/7 flagged -> 0 evasion needed); novel-bus rule evaded 14/20 adaptive runs; WLS-BDD mean evaded 0/20.

**Stage 5 IEEE118 extension, rounds 2-3 -- COMPLETE (2026-12-05/09, prereg `8c815a4`, `v2/stage5/STAGE5_REPORT.md`):** closes the gap round 1's IEEE118 prereg left open. G2 (chi-square-aware attacker retuned against the surviving detector): only mu=1e-4 stays valid (lift 0.44-0.48); 0/12 valid held-out runs evade the WLS mean or J90, 12/12 evade D1, 6/12 evade novel-bus -- same qualitative result as IEEE39. G3 bound: forced cost 2.51/triggered sample against a 6.60 headroom, same conclusion (not provably robust by itself). Round 3 (quiet attack): **no configuration reaches the lift > 0.4 validity bar on any of the 3 dev seeds** (best: `Qp`/`Qpb0.6`, mean lift 0.33-0.35); per the pre-registered stopping rule, no held-out test is run on IEEE118 for round 3 -- a different outcome from IEEE39, where the same levers kept the attack valid. All 3 grids, all 3 rounds combined, held-out valid runs: novel-bus evaded 68/75, WLS-BDD mean evaded **0/75**. Stage 5 is now closed on its full scope (rounds 1-3, all 3 grids): adaptive attacker co-evolution tested everywhere it was pre-registered to be tested, classical WLS-BDD the only detector never beaten.

### Stage 6 — Realism to the extent the twin allows (≈ 1–2 weeks, Kaggle GPU)

| Item | Objective | Note | Done when |
|---|---|---|---|
| 6.1 Read the pending Kaggle F1 run | 10 | 30000/20000 epochs decides compute-vs-capacity for IEEE39/118 | **DONE** -- IEEE118 still weak; width/depth fallback run (2026-12-20), ceiling accepted at R²≈-0.006, see below |
| 6.2 F3 for the main pipeline | 2 | Dirichlet α ∈ {0.5, 5} and geographic partitions for the fixed-topology twin; rerun Phase C defenses under non-IID | IID vs non-IID gap per defense |
| 6.3 F2 N-1 false-alarm audit | 10 | score detectors on base / seen-outage / unseen-outage states; run on IEEE14 at minimum (unseen R² 0.58), report IEEE39/118 only if 6.1 succeeds | FPR by topology class × noise level |
| 6.4 F5 IEEE300 | 11, 12 | existing MATPOWER CSV loader; dataset gen + fixed-topology twin + timing | 4th point on dilution curve; < 5 ms, < 5 MB check |

Gate F's R² > 0.97 bar on unseen outages is very unlikely at this compute scale; plan to report it as a stated, quantified miss rather than chase it.

**Stage 6.3 N-1 false-alarm audit -- COMPLETE, all 3 grids (2026-12-03/05, prereg `31665f2`, `v2/stage6/STAGE6_N1_REPORT.md`):** deployed (topology-blind) pipeline's false-alarm rate on genuine post-outage states jumps to 0.59-1.00 (D1) / 0.60-1.00 (WLS) on every grid, vs 0.04-0.14 on base/within-topology-stress inputs. Oracle (true post-outage) admittance does not fix it on IEEE39/118 -- the twin's own prediction error at unseen topologies dominates (consistent with F1's R2=-1.27 generalization failure). Objective 10: the practical false-alarm risk is real and large; not fixable by threshold recalibration alone.

**Stage 6.2 non-IID defenses -- COMPLETE, all 3 grids (2026-12-09/18, prereg `PREREG_STAGE6_NONIID.md`, `v2/stage6/STAGE6_NONIID_REPORT.md`):** 63-run matrix (7 defenses x 3 grids x {dirichlet0.5, dirichlet5, geographic}). 6/7 defenses hold Stage 4's IID verdict (lift 0.000) in every one of 54 cells; FoolsGold's pre-existing IID failure moves non-monotonically under non-IID (IEEE39: +0.06/-0.38/+0.08 across the 3 partitions; IEEE118: -0.17/-0.17/-0.02), not reliably worse or better -- except one run (IEEE118, FoolsGold, dirichlet0.5) that diverged outright (R²=-2.69 vs clean 0.97), a new non-IID-specific instability not seen under IID. Also found: 6 (grid, defense, partition) cells where the PFIS certificate read more suspicious under non-IID client data despite zero actual attack lift -- a detector-side false-positive cost of non-IID, separate from the defense-side result. Objective 2.

**Stage 6.1 Kaggle F1 GPU run -- COMPLETE (2026-12-18, `v2/phase_f_realism/STAGE6_1_F1_GPU_REPORT.md`):** ran the full planned budget, confirmed from source (`EPOCHS = {"ieee39": 30000, "ieee118": 20000}`, already bumped once after an earlier CPU attempt at 9000/3000 came back undertrained). IEEE39: R²(unseen)=0.526, comparable to IEEE14's centralized 0.578. IEEE118: R²(within)=-0.006 -- did not even fit its training topologies, barely different from its own 3000-epoch attempt (-0.021) despite ~7x the epochs. **This settles compute-vs-capacity for IEEE118: it is not compute** -- the bottleneck is architecture capacity or the loss/LR schedule. Open decision, not resolved: spend one more Kaggle session on the pre-planned width/depth fallback, or accept -0.006 as this architecture's ceiling at this grid size.

**Stage 6.1 width/depth capacity follow-up -- COMPLETE (2026-12-20, `v2/phase_f_realism/STAGE6_1_CAPACITY_REPORT.md`):** ran the pre-planned width/depth fallback on Kaggle (2x T4), two variants at the same 20000-epoch budget and dataset as Stage 6.1 -- width=384/depth=6 and width=512/depth=8, vs the original width=224/depth=5. Motivation for trying again rather than treating -0.006 as settled: reading `gen_one_topology()` (`kaggle_dual_gpu_expanded.py`) showed the per-sample input concatenates a per-branch in-service status vector onto the load features (`n_in=382` for IEEE118), so the original width=224 first layer was compressing a >width-sized input -- a plausible genuine bottleneck, not a dead end. Result: both variants converge to a low, stable training loss (~1.63-1.66, down from ~130-265 at epoch 0) but R²(within-topology) is -0.0064 (w384d6) / -0.0072 (w512d8) and R²(unseen, pooled) is -0.0053 / -0.0047 -- indistinguishable from the original -0.006 at width=224/depth=5, and negative on all 3 held-out topologies for both variants. **Width 224->512 and depth 5->8 does not move R² at all.** The network fits its training topologies (low loss) but the function it learns does not transfer to held-out topologies' branch-status patterns regardless of parameter count: an identifiability/generalization failure, not an undersized network. Per the roadmap's own pre-registered fallback ("if still weak, try width/depth increase once, then accept the ceiling"), **IEEE118's F1 cross-topology ceiling is now accepted at R²≈-0.006**, unchanged by capacity; no further architecture search planned for this twin.

**Stage 6.4 IEEE300 dataset + twin -- partial (2026-12-12/16, `v2/stage6/STAGE6_4_IEEE300_TWIN.md`):** dataset generation and a centralized twin both built and run; the twin badly underfits (R²=0.533, V_mag R²=0.156, vs 0.99+ on the other 3 grids) -- likely the same undertraining failure mode as Stage 6.1's IEEE118 result, since hyperparameters were scaled up proportionally once, not tuned. Deployability (objective 12) is still met regardless (0.097 ms/sample, 4.3 MB), since latency/size don't depend on fit quality. The dilution-curve point itself (objective 11) needs a full new backdoor-attack design on IEEE300 and is not worth attempting until the twin is retuned -- open decision, not resolved.

### Stage 7 — Final gate and manuscript (≈ 1 week)

- `v2/validation_gate.py`: one assertion per objective, following the repo's gate convention; it must fail loudly on the objectives that are honestly not met.
- Update `reports/MANUSCRIPT_DRAFT.md`: lead with the durability-vs-physics-consistency finding, the grid-split defense result and the scar; present Gate D/E failures as mechanistically understood negative results.

**Manuscript rewrite -- DONE (2026-12-25):** `reports/MANUSCRIPT_DRAFT.md` restructured, by explicit user decision, from "original Phase-B Core paper (Sections 1-11) + v2 addendum" into a single v2-first document: Part I (intro, threat model, methodology, the original late-round-injection screening study + scar finding, now framed as the motivating foundational work); Part II (durability at population scale, the honest-baseline metric correction); Part III (defense matrix incl. non-IID, model-side detection/fusion, adaptive-attacker co-evolution); Part IV (topology realism: F1 twin + the confirmed IEEE118 capacity ceiling, N-1 audit, scale/deployability); a Section 13 scoreboard table for all 12 objectives. No numbers changed or dropped -- both phases' artifacts are cross-referenced in two appendices, not superseded.

**Manuscript review and correction -- DONE (2026-12-25):** a requested accuracy/tone review of the 2026-12-25 rewrite found the "no numbers changed or dropped" claim above was not quite true as first written, plus several section cross-reference errors. Fixed in place (same file, no new content phase, re-verified against this roadmap and the original `AUTHORITATIVE_RESULTS_TABLES.md`): (1) the original paper's Section 5/6 (late-round attack rationale, the pre-registered GREEN/RED rule, the exact 0.033/0.021/0.024 lift numbers, and the period-2 ASR ringing mechanism with its H1/H2 hypotheses) and Section 9 (the Gini/participation-ratio detector-candidate REJECT, with its AUROC numbers) had been compressed to one-line mentions in the first rewrite -- restored as dedicated sections (now Sections 5, 6, 8) rather than left as lossy summaries; (2) a cross-reference to a scale-invariance test pointed at the wrong section throughout; (3) a "five independent fusion-never-wins confirmations" list cited a fabricated source ("Part IV's F1-era detector screening") instead of this roadmap's own named list (PFIS-v2, scale-aware, v1.5, Stage 3, Phase D); (4) the IEEE39-specific adaptive-attacker round-2 result (0/29 held-out evasions) had been conflated with IEEE118's separate round-2 result (0/12) under one combined "IEEE39/118" label; (5) the abstract's "~5-14%" N-1 false-alarm figure was corrected to "~4-14%" (0.04 rounds to 4%, not 5%), and its "across 63 runs" phrasing was clarified to apply to the non-IID matrix specifically, not the whole IID+non-IID defense evidence base; (6) "parameter-count increase" for the capacity-sweep variants was corrected to "width increase" (the 1.7x/2.3x figures are width ratios, not computed parameter-count ratios). Section numbering was renumbered throughout (Part I now runs 1-8, Part II 9-10, Part III 11-13, Part IV 14-15) to accommodate the restored sections; every cross-reference was re-checked against the new numbering.

**Stage 7 -- COMPLETE (2026-12-18):** `v2/validation_gate.py` built: one check group per objective, reading the real artifact behind each (`reports/phase1/comparison_table.json`, `reports/v2_population/population_summary.json`, `reports/v2_stage3/*`, `reports/v2_stage4/wls_bdd_summary.json`, `reports/v2_stage5/adaptive*summary.csv`, `reports/v2_stage6/all_grids_n1_audit_summary.csv`, `reports/v2_stage1/dilution_verdict.json`, `reports/final/final_tables/table8_runtime_and_memory.csv`). 41/50 checks pass; the other 9 are objectives 5, 6, 8, 11's headline claim (honestly not met) and 7, 9's IEEE118 sub-claim (Partial) failing on purpose -- 0 unexpected failures. `reports/MANUSCRIPT_DRAFT.md` gained a new "Addendum: The v2 Twelve-Objective Program" section (Sections 1-11 of the original Phase-B Core/scar paper left untouched, per explicit scope decision) summarizing durability re-tested at population scale (A1), the defense result generalized to 7 defenses x 3 grids x non-IID (A2), Gate D/E as located negative results (A3), adaptive robustness (A4), the N-1 audit (A5), and scale/deployability incl. IEEE300 (A6) -- explicitly not reviving the withdrawn durability-vs-physics-consistency causal claim. The v2 program is now at its "Journal version" end state per section 4's table (objectives 9, 10, 11-12 all addressed to the extent compute allows), short of full objective closure on 5, 6, 8, 11.

---

## 4. Realistic end states

| Scenario | Objectives met | Requires |
|---|---|---|
| Minimum publishable (guide's A + B + C + D + G4) | 1, 3, 4 fully; 6 as a significant negative; G4 intervals everywhere | Stages 0, 1, 4 — **no GPU needed** |
| Strong conference paper | + 5 and 8 at model level, 11 on 3 grids, 2 under non-IID | + Stages 2, 3, 6.2 (CPU-feasible; Kaggle only speeds it up) |
| Journal version | + 9 (or quantified failure budget), 10 on IEEE14, 11–12 on 4 grids | + Stages 5, 6 |

Objectives 7 (IEEE118 localization) and 9 (adaptive robustness on IEEE118) are the most likely to end as quantified, stated failures; the guide explicitly accepts that outcome.
