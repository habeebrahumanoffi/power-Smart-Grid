# PhysBDD v2 — Where We Are and the Road to All 12 Objectives

Status as of 2026-11-14 (repo HEAD `82b74bd`, working tree clean). Cross-checked against `PhysBDD_v2_Implementation_Guide (1) new.md` (2026-09-22) and every `v2/phase_*/` report. This supersedes the status sections of `v2/GUIDE_VS_CURRENT_STATE.md` and `v2/STEP_BY_STEP_GUIDE.md`, which stop at the Phase F pilot.

---

## 1. Scoreboard

### Gates

| Phase | Gate | Verdict | Evaluated on |
|---|---|---|---|
| A Foundation | A | **PASS** | IEEE14 R² reproduced to 6 dp at seed 42; A1/A3/A5/A6 done, A2 (manifest) / A4 (YAML matrix driver) not built as general infrastructure |
| B Threat repair | B | **PASS, all 3 grids** | B5 soft target (IEEE39/118), B5+B3 soft target + norm projection (IEEE14) |
| C Defense baselines | C | **PASS (literal test), breadth partial** | 5/6 aggregation defenses; FLAME, FoolsGold, and 0/4 model-side detectors missing |
| D Detector redesign | D | **FAIL** | 43 checkpoints, sample-level, single seed; D4-v2, D5, D2 replacements not built |
| E Calibration + certificate | E | **FAIL** | historical-window only; early-checkpoint source, model-level ROC, operating point not built |
| F Realism | F | **Not evaluable yet** | F1 twin built on 3 grids (IEEE14 decent, IEEE39/118 weak); F2, F4, F5 not started; F3 only for the twin |
| G Adaptive + statistics | G | **Partial** | G4 done (bootstrap CI, DeLong, Holm) except seed variance; G1, G2, G3, G5 not started |

### 12 objectives: 2 met, 3 partial, 7 not met

| # | Objective | Status | What is missing |
|---|---|---|---|
| 1 | PINN beats RF/SVR | **Met** | reconfirm on topology-aware data (optional) |
| 2 | Federation costs little (non-IID) | **Partial** | met under IID (ΔR² ≤ 0.02); main pipeline never run non-IID |
| 3 | Durable backdoor | **Met, all 3 grids** | single seed; ASR-vs-inconsistency figure not drawn |
| 4 | Fair baseline comparison | **Partial** | FLAME, FoolsGold, STRIP-proper, Neural Cleanse, activation clustering, spectral signatures |
| 5 | PhysBDD beats baselines (model-level, CI) | **Not met** | no model population; no model-side baselines to beat |
| 6 | Fusion beats components | **Not met** | fusion loses on all grids; significantly worse on IEEE39 (Holm p = 0.0026) |
| 7 | Localization IoU > 0.7 incl. IEEE118 | **Not met** | IEEE14 IoU = 1.0; IEEE118 no coherent region |
| 8 | Usable certificate | **Not met** | POISONED never fires reference-free; needs clean-model population |
| 9 | Adaptive robustness (IEEE118 > 0.75) | **Not met** | G1 concentration-aware attacker not built; Phase 7 attacker already drives IEEE118 to 0.497 |
| 10 | Real N-1 false-alarm audit | **Not met** | twin too weak on IEEE39/118; F2 audit, F4 noise not run |
| 11 | Scale invariance (dilution flat ≤ 0.1, 4 grids) | **Not met** | concentration-feature dilution curve never measured; no IEEE300 |
| 12 | Deployability (< 5 ms, < 5 MB on IEEE300) | **Partial** | met on 14/39/118 (0.23–3.0 ms, ≤ 1.2 MB); IEEE300 absent |

### The six pre-code decisions

| # | Decision | Status |
|---|---|---|
| 1 | Evaluate at model level (≥ 30 clean + 30 poisoned models/grid) | **Not done — the single biggest structural gap.** Blocks objectives 5, 6, 8 and G4 seed variance |
| 2 | Abandon the clean reference twin | Tried (historical window), failed for a diagnosed reason; early-checkpoint source never built |
| 3 | Scale-free aggregation | Features exist (`v2/common/residuals.py:concentration_features`) but never measured as a dilution curve |
| 4 | Fix the attack first | **Done** |
| 5 | Learn the fusion | Done at sample level, loses; not yet done at model level with held-out seeds |
| 6 | Keep every negative result | **Done throughout** |

---

## 2. Novel findings checklist

Tags: **[Core]** headline-worthy, **[Support]** strong supporting evidence, **[Method]** methodological contribution or pitfall worth reporting.

- [x] **[Core] Physics consistency of the backdoor target controls its durability.** A physics-inconsistent target (forced 1.00 p.u.) erodes to ~0 final ASR on every grid regardless of late injection, collusion, projection, LR decoupling or γ (B1–B3, probe P1–P4). Offsetting the target by only 0.03 p.u. from the true value makes it durable on IEEE39/118 (Gate B pass, plateau 0.01–0.03 on IEEE39). Data exists for the erosion-vs-inconsistency curve; the figure has not been drawn.
- [x] **[Core] A durable backdoor that the original detector misses.** At the Gate-B configurations, PFIS-v1 returns TRUSTED on IEEE39/118 and only SUSPICIOUS (flag rate 0.084) on IEEE14.
- [x] **[Core] Grid-dependent aggregation robustness, inverting the usual difficulty order.** IEEE14's projected attack survives all 5 Byzantine-robust aggregators at ASR = 1.000; IEEE39/118's attack is fully suppressed by all 5. Krum is the costly outlier (ΔR² 0.013, KS 0.368 on IEEE118).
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
- [x] **[Method] Cross-check-driven bug discovery.** DeLong midrank bug caught because the bootstrap disagreed on the point estimate, now guarded by an assert against `sklearn.roc_auc_score`; scar audit went through 7 statistical revisions before acceptance.

Open questions that could become findings: why D4 inverts on IEEE118; why the IEEE39 twin's within-topology R² stays below its unseen R² even at 9000 epochs; whether IEEE39/118 twin weakness is a compute or a capacity ceiling (the pending Kaggle run answers this).

---

## 3. Roadmap from here

Ordered by unblocking power and cost. Every item names its objective, where it runs, and its done-when test. Keep the existing conventions: new work under `v2/`, one report per item, protected files untouched.

### Stage 0 — Housekeeping (½ day, CPU)

| Item | Done when |
|---|---|
| 0.1 Sync stale docs: `SESSION_HANDOVER.md`, `NEXT_PHASE.md`, `CHANGELOG.md`, `GUIDE_VS_CURRENT_STATE.md`, `STEP_BY_STEP_GUIDE.md` Steps 8–9 | all reference `82b74bd`, the F1 three-grid results, and G4 |
| 0.2 Fix stale docstring in `kaggle_dual_gpu_expanded.py` (still says 9000/3000; code runs 30000/20000) | docstring matches `EPOCHS` |

### Stage 1 — Cheap wins on existing checkpoints (≈ 1 week, CPU, zero training)

These use the 43 Phase B/C checkpoints and need no new compute. They move objectives 3, 4, 10, 11 and G5.

| Item | Objective | What to build | Done when |
|---|---|---|---|
| 1.1 Erosion-vs-inconsistency figure | 3 (Gate B deliverable) | plot final ASR, ΔR², KS vs target offset from `reports/v2_phase_b_repair/runs/*offset*` | figure + caption in a B5 report |
| 1.2 Model-side detectors (C2) | 4 | `v2/phase_c_defenses/model_side_detectors.py`: STRIP-proper (superimpose real operating conditions), Neural Cleanse (minimal perturbation to target + MAD), activation clustering (k = 2, silhouette), spectral signatures (top singular vector) — scored on the same 43 checkpoints as Phase D | 4/4 detectors in the Phase D AUROC table, with G4 bootstrap CIs and DeLong vs D1 |
| 1.3 Concentration-feature dilution curve | 11 | compute c_ent / c_part / gini on triggered samples per grid; plot vs n_bus alongside the old top-5 share | curve plotted; flat-within-0.1 verdict on 3 grids |
| 1.4 Measurement noise (F4) | 10 | add 0.5 / 1 / 2 % Gaussian noise to inputs and specified injections of existing models; rescore D1/D3/D4 and FPR on clean samples | detector AUROC and FPR vs noise table |
| 1.5 Ablation (G5) | 6 support | leave-one-out over D1, D3, D4, c_ent, c_part, gini on Phase D's cached scores, plus concentration-only | ablation table with CIs |

### Stage 2 — The model population (≈ 1–2 weeks, local CPU overnight or Kaggle) — the critical path

This is guide decision 1 and the gate for objectives 5, 6, 8 and seed variance. It also unlocks D4-v2, D5 and the early-checkpoint calibration source, which all need per-round snapshots that current drivers do not save.

| Item | What to build | Done when |
|---|---|---|
| 2.1 Finish A2/A4 | `v2/run_matrix.py` + `run_manifest.json` per run (grid, seed, attack hash, git commit, torch version, wall time); skip-if-manifest-matches; **save global checkpoints every 10 rounds** | second invocation of a job is a no-op; snapshots present |
| 2.2 Kaggle packaging | one self-contained notebook entry per job batch (same pattern as `kaggle_dual_gpu_expanded.py`), writing manifests + checkpoints to `/kaggle/working` | a batch round-trips from Kaggle into `reports/v2_population/` |
| 2.3 Clean population | 10 seeds × 3 grids FedAvg (start here; scale to 30 only if CIs are too wide) | 30 clean models with manifests |
| 2.4 Poisoned population | 10 seeds × 3 grids at each grid's Gate-B config (B5 for 39/118, B5+B3 for 14), plus 1–2 weaker variants for ROC spread | 30+ poisoned models with recorded ASR |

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

### Stage 6 — Realism to the extent the twin allows (≈ 1–2 weeks, Kaggle GPU)

| Item | Objective | Note | Done when |
|---|---|---|---|
| 6.1 Read the pending Kaggle F1 run | 10 | 30000/20000 epochs decides compute-vs-capacity for IEEE39/118 | if still weak: try width/depth increase once, then accept the ceiling |
| 6.2 F3 for the main pipeline | 2 | Dirichlet α ∈ {0.5, 5} and geographic partitions for the fixed-topology twin; rerun Phase C defenses under non-IID | IID vs non-IID gap per defense |
| 6.3 F2 N-1 false-alarm audit | 10 | score detectors on base / seen-outage / unseen-outage states; run on IEEE14 at minimum (unseen R² 0.58), report IEEE39/118 only if 6.1 succeeds | FPR by topology class × noise level |
| 6.4 F5 IEEE300 | 11, 12 | existing MATPOWER CSV loader; dataset gen + fixed-topology twin + timing | 4th point on dilution curve; < 5 ms, < 5 MB check |

Gate F's R² > 0.97 bar on unseen outages is very unlikely at this compute scale; plan to report it as a stated, quantified miss rather than chase it.

### Stage 7 — Final gate and manuscript (≈ 1 week)

- `v2/validation_gate.py`: one assertion per objective, following the repo's gate convention; it must fail loudly on the objectives that are honestly not met.
- Update `reports/MANUSCRIPT_DRAFT.md`: lead with the durability-vs-physics-consistency finding, the grid-split defense result and the scar; present Gate D/E failures as mechanistically understood negative results.

---

## 4. Realistic end states

| Scenario | Objectives met | Requires |
|---|---|---|
| Minimum publishable (guide's A + B + C + D + G4) | 1, 3, 4 fully; 6 as a significant negative; G4 intervals everywhere | Stages 0, 1, 4 — **no GPU needed** |
| Strong conference paper | + 5 and 8 at model level, 11 on 3 grids, 2 under non-IID | + Stages 2, 3, 6.2 (CPU-feasible; Kaggle only speeds it up) |
| Journal version | + 9 (or quantified failure budget), 10 on IEEE14, 11–12 on 4 grids | + Stages 5, 6 |

Objectives 7 (IEEE118 localization) and 9 (adaptive robustness on IEEE118) are the most likely to end as quantified, stated failures; the guide explicitly accepts that outcome.
