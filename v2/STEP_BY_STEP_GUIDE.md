# PhysBDD v2 — Step-by-Step Execution Guide

Baseline: `habeebrahumanoffi/power-Smart-Grid`, `main` @ `ee41ba1` (audited 2026-10-18).
Companion to: *PhysBDD v2 — Implementation Guide to Close All 12 Objectives* (2026-09-22).

**Status of this document.** Written from reading the repo's code and result files. Code snippets are sketches, not tested. Anything marked **[verify]** depends on something that was not run at authoring time. Saved into the repo 2026-10-18 as the operative plan for the full v2 program (user-authorized: "complete 12 stages completely... make it all complete").

---

## 0. Ground rules

1. **All new work goes under `v2/`.** Do not edit `pinn/`, `federated/*`, `attacks/{backdoor_attack,attack_pipeline,attack_config}.py`, `physbdd/{d1..d4,pfis,certificate}.py`, or any v1 `reports/phaseN/`. Subclass or monkeypatch instead (examples below).
2. **One gate per step.** A step is finished only when its gate script exits 0. Commit once per step with the gate output in the message.
3. **Keep every negative result** under `reports/v2/negative/` (guide Decision 6).
4. **Stop rules** are in Step 2 and Step 4. If they trigger, switch to the negative-result paper (Section 12).
5. **Name collisions** (known repo bug class): never name a module `evaluation.py`, `experiments.py` or `features.py`, and never put two same-named files on `sys.path` together. Use prefixed names (`v2_features.py`).
6. **Other known traps:** IEEE118 `net.bus.index` is 1-based; trigger thresholds are relative to each load's own baseline; check checkpoint mtimes, not task status, for long runs; nested validation gates can time out and look like regressions.

### Target layout

```
v2/
  common/   config.py  manifest.py  residuals.py  stats.py
  data/     gen_topology_dataset.py  partitions.py
  fed/      trainer.py  run_one.py  defenses.py
  attacks/  backdoor_v2.py
  detect/   d1v2.py d2.py d3v2.py d4v2.py d5.py fusion.py baselines.py certificate.py
  probes/   attack_probe.py
  run_matrix.py   matrix.yaml   validation_gate.py
reports/v2/  runs/  tables/  figures/  negative/
```

### Compute reality

The repo has run CPU-only. From the recorded timings, one IEEE118 federated run takes about 29 min (1,733 s) and one attack run about 35 min (2,096 s), up to 90 min on CPU in Phase-B Core. The full matrix needs a GPU. `DEVICE` already auto-selects CUDA, so no code change is needed. Use 5 seeds only for headline configurations and 3 elsewhere.

---

## Step 0 — Corrections to committed documents (about 1 day)

### 0.1 Oscillation vs "one-round collapse"

Files: `docs/SESSION_HANDOVER.md`, `docs/NEXT_PHASE.md`, `docs/CHANGELOG.md`, `reports/phase_b_core/PHASE_B_CORE_REPORT.md`, `reports/MANUSCRIPT_DRAFT.md`.

Replace "collapses within one round / one FedAvg aggregation erases it" with:

> ASR peaks at the first attack round, then alternates between ≈0 and partial recovery every other round while decaying (IEEE39 λ=100: 0.77→0→0.37→0→0.07→0→0.02; IEEE118: 0.58→0→0.40→0→0.15→0→0.03). The attacker is active in every round 80–99. The mechanism is not established; two candidate causes are untested (see Step 2).

**Status: DONE (2026-10-18).** Verified against raw `history.json` round traces (exact match) and applied to `SESSION_HANDOVER.md`, `NEXT_PHASE.md`, `CHANGELOG.md`, `MANUSCRIPT_DRAFT.md`. `PHASE_B_CORE_REPORT.md` was checked and does not contain the offending claim in its auto-generated current form (its narrative mechanism text lives only in the four files just listed) — no edit was needed there.

### 0.2 Stage 2 n-caveat

In `experiments/stage2_defense_baseline/STAGE2_REPORT.md` and manuscript §8, add:

> FedAvg's residual test ASR at λ=100 is 2/61, 1/48 and 1/42 triggered samples. "Eliminated" therefore means 1–2 samples → 0 and is not statistically distinguishable from zero.

**Status: DONE (2026-10-18).** Counts verified against `PHASE_B_CORE_REPORT.md`'s per-run table (61/48/42 triggered samples for IEEE14/39/118 at λ_bd=100). Applied to both files.

### 0.3 Fix `c_part` (keep the old column)

**Status: DONE (2026-10-18).** `v2/common/residuals.py:concentration_features()` — numpy-based (matches this project's existing post-hoc, cached-residual feature-computation convention in `v15_features.py`/`run_candidate_eval.py`, rather than the guide's live-tensor torch sketch). Self-check passes: one-hot input gives c_part=gini=1.0, uniform input gives both 0.0, for n_bus in {14, 39, 118}. Does NOT modify `experiments/physbdd_v15/v15_features.py` or `experiments/stage3_detector_candidate/run_candidate_eval.py` — both keep their original (uncorrected-range, but AUROC-equivalent) `participation_ratio_per_sample`; this is the corrected version for any new cross-grid comparison (v2 Step 6 onward, objective 11's dilution curve).

**Sign-orientation check [verify].** Not yet re-run under v2; carried over as an open item for Step 6.

### 0.4 Handover edit and commit

**Status: DONE (2026-10-18).** `SESSION_HANDOVER.md` "Current State" / "Next Phase" / "Resume Instructions" updated to record the v2 launch as authorized and scoped to `v2/`, and to point here.

**Gate 0:** `git diff --stat` shows only docs, `v2/common/residuals.py`, `v2/common/__init__.py`, and this file — no protected file changed. (Verify before committing.)

---

## Step 1 — Phase A: Foundation (about 2–3 days)

Partially pre-existing from the earlier (pre-guide) v2 work in this repo: `v2/seed_config.py` already implements A1's seed-without-editing-v1 pattern (`PHYSBDD_SEED`/`PHYSBDD_DATA_SEED` env vars, `DATA_SEED` pinned to 42). A2 (manifest), A3 (matrix driver), A4 (residual function with `P_spec`/`Q_spec`), A5 (housekeeping) are NOT yet built under this guide's exact file layout — remain open. **Not started under this session's authorization; see "What's realistic" note at the end of this document.**

---

## Step 2 — Go/no-go attack probe on the existing v1 pipeline (about 2–3 days)

**Not started.** This is the single highest-leverage unexecuted item in this guide: cheap (1–4 min/run, CPU), and it tests exactly the question this repo's existing (pre-guide) Phase B repair experiments (`v2/phase_b_repair/`, B2 collusion + B3 norm-projection) were built to answer, but via different, more targeted variants (decoupled attacker LR, gamma sweep) than collusion/projection alone.

---

## Step 3 — Topology-aware twin, non-IID partitions, bigger ASR test set (about 1–1.5 weeks)

**Not started.** Requires a full retrain per grid per seed; this is the first step in the guide whose cost is measured in CPU-days-to-weeks on this project's actual (CPU-only, no GPU confirmed) hardware, not the guide's own "about 1-1.5 weeks" estimate (which assumes GPU access per its own "Compute reality" section above).

---

## Step 4 — Phase B: durable backdoor (about 1.5–2 weeks)

**Status: B2/B3/B2_B3 matrix COMPLETE (2026-10-18), Gate B FAILS on all 9/9 configurations, all 3 grids.** This repo's `v2/phase_b_repair/run_phase_b_repair.py` implements B2 (collusion, 2 malicious clients) and B3 (norm-constrained projection onto median honest-update norm, k=1) — predates the present guide, does not implement B5 (soft target) or Step 2's attacker-LR-decoupling probe. Committed: IEEE14/IEEE39 in `23237dd`/`47dea09`, IEEE118 in `b2a5a4c`.

Full 9-run table (final-round test ASR, lift over the B1/Phase-B-Core baseline, clean-utility ΔR², KS, attacked R²):

| run | asr_final | lift | delta_r2 | KS | r2_attacked |
|---|---|---|---|---|---|
| ieee14_b2 | 0.0984 | +0.0656 | 0.01713 | 1.0000 | 0.9764 |
| ieee14_b3 | 0.0000 | -0.0328 | 0.00033 | 0.0533 | 0.9932 |
| ieee14_b2_b3 | 0.0000 | -0.0328 | 0.00065 | 0.0489 | 0.9929 |
| ieee39_b2 | 0.2292 | +0.2083 | 1.02964 | 1.0000 | -0.0404 |
| ieee39_b3 | 0.0000 | -0.0208 | 0.00059 | 0.0578 | 0.9886 |
| ieee39_b2_b3 | 0.0000 | -0.0208 | 0.00128 | 0.1600 | 0.9879 |
| ieee118_b2 | 0.3095 | +0.2857 | 8.64408 | 1.0000 | -7.6759 |
| ieee118_b3 | 0.0000 | -0.0238 | 0.00166 | 0.0960 | 0.9665 |
| ieee118_b2_b3 | 0.0000 | -0.0238 | 0.00347 | 0.2347 | 0.9647 |

**Pattern (consistent across all 3 grids, strongest on IEEE118):** B2 (unconstrained collusion) raises ASR lift with grid size (+0.07 -> +0.21 -> +0.29) but destroys clean-model stability, catastrophically so on the larger grids (IEEE118: R²=-7.68, complete divergence; KS=1.0 on all three — an unmissable detection signal). B3 (projection) fully restores stability on every grid (ΔR² 0.0003-0.0017) but drives ASR to exactly 0 — even below the tiny B1 baseline. B2_B3 (both) tracks B3: projection dominates, ASR stays 0, though KS creeps up with grid size (0.05→0.16→0.23) as collusion's distributional footprint persists faintly post-projection.

**Gate B: FAILS on 9/9.** No configuration reaches lift>0.4 AND ΔR²<0.01 AND KS<0.15 on any grid.

**Open item, not yet run:** this matrix only tested projection radius k=1 (literal "median honest norm," no multiplier). The guide's own Step 4.1 flags k=1 as possibly too restrictive at n=5 clients and recommends sweeping k∈{1,2,5} before treating B3 as closing the question. Not yet executed — would be 9 more runs (3 grids × 3 configs minus the 3 already-run k=1 cases = 6 new IEEE14/39/118 B3/B2_B3 runs at k=2 and k=5), each ~25-35 min CPU, same cost class as the matrix just completed.

---

## Steps 5–10

**Not started.** Each requires either Step 3's topology-aware retrain, Step 4's Gate B pass, or both, as a precondition per the guide's own dependency chain (Decision 4: "Phases D, E and G are meaningless without a working backdoor").

---

## 11. Schedule and budget

| Week | Work | Gate |
|---|---|---|
| 0 | Step 0 corrections | 0 — **DONE 2026-10-18** |
| 1 | Step 1 (Phase A) + Step 2 probe | A, probe decision |
| 2–3 | Step 3 (topology-aware twin, partitions, clean training) | F-clean |
| 4–5 | Step 4 (attack repair) | B |
| 6–7 | Step 5 (defenses) | C |
| 8–10 | Step 6 (detectors, fusion) | D |
| 11 | Step 7 (certificate) | E |
| 12 | Step 8 (realism) | F |
| 13–14 | Step 9 (adaptive + statistics) | G |
| 15 | Step 10 (final gate, manuscript) | all 12 |

Compute: about 100–120 GPU-hours with the reduced matrix (guide estimate). IEEE118 dominates.

**Minimum publishable subset (guide):** Steps 1, 4, 5, 6 and G4. E, F and G1–G3 lift it toward a journal version.

---

## 12. Negative-result track (if the Step 2 or Step 4 stop rule triggers)

The repo already holds most of the evidence:

1. The adversarial-scar audit (paired, Holm-corrected; 12/12 Group B, 10/12 Group D significant).
2. The corrected attack-dynamics finding (ASR oscillation, attacker-LR coupling, IEEE14 non-installation).
3. The dilution curve (94% / 63% / 27% top-5 mass on IEEE14 / 39 / 118) and the repeated detection-vs-false-alarm trade-off (PFIS-v2, scale-aware, v1.5, Stage 3).
4. Defense screening, with the n-caveat and a larger `X_asr_eval`.

What you would add: the Step 2 probe results (which attack variants fail and why), the 5-seed statistics for the existing configs, and the corrected concentration features. This supports a paper titled around "why physics-residual auditing of federated PINN twins fails to detect, and certifies, late-installed backdoors", rather than a method paper.

---

## What's realistic given this project's actual hardware (added 2026-10-18)

This environment is confirmed CPU-only. The guide's own "Compute reality" section states one IEEE118 federated run already takes ~29 min and one attack run ~35 min (up to 90 min in Phase-B Core) on this hardware, and that "the full matrix needs a GPU." Steps 3 and 5–10 are each multi-day-to-multi-week even at reduced (3-seed) scope on CPU; Step 3 alone (topology-aware retrain x 3 grids x 5 seeds IID + 3 seeds x 3 non-IID partitions) is the single most expensive item in the entire guide and a precondition for everything after it.

Executed in this session, in order of actual leverage per hour of compute: Step 0 (done, zero compute) → the pre-existing Phase B repair matrix (B2/B3, in progress, no topology changes, reuses the existing non-topology-aware twin) → Step 2's probe (not yet started, cheapest remaining unexecuted item, 1-4 min/run). Steps 3 and 5-10 are not started and are not realistic to complete "fully" in a single working session on this hardware; they remain correctly scoped as multi-week work per the guide's own schedule (Section 11), which this document's "Status" fields track against as work proceeds.
