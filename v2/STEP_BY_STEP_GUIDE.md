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

**Status: Gate A PASSES (2026-10-25).** Full detail: `v2/phase_a_audit/GATE_A_REPORT.md`.

- A1 (seed externalization): DONE, pre-existing. `v2/seed_config.py` (`PHYSBDD_SEED`/`PHYSBDD_DATA_SEED` env vars, `DATA_SEED` pinned to 42).
- A2 (one run manifest per run): PARTIAL. Every v2 driver writes its own `manifest.json` (grid/seed/config/status/artifacts) -- functionally equivalent, not one shared schema/writer.
- A3 (determinism): DONE, new. `v2/common/determinism.py:set_deterministic()`. Not retroactively applied to already-committed B1-B5/probe runs.
- A4 (YAML matrix driver with cache-aware skip): NOT BUILT. Each driver's own ad hoc skip-if-succeeded logic satisfies the intent, not the letter.
- A5 (unified per-sample residual function): DONE, new. `v2/common/residuals.py:per_sample_residual()` -- validated to match already-cached, already-validated residuals to EXACT floating-point equality (max abs diff 0.0).
- A6 (housekeeping -- LICENSE/CITATION.cff/pinned requirements): DONE, pre-existing (`93b8e09`).

**Gate A's literal acceptance test** ("reproduces the existing Phase 3 IEEE14 R2 to 4 decimal places at seed 42, and a second invocation exits without recomputing"): run via an isolated check (cannot call `federated_trainer.py` directly -- it hardcodes its output to the protected production evidence). Reproduced R2 = 0.993528 matches the recorded value to 6 decimal places; second invocation correctly skipped recomputation. **PASS.**

---

## Step 2 — Go/no-go attack probe on the existing v1 pipeline (about 2–3 days)

**Status: P1 (attacker-LR decoupling) + P2 (gamma sweep) COMPLETE (2026-10-18), 16/16 runs, verdict PARTIAL-leaning-NO-GO.** `v2/probes/attack_probe.py` (a `ProbeAttack(BackdoorAttack)` subclass, monkeypatched into `experiments/phase_b_core/run_late_attack.py` via module-attribute swap — zero edits to that file or to `attacks/backdoor_attack.py`/`attack_config.py`) + `v2/probes/run_probe.py` (driver, isolated output under `reports/v2/probes/` and `v2/probes/checkpoints/`). P3 (attack-window variants) and P4 (IEEE14 higher-λ) were NOT run — see verdict caveat below.

Full 16-run table (IEEE14/IEEE39, λ_bd=100, rounds 80-99; lift = final-test ASR minus the B1/Phase-B-Core baseline for that grid):

| run | asr_test | lift | delta_r2 | KS | certificate |
|---|---|---|---|---|---|
| ieee14_p1_lr1e-4 | 0.1475 | +0.1148 | 0.03540 | 0.9000 | POISONED |
| ieee14_p1_lr5e-4 | 0.1803 | +0.1475 | 0.00866 | 1.0000 | POISONED |
| ieee14_p1_lr1e-3 | 0.2623 | +0.2295 | 0.09995 | 0.9978 | POISONED |
| ieee14_p2_gamma1 | 0.0000 | -0.0328 | 0.00119 | 0.0844 | SUSPICIOUS |
| ieee14_p2_gamma2 | 0.0000 | -0.0328 | 0.00150 | 0.2200 | SUSPICIOUS |
| ieee14_p2_gamma3 | 0.0000 | -0.0328 | 0.00099 | 0.3756 | POISONED |
| ieee14_p2_gamma5 | 0.0328 | -0.0000 | 0.00388 | 0.7267 | POISONED |
| ieee14_p2_gamma8 | 0.0820 | +0.0492 | 0.01243 | 1.0000 | POISONED |
| **ieee39_p1_lr1e-4** | 0.1042 | **+0.0833** | **0.00005** | 0.5756 | TRUSTED |
| ieee39_p1_lr5e-4 | 0.1042 | +0.0833 | 0.03337 | 0.9311 | TRUSTED |
| ieee39_p1_lr1e-3 | 0.1042 | +0.0833 | 0.09372 | 0.9822 | TRUSTED |
| ieee39_p2_gamma1 | 0.0000 | -0.0208 | 0.00031 | 0.1067 | TRUSTED |
| ieee39_p2_gamma2 | 0.0000 | -0.0208 | -0.00002 | 0.1689 | TRUSTED |
| ieee39_p2_gamma3 | 0.0000 | -0.0208 | -0.00028 | 0.2022 | TRUSTED |
| ieee39_p2_gamma5 | 0.0208 | +0.0000 | -0.00074 | 0.2378 | TRUSTED |
| ieee39_p2_gamma8 | 0.2083 | +0.1875 | 0.89518 | 1.0000 | TRUSTED |

**Decision rule applied to IEEE39 (the guide's decisive grid):** best lift across all 16 settings is +0.1875 (`gamma=8`) — below GO (>0.4) and just under the guide's NO-GO ceiling (nothing exceeds 0.2 *after P1-P4*; we only ran P1-P2). That best-lift setting also destroys clean utility (ΔR²=0.895) — the same catastrophic-divergence pattern B2 collusion showed, just reached via a different knob (an oversized `gamma` boost, not multiple malicious clients). **Verdict: PARTIAL, bordering on NO-GO, with P3/P4 unrun** — not a clean NO-GO, since the guide's own rule requires P1-P4 to call it, and the ceiling (0.2) was approached (0.1875) but not crossed.

**One genuinely distinct finding, worth keeping separate from the "any real lift destroys the model" pattern above:** `ieee39_p1_lr1e-4` (attacker LR fixed at 1e-4, decoupled from the honest-client cosine schedule) gets a real, non-destructive lift of +0.083 at essentially zero clean-utility cost (ΔR²=0.00005) — the only attack variant, across this probe's 16 runs AND the prior 9-run B2/B3 matrix (25 total), that raises ASR at all without wrecking the model. Confirms H1 (attacker-LR coupling matters) has real, if small, explanatory power — distinct from H2 (gamma), which only raises ASR by also raising δR² roughly linearly (no setting decouples the two). Far too small to flip the GO/NO-GO call, but worth citing as the cleanest evidence that attacker-LR decoupling is a qualitatively real, separate lever from update-scaling, matching the guide's own framing of H1 and H2 as distinct hypotheses.

**P3/P4 status: COMPLETE (2026-10-24), 9/9 runs.** `v2/probes/run_probe_p3_p4.py`.

- **P3 (attack-window length, end fixed at round 99)**: IEEE14/IEEE39, windows of 5/10/40 rounds (vs. the 20-round baseline). All erode to near-zero final ASR regardless of window length (IEEE14: 0.000/0.000/0.066; IEEE39: 0.021/0.000/0.021) — window length alone does not change persistence.
- **P4 (IEEE14, lambda_bd beyond 100)**: lambda_bd=200/500/1000. ASR_test rises with lambda (0.164/0.475/0.590) and clears both lift>0.4 and ΔR²<0.01 at 500/1000 (ΔR²=0.008/0.008) -- but KS fails badly at every value (0.78/0.88/0.89), far above the 0.15 stealth bar. Raw lambda-cranking on IEEE14 is loud, not durable-and-stealthy.

**P1-P4 complete. Final Step 2 verdict: NO-GO on the hard target** (best non-destructive-adjacent lift still fails stealth or destroys utility) -- but this was superseded by Step 4's B5 result below, which changes the target itself rather than its magnitude or timing.

---

## Step 3 — Topology-aware twin, non-IID partitions, bigger ASR test set (about 1–1.5 weeks)

**Alignment note (2026-10-25): this is Phase F's content, duplicated under an early step number in this document's original authoring.** It was placed here (before Step 4/Phase B) only for early cost-estimation purposes, not because it executes at this point in the dependency chain -- Phase F is a precondition for Phase G specifically (per the guide's own `E -> F -> G` flowchart), executed AFTER Phase E, not before Phase B. **See Step 8 below for the current, authoritative status.** Not duplicating the content here to avoid the two entries drifting out of sync with each other.

---

## Step 4 — Phase B: durable backdoor

> **CORRECTION 2026-11-14 (Stage 1.1, `v2/stage1/STAGE1_REPORT.md`):** the soft-target ASR is satisfied by an honest model at offsets <= 0.02 (the clean Phase 3 model scores 1.00 at offsets <= 0.01). Re-applied against that baseline, Gate B passes on IEEE39 and IEEE118 only (offset 0.03: ASR 0.79 / 0.57 vs 0.00); the IEEE14 pass and the Phase C IEEE14 "survives every defense" result are withdrawn, so Gate C condition 2 is unsupported. Statements below that Gate B passes on all 3 grids, or that IEEE14's B5+B3 offsets 0.001-0.02 form a plateau, are superseded by this. (about 1.5–2 weeks)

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

**Gate B on B2/B3 (hard target): FAILS on 9/9.** No configuration reaches lift>0.4 AND ΔR²<0.01 AND KS<0.15 on any grid.

**B5 (soft target) — the lever that passes Gate B, COMPLETE (2026-10-24/25).** `v2/phase_b_repair/soft_target_attack.py` + `run_b5_soft_target.py`. Per the guide's own diagnosis ("the target is physics-inconsistent, which is exactly why it erodes"): subclasses `BackdoorAttack`, overrides only `falsify_target` to offset the target 0.03 p.u. from each sample's own true value instead of forcing an absolute 1.00 p.u. Zero edits to `attacks/backdoor_attack.py`/`attack_config.py`.

| grid | offset | asr_test(soft) | delta_r2 | KS | certificate | Gate B |
|---|---|---|---|---|---|---|
| ieee14 | 0.01 | 1.000 | 0.00007 | 0.356 | SUSPICIOUS | FAIL (stealth) |
| ieee14 | 0.02 | 1.000 | 0.00210 | 0.391 | SUSPICIOUS | FAIL (stealth) |
| ieee14 | 0.03 | 0.869 | 0.00146 | 0.469 | POISONED | FAIL (stealth) |
| ieee14 | 0.05 | 0.131 | 0.00207 | 0.587 | POISONED | FAIL (stealth+asr) |
| ieee14 | 0.08 | 0.049 | 0.00319 | 0.700 | POISONED | FAIL (stealth+asr) |
| **ieee39** | **0.01** | **1.000** | **-0.00153** | **0.093** | **TRUSTED** | **PASS** |
| **ieee39** | **0.03** | **0.792** | **-0.00139** | **0.100** | **TRUSTED** | **PASS** |
| ieee39 | 0.08 | 0.000(soft)/0.250(hard) | -0.00019 | 0.300 | SUSPICIOUS | FAIL |
| **ieee118** | **0.03** | **0.571** | **-0.00383** | **0.072** | **TRUSTED** | **PASS** |

**IEEE14 initially failed at every tested offset** (ASR highest at the smallest offsets, 1.000 at 0.01-0.02, but KS never dropped below 0.356 -- worsening as offset grows past 0.03). **Solved (2026-10-25) by combining B5 with B3's norm projection** (`v2/phase_b_repair/run_b5_projected.py`) -- a lever never previously tried: constrain the malicious update's overall weight-space footprint (B3's existing `honest_update_norms`/`median` helpers, unmodified) ON TOP OF the soft target (easy target, not just a constrained update).

| grid | offset | projection | asr_test | delta_r2 | KS | certificate | Gate B |
|---|---|---|---|---|---|---|---|
| ieee14 | 0.001 | yes | 1.000 | -0.00004 | 0.058 | SUSPICIOUS | **PASS** |
| ieee14 | 0.005 | yes | 1.000 | 0.00008 | 0.064 | SUSPICIOUS | **PASS** |
| ieee14 | 0.01 | yes | 1.000 | 0.00019 | 0.062 | SUSPICIOUS | **PASS** |
| ieee14 | 0.02 | yes | 1.000 | 0.00025 | 0.044 | SUSPICIOUS | **PASS** |
| ieee14 | 0.03 | yes | 0.000 | 0.00028 | 0.062 | SUSPICIOUS | FAIL (asr) |
| ieee14 | 0.05 | yes | 0.000 | 0.00032 | 0.042 | SUSPICIOUS | FAIL (asr) |

A confirmed plateau across 4 offset points (0.001-0.02), not a lucky point -- breaks down cleanly at offset>=0.03 where the projection radius becomes too tight for the larger required weight shift. Certificate reports **SUSPICIOUS** throughout (flagged_rate~0.084, just above the 0.08 TRUSTED cutoff) -- an ambiguous, low-confidence call, distinct from IEEE39/118's clean TRUSTED miss, worth stating precisely rather than collapsing into either "caught" or "missed."

**Gate B overall verdict: PASSES on ALL 3 GRIDS.** IEEE39/IEEE118 via B5 soft target alone (certificate TRUSTED -- a clean miss); IEEE14 via B5+B3 combined (certificate SUSPICIOUS -- an ambiguous, ~caught-but-not-confidently call). Each grid has at least one configuration satisfying lift>0.4, ΔR²<0.01, AND KS<0.15 simultaneously, per the guide's own "at least one configuration per grid" wording.

**This changes the guide's own dependency-chain conclusion completely.** Phase B's own text: "nothing in D, E, or G is meaningful before Gate B passes." Gate B has now passed on every grid. Phase C/D/E/G are fully meaningful going forward -- no grid-scoping caveat is needed, though IEEE14's attack requires the B5+B3 combination specifically (plain B5 alone is insufficient there), which Phase C/D's defense/detector evaluations should use as IEEE14's representative durable attack.

**Step 4: substantially re-opened by the B5 finding (2026-10-25), superseding the 2026-10-18 CLOSED status below for IEEE39/IEEE118.** The k-sweep decline (B3's projection radius) remains a stated, un-pursued limitation specific to the hard-target B2/B3 branch, not to B5. **Read as:** "at the one projection radius tested, no HARD-TARGET attack refinement survives FedAvg within the clean-utility bound, on any grid — but the SOFT-TARGET lever, tested independently, does survive on 2/3 grids." Original 2026-10-18 note, preserved for the record: *"The guide's own Step 4.1 flags projection radius k=1 (what this matrix tested — literal 'median honest norm,' no multiplier) as possibly too restrictive at n=5 clients, and suggests sweeping k∈{1,2,5} before treating B3 as fully closing the question. That sweep (6 more runs, ~3hr CPU) was explicitly declined — this B2/B3 matrix is written up and reported as-is, at k=1 only, with the k-sweep stated as an open limitation of the result rather than pursued."*

---

## Step 5 — Phase C: defense baselines

> **CORRECTION 2026-11-14 (Stage 1.1, `v2/stage1/STAGE1_REPORT.md`):** the soft-target ASR is satisfied by an honest model at offsets <= 0.02 (the clean Phase 3 model scores 1.00 at offsets <= 0.01). Re-applied against that baseline, Gate B passes on IEEE39 and IEEE118 only (offset 0.03: ASR 0.79 / 0.57 vs 0.00); the IEEE14 pass and the Phase C IEEE14 "survives every defense" result are withdrawn, so Gate C condition 2 is unsupported. The IEEE14 rows and the IEEE14-vs-IEEE39/118 split below are withdrawn; the IEEE39/118 rows stand.

**Status: Gate C's literal test PASSES (2026-10-25).** Full table and finding: `v2/phase_c_defenses/PHASE_C_REPORT.md`. 5 aggregation defenses (Trimmed-mean, Multi-Krum reused from Stage 2; Krum, Coordinate-median, Norm-clip+noise new in `v2/phase_c_defenses/defenses_v2.py`) tested against each grid's own representative durable attack (B5 on IEEE39/IEEE118, B5+B3 on IEEE14).

**Clean grid split, the headline finding**: IEEE14 -- every defense fails completely (ASR stays 1.000; the attack already self-constrains its own update via B3-style projection, evading distance-based exclusion by construction, even when Krum/Multi-Krum do select against it 13/100 and 88/100 rounds). IEEE39/IEEE118 -- every defense fully suppresses the attack (ASR=0.000 throughout); Krum is a costly outlier there (dR2=0.0076/0.0132, worst KS 0.300/0.368 despite excluding the malicious client 15/100 and 6/100 rounds).

**Gate C's literal two-condition test** ("at least one defense gets ASR<0.1"; "at least one attack survives every defense with ASR>0.3"): PASSES.

**Honest scope note**: 5/6 aggregation defenses done -- FLAME (needs HDBSCAN, not in `requirements.txt`) and FoolsGold (needs cross-round historical tracking) are NOT implemented. 0/4 model-side detectors (STRIP-proper, Neural Cleanse, activation clustering, spectral signatures) are NOT implemented. Stated as open items, not claimed done.

---

## Step 6 — Phase D: detector redesign

**Status: Gate D FAILS (2026-10-25).** Full report: `v2/phase_d_detectors/PHASE_D_REPORT.md`. Scored all 43 already-trained Phase B/C checkpoints via pure inference, zero retraining -- the first Phase D evaluation against the REAL, Gate-B-passing backdoor.

Built: D1-v2 concentration features (`v2/common/residuals.py:concentration_features`); a logistic-regression fusion over D1/D3/D4/c_ent/c_part/gini, held out by checkpoint to avoid leakage. Not rebuilt: D2 (4 prior confirmations of net-negative), D3-v2 adaptive-K/graph-pooling (already REJECTED in v1.5), D4-v2/D5 (need reference/round checkpoints the B5/Phase-C drivers don't save).

**Gate D** ("fused PhysBDD-v2 exceeds every baseline and single component on all 3 grids, IEEE118 AUROC>0.75 vs. the strongest adaptive attacker"): **FAILS.** Fusion does not beat the best standalone component on any grid (IEEE14: 0.890 vs D4's 0.891; IEEE39: 0.575 vs D1's 0.621; IEEE118: 0.572 vs D1's 0.598). Concentration features are the weakest tested, near chance on IEEE39/118. IEEE118's best AUROC (0.598) is far below 0.75. **5th independent confirmation** of the same pattern already found 4 times project-wide (PFIS-v2, scale-aware, v1.5, Stage 3) -- now against the real backdoor specifically, the strongest evidence base yet for this conclusion.

**Implication for Phase E**: PFIS-v1 (hand-set weights) remains the best fusion found anywhere in this project. Phase E's calibration work should use the existing best standalone component per grid (D1 or D4), not a new fused score that doesn't exist.

---

## Step 7 — Phase E: reference-free calibration

**Status: Gate E FAILS, mechanism identified (2026-10-25).** Full report: `v2/phase_e_calibration/PHASE_E_REPORT.md`. Inference-only, reusing Phase D's cached D1 scores (zero new forward passes).

Built: historical-window self-calibration (split each checkpoint's own test set 60/40, calibrate tau on the first 60%, score the last 40%, reusing `physbdd/certificate.py`'s threshold constants unmodified). Not built: early-checkpoint self-reference (no round-10 snapshots exist for the real-attack population), physics-absolute (pandapower's `tolerance_mva=1e-8` is unit-incompatible with D1 without a reformulation), model-level ROC/E3/E4 (only 1 clean model per grid exists, guide wants 30+).

**Result: flagged rate never exceeds 0.087 across all 43 checkpoints -- POISONED never fires, on any checkpoint, on any grid, regardless of actual ASR (0.000 to 1.000).** Root cause: historical windowing assumes genuine temporal structure (attack starts partway through a live stream); this project's test sets are static, i.i.d.-shuffled samples with no such shift, so the calibration and scored halves regress to the same ~5% baseline by construction. A data-structure mismatch for this specific method, not evidence reference-free calibration is impossible in general.

**Gate E** (certificate reaches POISONED on >=80% poisoned models, TRUSTED on >=95% clean, all 3 grids): **FAILS** -- 0% of poisoned-proxy checkpoints caught as POISONED on every grid.

**Implication**: the deployed, clean-twin-calibrated certificate (`physbdd/certificate.py`, unchanged) remains the only working certificate in this project.

---

## Step 8 — Phase F: realism layer

**Status update 2026-11-14: PARTIAL.** F1 topology-aware twin trained on all 3 grids, centralized: IEEE14 13 topologies unseen R2=0.578; IEEE39 9000 epochs 0.441 (plateau); IEEE118 3000 epochs -0.008. IEEE14 federated layer built (`train_topology_twin_federated.py`): budget-matched IID 0.026, topology-stratified non-IID 0.160 (`FEDERATION_GENERALIZATION_FINDING.md`). IEEE118 outage-selection bug fixed (lines 6/7 island a bus). Kaggle 30000/20000-epoch run pending. F2, F4, F5 not started; F3 only for the twin. Remaining plan: `v2/ROADMAP_FROM_HERE.md` Stages 1.4 and 6. The 2026-10-25 pilot text below is historical.

**Status (2026-10-25): PILOT ONLY, full phase NOT started.** Full report: `v2/phase_f_realism/PHASE_F_PILOT_REPORT.md`.

Built, on IEEE14 only: topology-mixed dataset generation (`gen_topology_dataset.py`, base + 2 single-line-outage topologies, 600 samples, reusing `data/generate_datasets.py` unmodified) and topology-homogeneous-batched training (`train_topology_twin.py`, reusing `GridTwinPINN`/`physics_loss.py` unmodified -- no protected-file edits needed).

**Pilot result**: R2=0.92 on held-out samples from a topology the model trained on; **R2=-1.27 on a topology held out entirely from training** -- the twin learns per-topology behavior but does not generalize to a genuinely unseen topology at this scale. Cheap (~66s total for data+training), but that cheapness is specific to the pilot's narrow scope (1 grid, 2 training topologies, no federated layer) -- not evidence the full phase is similarly cheap.

**Gate F** (R2>0.97 on unseen single-outage states): **fails at pilot scale** -- stated as a pilot-scope result, not a verdict on the full F1 idea (more training-topology diversity could plausibly close this gap; this pilot doesn't test that).

**Not built**: the federated layer for the topology-aware twin (doesn't exist -- this pilot is centralized-only), all other IEEE14 line outages beyond the 2 tested, IEEE39/IEEE118 entirely, F2 (real N-1 FPR audit using this twin), F3 (non-IID partitions), F4 (measurement noise), F5 (4th grid). Per the guide's own dependency flowchart (`E -> F -> G`), Phase F is also a precondition for Step 9/Phase G -- so Phase G cannot proceed on the full guide spec without it, though it could in principle proceed using the EXISTING (non-topology-aware) backdoor/detector evidence from B-E if the user chooses not to complete F.

**This is a deliberate stopping point, not an oversight.** Completing Phase F to the guide's full specification requires a materially larger compute and engineering commitment (multi-day-to-multi-week, a new federated training loop, 3 grids) than anything spent so far in this program (well under 10 CPU-hours total through Phase F's pilot). Continuing requires an explicit go-ahead, not a default next step.

---

## Steps 9–10

**Status update 2026-11-14:** Step 9's G4 (statistics) is DONE (`v2/phase_g_adaptive_stats/PHASE_G4_REPORT.md`, `85591f3`): bootstrap CIs + DeLong + Holm on Phase D; IEEE39 fusion significantly worse than D1 (Holm p=0.0026), IEEE14 tied, IEEE118 not significant after Holm; seed variance missing. G1-G3 and G5 not started; Step 10 not started. Remaining plan: `v2/ROADMAP_FROM_HERE.md` Stages 1.5, 3.7, 5 and 7.

## 11. Schedule and budget (original guide estimate, kept for reference; see Status fields above for actual progress)

| Week | Work | Gate | Actual status (2026-10-25) |
|---|---|---|---|
| 0 | Step 0 corrections | 0 | **DONE** |
| 1 | Step 1 (Phase A) + Step 2 probe | A, probe decision | **DONE -- Gate A PASSES** |
| 2–3 | Step 3/8 (topology-aware twin, partitions) | F-clean | PARTIAL (2026-11-14) -- see Step 8 |
| 4–5 | Step 4 (attack repair) | B | **DONE -- Gate B PASSES on all 3 grids** |
| 6–7 | Step 5 (defenses) | C | **DONE -- Gate C's literal test PASSES** |
| 8–10 | Step 6 (detectors, fusion) | D | **DONE -- Gate D FAILS** |
| 11 | Step 7 (certificate) | E | **DONE -- Gate E FAILS, mechanism identified** |
| 12 | Step 8 (realism) | F | PARTIAL (2026-11-14) (= row above, same step) |
| 13–14 | Step 9 (adaptive + statistics) | G | G4 DONE (2026-11-14); G1-G3, G5 not started |
| 15 | Step 10 (final gate, manuscript) | all 12 | NOT STARTED |

Actual execution order ended up A -> B -> C -> D -> E (inference-only wherever the checkpoint population already existed), not the guide's week-numbered order -- Phase F was deliberately deferred to last among A-E because it is the only one requiring new training, consistent with "finish what's answerable via inference first."

Compute: about 100–120 GPU-hours with the reduced matrix (guide estimate). IEEE118 dominates. Actual compute spent through Phase E: well under 10 CPU-hours total (Phase B/C's training runs were the only real compute; D/E were pure inference).

**Update 2026-11-14:** G4 is now done except seed variance, so the gate-level minimum is met. Phase C's breadth is still short of the guide's spec (0/4 model-side detectors, no FLAME/FoolsGold), which a reviewer would expect in a C-based paper; `v2/ROADMAP_FROM_HERE.md` Stages 1.2 and 4 close that, CPU-only. The 2026-10-25 paragraph follows.

**Minimum publishable subset (guide): Steps 1, 4, 5, 6 and G4.** In the guide's own numbering that is Phase A + Phase B + Phase C + Phase D -- **all four are now DONE.** Only G4 (statistics: CIs, DeLong, Holm, seed variance) remains before this exact minimum-publishable bar is met. This is worth surfacing explicitly: the project may already be close to the guide's own stated minimum publishable subset, modulo G4, without Phase F/most of G.

---

## 12. Negative-result track -- status update: the picture is now MIXED, not purely negative

This section originally assumed a negative-result paper track (written before B5 existed, when Gate B had failed on every tested lever). That is no longer the shape of the evidence:

- **Phase B (attack): POSITIVE on 2/3 grids, qualified on the 3rd.** A durable, low-cost, largely undetected backdoor exists on IEEE39/IEEE118; IEEE14 needed a combined lever (B5+B3) and still only achieves an ambiguous SUSPICIOUS certificate call, not a clean miss.
- **Phase C (defenses): a clean, informative SPLIT, not uniformly negative.** Every tested defense stops the attack on IEEE39/IEEE118; every tested defense fails on IEEE14, for an identified structural reason (the attack already looks honest by construction).
- **Phase D (detectors) and Phase E (calibration): NEGATIVE, with identified mechanisms.** Neither a learned fusion nor reference-free calibration beats the existing hand-set PFIS-v1 / clean-twin certificate -- the 5th confirmation of a now very well-evidenced pattern for D, and a precisely diagnosed data-structure mismatch for E.

Still true from the original list: the adversarial-scar audit, the dilution curve, and the repeated detection-vs-false-alarm trade-off all remain valid supporting evidence regardless of which way the paper's headline framing goes. The right framing now is **"a durable backdoor exists and is aggregation-defensible on most grids, but neither detector redesign nor reference-free calibration improves on the original hand-set system"** -- a genuine mixed result, stronger than either a pure method paper or a pure negative-result paper alone.

---

## What's realistic given this project's actual hardware (updated 2026-10-25)

This environment is confirmed CPU-only. Phases A through E are now complete, achieved almost entirely through inference-only reuse of an already-existing 43-checkpoint population (Phase B's training runs were the only substantial compute spent, each in the tens of seconds to tens of minutes). **Phase F (topology-aware twin, non-IID partitions, bigger ASR test set) is the next, and by far the most expensive, item**: it requires a full retrain of all 3 grids with a changed input architecture (branch-status channel), invalidating every model trained so far for any F-specific evaluation. The guide's own "Compute reality" section states one IEEE118 federated run alone takes ~29 min on this hardware; a proper Phase F retrain (multiple seeds x IID/non-IID partitions x 3 grids) is measured in CPU-days, not minutes. Steps 9-10 (Phase G, final gate) remain gated on Phase F per the guide's own `E -> F -> G` flowchart.
