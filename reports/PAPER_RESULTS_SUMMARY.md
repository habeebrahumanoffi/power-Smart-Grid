# Paper Results Summary — Evidence Package

Not a paper draft. This is the evidence package for later paper writing: candidate abstract, contributions, headline numbers, and figure/limitation recommendations, all traced to `reports/FINAL_RESEARCH_REPORT.md` and the Phase 1-9 reports it consolidates.

## Candidate Abstract (187 words)

Physics-informed neural networks (PINNs) are increasingly proposed as digital twins for power-grid state estimation, and federated learning is the natural cross-utility training paradigm — but it opens a model-poisoning attack surface that classical bad-data detection, built to audit measurements rather than models, cannot see. We present PhysBDD, a ground-truth-free, physics-residual integrity auditor for federated PINN digital twins, evaluated on IEEE 14/39/118-bus grids. A trigger-gated backdoor attack installs mid-training (peak ASR 0.35-0.82) but erodes under honest-majority FedAvg. PhysBDD's fused score tracks attack strength (AUROC 0.646-0.857) and beats a re-pointed classical-BDD baseline on IEEE14. A physics-aware adaptive attacker that also minimizes its own residual produces a grid-dependent outcome: it backfires on IEEE14, has no effect on IEEE39, and genuinely defeats detection on IEEE118 (AUROC collapses to chance, 0.497). Evidence-driven retuning — first a global fix confirmed by two independent methodologies, then an IEEE118-specific fix targeting a newly-identified anti-correlated detector component — improves IEEE118's worst case to 0.550 AUROC, a real but incomplete improvement traced to measured signal-dilution and component-failure mechanisms rather than assumed.

## Key Contributions (6)

1. Ground-truth-free physics-residual fusion (D1-D4 → PFIS → Certificate) for auditing federated PINN model integrity, not measurements.
2. Empirical demonstration that a constrain-and-scale backdoor erodes under honest-majority FedAvg without additional defense (Phase 4).
3. A physics-aware adaptive attacker (evasion loss term distinct from the base physics loss) showing detector robustness is grid-dependent, not uniform (Phase 7).
4. Two independent, convergent retuning methodologies (leave-one-out ablation, held-out weight search) agreeing on the same net-negative component (Phase 6.2, Phase 8).
5. A root-cause investigation methodology that traces a detection gap to measured mechanisms (aggregation dilution across bus count, component score inversion) rather than reporting an unexplained weak number (Phase 9).
6. A full validation-gate chain (24/24 → 29/29 → 19/19 → 85/85 → 38/38 → 44/44, Phases 3-9) with zero regressions across 10 phases of additive development.

## Headline Numerical Findings (9)

1. PINN beats RF/SVR on prediction error AND physics residual, every grid, p<1e-30 (Wilcoxon, paired, `reports/phase1/statistical_tests.json`).
2. Federated PINN within ΔR²≤0.02 of centralized on all 3 grids.
3. Backdoor peak ASR 0.82 (IEEE14) / 0.44 (IEEE39) / 0.35 (IEEE118); final-round ASR ≈0 on all three.
4. PhysBDD AUROC 0.857/0.599/0.646 (IEEE14/39/118), tracking attack strength exactly.
5. D3's ground-truth-free localization recovers IEEE14's true target bus + trigger corridor exactly (IoU=1.0).
6. Adaptive attacker: IEEE118 AUROC collapses 0.646→0.497 (chance) at mu=1.0 while peak ASR rises to 0.75-0.90.
7. Global PFIS retuning (Drop_D2): macro test AUROC 0.702→0.721, wins all 3 grids + all 15 adaptive checkpoints.
8. IEEE118-specific retuning (Drop_D2+D4): AUROC 0.497→0.550 at mu=1.0, out-of-sample-validated on all 5 Phase-7 mu values.
9. Detection overhead: 0.23-3.0ms/sample, 219KB-1.2MB models — negligible relative to training cost.

## Final Comparison Table (condensed)

| Grid | PINN R² | Fed. R² | Peak ASR | PhysBDD AUROC | Adaptive AUROC (mu=1.0) | Best Retuned AUROC (mu=1.0) |
|---|---|---|---|---|---|---|
| IEEE14 | 0.9996 | 0.9935 | 0.82 | 0.857 | 0.906 (backfired) | 0.911 (global) |
| IEEE39 | 0.9942 | 0.9892 | 0.44 | 0.599 | 0.601 (no effect) | 0.620 (global) |
| IEEE118 | 0.9886 | 0.9682 | 0.35 | 0.646 | 0.497 (chance) | 0.550 (IEEE118-specific) |

Full tables: `reports/final/final_tables/table1..table9.csv`.

## Strongest Figure Recommendations

1. `fig05_adaptive_asr_vs_auroc_ieee14.png` — the core research finding (grid-dependent adaptive-attack effect) in one panel.
2. `fig13_ieee118_phase9_result.png` — before/after IEEE118 fix, out-of-sample.
3. `fig08_ieee14_39_118_comparison.png` — cross-grid summary at the strongest attack.
4. `fig01_system_architecture.png` — for the paper's system-overview figure.
5. `fig06_d1_d4_ablation.png` — motivates the retuning story.

## Strongest Limitation to Foreground

IEEE118 remains under-defended against the strongest adaptive attacker even after two rounds of evidence-driven retuning (0.550 AUROC, well short of IEEE14's 0.86-0.91) — report this directly rather than letting the global-retuning success (Phase 8) overshadow it.

## Strongest Future-Work Direction

Mechanistic investigation of WHY D4 (trigger-recovery scan) inverts on IEEE118 specifically (Phase 9 measured but did not explain this) — the most likely path to actually closing the gap rather than continuing to down-weight the failing component.

## Final PFIS and Certificate Decision

*Addendum — source of truth: `reports/certificate_recalibration/` (36/36 gate) and `reports/final_certificate/` (41/41 gate).*

- **v1 vs v2**: PFIS-v2 (Drop_D2 retuned) beats PFIS-v1 (original) on AUROC/PR-AUC/F1 on every grid and every evaluated attack (basic + all 5 adaptive mu) — a genuine score-quality improvement. But v2 roughly doubles the false-positive rate under legitimate high-load stress (N-1 proxy), worst on IEEE118 (5.3%→13.2%).
- **Threshold-sweep finding**: a stricter v2 threshold CAN match v1's N-1 false-positive rate, but only by collapsing v2's detection (TPR 0.081) below v1's own baseline (0.233) — the trade-off is not fixable by recalibration alone.
- **Final selected version**: **PFIS-v1**, deployed as the operational default (`physbdd/pfis_version.py:PFIS_VERSION="v1"`). PFIS-v2 is retained as an explicitly documented, evaluated, high-sensitivity research variant — not deployed.
- **Main detection result**: v2's AUROC advantage is real and consistent (confirmed stable across 5 independent val/test split seeds), but doesn't translate into a different model-level TRUSTED/SUSPICIOUS/POISONED certificate verdict — identical between v1/v2 on all 21 evaluated models.
- **N-1/FPR trade-off**: the deciding factor against v2 — false-alarm cost under legitimate stress outweighed its ranking-quality gain, per a decision rule fixed before the evidence was reviewed.
- **IEEE118 limitation**: unresolved — it is simultaneously where v2's detection gain is real AND where its false-alarm cost is worst, consistent with Phase 9's finding that IEEE118 is structurally the hardest grid for this defense.
- **Final deployment status**: **PFIS-v1 is live in `physbdd/pfis_version.py`. Certificate/PFIS work is complete; no further recalibration planned.**

## Scale-Aware PhysBDD Experimental Finding

*Addendum — source of truth: `experiments/scale_aware_physbdd/` (47/47 gate), isolated experimental branch, not deployed.*

1. **Why performed**: to test whether IEEE118's detection gap could be closed by scale-aware residual features (quantile, distributed-residual entropy, grid-size normalization) rather than by re-weighting the existing detectors, applying the same N-1-FPR operational constraint used in the PFIS-v1/v2 decision — AUROC improvement alone was not treated as success.
2. **IEEE39 improvement**: at a 2%-target calibration threshold, TPR rose 0.083→0.167 **and** N-1 FPR fell 0.067→0.044 — a genuine, simultaneous win on both axes.
3. **IEEE118 negative result**: N-1 FPR could not be brought below 0.105 at any tested threshold (vs. v1's 0.053) — even at zero retained attack detection. Decisive failure, not a tuning shortfall.
4. **D3 full-population caveat**: D3 alone reached ~0.70 AUROC on IEEE118, but on the **full 375-sample population**, not the 50/50 validation/test split used for the v1/v2 numbers above — the two are not directly comparable and should not be merged.
5. **Final non-deployment decision**: not adopted. PFIS-v1 remains deployed; the scale-aware variant stays experimental; IEEE118 remains an evidenced, acknowledged limitation.

## PhysBDD v1.5 — Bounded Robustness Experiments

*Addendum — source of truth: `experiments/physbdd_v15/` (46/46 gate), isolated, no retraining.*

1. **Why performed**: five further low-cost mechanisms tested in isolation (certificate KS-distribution-shift recalibration, Gini/participation-ratio features, adaptive-K D3, graph-aware D3 localization, complementarity fusion) — all inference-only on already-trained checkpoints.
2. **Certificate**: a random-split KS null reaches POISONED on all 6 poisoned IEEE14 conditions (original certificate never does) but false-alarms on legitimate high-load data on IEEE14/39; a load-stratified null fixes the false alarm but removes almost all detection.
3. **New features**: Gini and participation ratio never beat D1/D3 individually across 18 grid x condition combinations — better than the already-rejected entropy feature, not production-competitive.
4. **Adaptive-K / graph-aware D3**: no meaningful AUROC gain from adaptive-K despite IEEE118 needing K~=28-29 to capture 80-90% residual mass (reconfirms Phase 9 dilution); graph-aware 1-hop expansion makes localization worse on all 3 grids.
5. **Outcome B**: useful findings, no deployment. Only genuine win: IEEE39 complementarity combo (0.690 vs. 0.641/0.656). PFIS-v1 remains deployed, unchanged. Four independent mechanisms (PFIS-v2, scale-aware, v1.5's features, v1.5's certificate) now converge on the same IEEE118/IEEE14 detection-vs-false-alarm trade-off.

## Threat-Model Distinction: Trigger-Conditioned Anomaly vs. Successful Backdoor

*Addendum — source of truth: `experiments/phase_b_core/` and `reports/phase_b_core/` (68/68 gate).*

1. **The distinction**: every PhysBDD result in this paper uses `test_trigger_mask` (trigger INPUT condition) as ground truth, not ASR (successful TARGET output). Since final-round ASR erodes to ~0 everywhere (Phase 4), existing results mean "detects trigger-conditioned physics anomalies," not "detects an actively successful backdoor."
2. **Phase-B Core test**: does late-round-only attack injection (rounds 80-99 of 100) let the backdoor survive to the final checkpoint? 12 runs (3 grids x 4 lambda_bd), all succeeded.
3. **Result: RED (pre-registered)**: max final-ASR lift over the every-round baseline was 0.033/0.021/0.024 (IEEE14/39/118) — nowhere near the 0.4 GREEN bar. The attack installs substantial transient peak ASR (up to 0.767 on IEEE39, 0.575 on IEEE118) but does not survive to the final checkpoint on any grid.
4. **Mechanism**: on `ieee118_lambda100`, ASR hits 0.575 on the first attack round then collapses to ~0 by the very next round — one FedAvg aggregation with 4 honest clients is sufficient to erase it under the current unclipped `scale_gamma` convention. Sharper than "erodes under continued training": erosion is round-level for this tested configuration, not a 20-round drift.
5. **Grid-qualified scar evidence**: trigger-conditioned PFIS elevation despite ASR~=0 is strong and consistent on IEEE14 (certificate POISONED on all 4 lambda_bd despite zero ASR), weak on IEEE39, weak-to-absent on IEEE118 (D4 never coherent there, consistent with Phase 9). Not a uniform cross-grid finding.
6. **2x2 confirmation**: across all 12 runs, 0-2 of 42-61 triggered samples per run ever achieve the target — almost all triggered samples are "trigger present, target not attained," which is the population the scar evidence above actually describes.
7. **Decision discipline**: RED means stop — no attack refinements, no topology-aware twin, no full v2 on this evidence. Preserved finding: late-round single-client poisoning does not survive honest-majority FedAvg at the tested scales under the existing attack mechanism.
8. **Paired, confound-controlled scar audit (final pass)**: operating-condition identity verified at the code-path level (both clean and attacked pipelines load `X_test` from one hash-stable static file) plus `y_true` equality. d_i = R_attacked,i - R_clean,i on identical indices: sign test (primary, direction, no symmetry assumption), descriptive bootstrap CI (magnitude), null-centered studentized bootstrap test (mean significance; Davison-Hinkley (b+1)/(n_boot+1) estimator -- reported p=5.00e-05 is the minimum attainable estimate at 20,000 resamples, not a claim of a lower true bound; 0 degenerate resamples across all 24 configs; independently seeded per call). **Group B** (Holm, m=12): 12/12 significant by sign test and 12/12 by mean test -- IEEE39 lambda_bd=10's mean test is significant-but-borderline (p=0.049, close to the 0.05 threshold under a Monte Carlo procedure; reported as such, not reclassified as non-significant). **Group D** (separate m=12 family; pooled-24 check changes no call): 10/12 significant and scar-consistent; IEEE118 lambda_bd=10 a clean null; IEEE39 lambda_bd=10 is an **outlier-sensitive negative mean effect** (sign test: no asymmetry, 185/217; mean test: significant negative) -- trimmed-mean sensitivity analysis shows the effect shrinking under 5/10/20% trims (-0.029 -> -0.019 -> -0.015 -> -0.011, all CIs below zero) but not vanishing; top 10% of samples carry 54.6% of the negative mass. Effect size stays grid-ordered (IEEE14 >> IEEE39 > IEEE118) across every correction applied through this audit's revisions. Plausible, data-supported explanation (not proof) for why the certificate (point 5) classifies POISONED only on IEEE14: shift magnitude, not mere detectability, is far larger there. Zero new training; one frozen clean reference model per grid; known trigger definition assumed. Does not alter the RED verdict (point 3); a POISONED classification should not be read as proof of successful backdoor behavior.
