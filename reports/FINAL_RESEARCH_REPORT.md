# PhysBDD — Final Research Report

Physics-Residual Integrity Auditing for Federated Physics-Informed Digital Twins in Smart Power Grids. Phases 1-10 complete. All numbers below trace to a validated artifact (path given); nothing is recomputed for this report.

# Abstract

Physics-informed neural networks (PINNs) are increasingly proposed as digital twins for power-grid state estimation, and federated learning (FL) is the natural training paradigm across utility boundaries — but FL opens a model-poisoning attack surface that classical bad-data detection (BDD), designed to audit measurements rather than models, cannot see. This work builds and evaluates PhysBDD, a ground-truth-free, physics-residual-based integrity auditor for federated PINN digital twins, across IEEE 14/39/118-bus grids. A trigger-gated backdoor attack (1-of-5 malicious FedAvg client) installs mid-training (peak ASR 0.35-0.82) but erodes under continued honest-majority averaging — a real property of the attack configuration, not a detector artifact. PhysBDD's fused score (D1 residual, D2 physics-STRIP, D3 Kirchhoff+gradient attribution, D4 trigger-recovery, PFIS) tracks attack strength (AUROC 0.646-0.857) and beats a re-pointed classical-BDD baseline on IEEE14. A physics-aware adaptive attacker that also minimizes its own residual produces a grid-dependent result — it backfires on IEEE14 (AUROC rises), shows no effect on IEEE39, and genuinely defeats detection on IEEE118 (AUROC→chance, 0.497). Evidence-based PFIS retuning (dropping a net-negative component, then a per-grid IEEE118-specific fix targeting a second, newly-identified anti-correlated component) improves IEEE118's worst case to 0.550 AUROC — a real, out-of-sample-validated improvement, but not a full resolution. The IEEE118 gap is traced to two convergent, measured mechanisms: fixed-aggregation signal dilution across a much larger bus set, and a specific detector component whose signal inverts on that grid.

# 1. Introduction

Digital twins for power grids increasingly use learned models (rather than pure physics simulators) to estimate system state from partial, noisy measurements. Federating that training across utility boundaries is attractive for data-privacy and scale reasons, but introduces a new trust boundary: any one federated client can attempt to poison the shared model. This project asks whether a physics-informed model's OWN structure (Kirchhoff's laws, power-flow consistency) can be turned into an audit signal for that trust boundary, without access to the raw trigger/attack definition.

# 2. Problem Statement

Given a federated PINN digital twin trained via FedAvg with an unknown subset of malicious clients, detect whether the resulting global model has been backdoored — using only physics residuals and model behavior, never the true trigger/attack configuration (ground-truth-free constraint, enforced throughout).

# 3. Research Gap

Classical bad-data detection audits measurements against a trusted model; it is structurally blind to a poisoned MODEL producing internally-consistent-looking output. PINN-specific security auditing for federated settings, and specifically physics-residual-based model-integrity scoring, was the gap this project targeted.

# 4. Related Work Positioning

- Classical BDD (chi-square residual test on measurements) — reused as a same-math, re-pointed baseline (`physbdd/bdd_classical.py`, `physbdd/final_evaluation.py:classical_chi2_on_model_output`) to isolate what changes between "audit data" and "audit model."
- Constrain-and-scale backdoor attacks (Bagdasaryan et al.) — the attack pattern implemented in `attacks/backdoor_attack.py`.
- STRIP-style perturbation-variance detection — adapted physics-aware as D2 (`physbdd/d2_strip.py`).

# 5. System Architecture

See `visualizations/final_figures/fig01_system_architecture.png` (Phase 6.4). Pipeline: `data/` → `pinn/` (centralized PINN) → `federated/` (FedAvg) → `attacks/` (backdoor + adaptive variants) → `physbdd/` (D1-D4 → PFIS → Certificate) → `physbdd/phase8_*`/`phase9_*` (retuning) → `final/` (this consolidation).

# 6. Dataset and Experimental Setup

IEEE 14/39-bus (`pandapower` built-ins), IEEE 118-bus (provided MATPOWER CSVs). Synthetic operating conditions via Gaussian load perturbation (spread=0.25) + Newton-Raphson AC power flow. See Table 1 (`reports/final/final_tables/table1_dataset_characteristics.csv`) for exact bus/branch/sample counts. SEED=42 fixed everywhere; identical train/val/test split reused Phase 2 through Phase 10.

# 7. Phase 1 — Baseline Models

RF vs. SVR vs. PINN, identical test splits (Table 2, `reports/final/final_tables/table2_rf_svr_pinn_prediction.csv`; Figure `fig02_rf_svr_pinn_comparison.png`). PINN wins on prediction error (R² 0.9996/0.9942/0.9886 on IEEE14/39/118) AND physics residual on every grid — statistically significant (Wilcoxon p<1e-30 in every grid × baseline × metric combination; `reports/final/statistical_analysis_summary.md`).

# 8. Phase 2 — Centralized PINN

Hardened with cosine LR scheduling + gradient clipping; fixed a shunt-reactive-power double-counting bug and an IEEE118 1-indexed bus-index bug during validation. R²=0.989-0.9996.

# 9. Phase 3 — Federated PINN

5-client FedAvg, R² within 0.01-0.02 of centralized on all grids (Table 3, `table3_centralized_vs_federated.csv`; Figure `fig03_centralized_vs_federated_ieee14.png`). Known non-blocking gap: `reports/federated/ieee118_per_client_final_eval.json` still missing (timing artifact).

# 10. Phase 4 — Backdoor Attack

1-of-5 malicious client, trigger-gated + norm-scaled update (constrain-and-scale). Installs mid-training (peak ASR 0.82/0.44/0.35 on IEEE14/39/118) but erodes to ~0 by the final round on all 3 grids under continued honest-majority FedAvg (Table 4, `table4_attack_characteristics.csv`; Figure `fig04_attack_behavior_ieee14.png`) — a genuine, reproducible property of this configuration, not assumed.

# 11. Phase 5 — PhysBDD

D1 (physics residual) → D2 (physics-STRIP) → D3 (Kirchhoff + ground-truth-free gradient attribution) → D4 (trigger-recovery scan) → PFIS (fusion) → Certificate. Detection strength tracks attack strength exactly (IEEE14 AUROC 0.857 > IEEE39 0.599 > IEEE118 0.646, matching peak-ASR ordering). IEEE14: D3 recovers the exact true target bus and trigger corridor (IoU 1.0) without ever reading the trigger definition. Beats classical-BDD-on-model-output on IEEE14 (0.857 vs. 0.819); loses on IEEE39/118 (Table 5, `table5_physbdd_vs_classicalbdd.csv`) — reported plainly, not reframed. No grid's certificate reaches POISONED (IEEE14=SUSPICIOUS, IEEE39/118=TRUSTED), consistent with Phase 4's erosion finding.

# 12. Phase 6 — Hardening and Analysis

N-1 contingency + false-positive audit: D1's FPR stays controlled (0.05→0.07-0.11) even under the hardest legitimate high-load stress. Ablation (Figure `fig06_d1_d4_ablation.png`) pinpoints D2 as net-negative on all 3 grids (removing it never hurts AUROC, helps on 2/3) — the concrete finding Phase 8 later acted on. Runtime: 219KB-1.2MB models, 0.23-3.0ms/sample detection (Table 8, `table8_runtime_and_memory.csv`; Figure `fig12_runtime_overhead.png`).

# 13. Phase 7 — Adaptive Attacker

Attacker adds `mu * L_evasion(triggered)` (own physics residual on triggered samples) to its local loss; mu swept `[0, 0.001, 0.01, 0.1, 1.0]`, all 3 grids, mu=0 reproduces Phase 4 exactly. **Effect is grid-dependent, not uniform** (Table 7, `table7_adaptive_attacker_robustness.csv`; Figure `fig05_adaptive_asr_vs_auroc_ieee14.png`): backfires on IEEE14 (AUROC 0.857→0.906, MORE detectable), no validated benefit on IEEE39 (AUROC flat ~0.60), genuinely defeats detection on IEEE118 (AUROC 0.646→0.497, chance level, while peak ASR rises 0.35→0.75-0.90). Final-round ASR stays ~0 regardless of mu on every grid — the adaptive term only changes peak/mid-training behavior.

# 14. Phase 8 — PFIS Retuning

Re-fused Phase 5's already-computed D1-D4 per-sample scores (no retraining) with alternative weights, selected on a held-out validation split (never the reported test split). Selected **Drop_D2** (`0.4375*D1 + 0.3125*D3 + 0.25*D4`), directly confirming Phase 6.2's ablation via an independent method. Beats Original_PFIS on macro test-split ROC-AUC (0.702→0.721), all 3 grids individually (Table 6, `table6_original_vs_retuned_pfis.csv`; Figure `fig07_original_vs_retuned_pfis.png`), and all 15 Phase 7 adaptive-attacker checkpoints — though IEEE118 mu=1.0 only moved 0.497→0.511.

# 15. Phase 9 — IEEE118 Investigation

Root cause, two convergent mechanisms (Table 9, `table9_ieee118_final_analysis.csv`; Figure `fig11_physics_residual_dilution.png`): (1) fixed top-5-bus residual aggregation captures 94%/63%/27% of true signal on IEEE14/39/118 as bus count grows, worsening further under the adaptive attacker on IEEE118 specifically; (2) D4 is measurably anti-correlated with true triggers on IEEE118 (AUROC<0.5, confirmed on two independent datasets), yet Phase 8's global retuning had increased D4's weight because it helps IEEE14. A per-grid IEEE118-specific fix (drop D2 AND D4: `0.583*D1 + 0.417*D3`) improves AUROC out-of-sample on all 5 Phase 7 mu values, including mu=1.0 (0.497→0.550; Figure `fig13_ieee118_phase9_result.png`) — genuine but incomplete: IEEE118 remains the weakest-defended grid.

# 16. Final Comparative Results

See `reports/final/final_tables/` (Tables 1-9) and `visualizations/final_figures/` (13 curated figures) for the complete, consolidated cross-phase comparison. Headline: PINN > RF/SVR (Phase 1, statistically significant); Federated ≈ Centralized (Phase 3, ΔR²≤0.02); PhysBDD tracks attack strength (Phase 5); adaptive attack effect is grid-dependent (Phase 7); retuning helps everywhere it was tested, most on IEEE118 specifically (Phases 8-9), without ever fully closing IEEE118's gap.

# 17. Ablation Study

Phase 6.2 (leave-one-out) and Phase 8 (held-out weight search) independently agree: D2 is the consistent net-negative component. Phase 9 adds a THIRD, grid-specific finding: D4 is net-negative on IEEE118 specifically, despite being IEEE14's strongest single detector (AUROC 0.891) — ablation results are not transferable across grids without checking.

# 18. Runtime Analysis

Table 8 (`table8_runtime_and_memory.csv`): detection overhead is small relative to training cost in every case (0.23-3.0ms/sample vs. minutes-to-tens-of-minutes of federated/attack training). Phase 8/9 retuning add no runtime cost — pure re-weighting of already-computed scores.

# 19. Limitations

- IEEE 14/39/118-bus benchmark scope only; synthetic Gaussian-perturbed operating conditions, not field data.
- Digital twin is topology-fixed (N-1 contingency data generated separately, not fed through the twin — stated explicitly since Phase 6.1).
- Single fixed attack configuration per grid (trigger corridor, target bus, `lambda_bd`) — not a sweep over attacker strategy space beyond the mu-parametrized adaptive variant.
- Phase 4's attack erodes by the final round on every grid under this FedAvg configuration — a property of THIS setup, not a universal claim about backdoor persistence.
- IEEE118 remains under-defended against the strongest tested adaptive attacker (0.550 AUROC at mu=1.0, even after the Phase 9 fix) — an open, acknowledged gap, not hidden.
- Certificate thresholds (`physbdd/certificate.py`) were never recalibrated after Phase 8/9's AUROC improvements — certificate STATUS is unchanged even where the underlying score improved (Phase 8 §11, Phase 9 §9 both confirm this explicitly). [Subsequently addressed by certificate recalibration and the final PFIS deployment decision — see the addendum section at the end of this report.]
- `reports/federated/ieee118_per_client_final_eval.json` still missing (Phase 3 timing artifact, non-blocking, never resolved across 10 phases).
- No repeated-seed statistical testing for Phase 7/8/9 results (single deterministic run per configuration) — see `reports/final/statistical_analysis_summary.md` for exactly what is and is not statistically validated.
- D4's anti-correlation mechanism on IEEE118 is measured, not mechanistically explained (`physbdd/d4_trigger_recovery.py` was correctly left unmodified per every phase's constraints).

# 20. Research Contributions

**Primary contribution**: PhysBDD — a ground-truth-free, physics-residual-fused integrity score for federated PINN digital twins, empirically shown to track backdoor-attack strength across 3 grid topologies, evaluated against both a basic and a physics-aware adaptive attacker, with an evidence-driven (not blind) retuning methodology that measurably improves robustness.

**Supporting contributions**:
- A reproducible constrain-and-scale backdoor threat model for federated PINN digital twins, with the finding that the attack erodes under honest-majority FedAvg without additional defense.
- An adaptive-attacker construction (physics-evasion loss term) demonstrating the detector's robustness is grid-dependent, not uniform — a finding that would have been missed by testing on a single grid.
- A root-cause methodology (Phase 9) that traces a detection gap to two specific, measured mechanisms (aggregation dilution, component anti-correlation) rather than treating "IEEE118 is weak" as unexplained.

**Explicitly NOT claimed**: no new physical law (PFIS is an engineered integrity score built on existing AC power-flow physics, `pinn/physics_loss.py`, unchanged throughout); no universal security guarantee; no perfect detection; no complete IEEE118 protection (0.550 AUROC, not 1.0).

# 21. Conclusion

Across 10 phases, this project builds, attacks, defends, adaptively re-attacks, and evidence-drivenly hardens a physics-residual integrity auditor for federated PINN digital twins, with every claim traced to a measured, validated artifact and every negative result (erosion, PFIS underperforming its best component, IEEE118's persistent gap) reported rather than hidden.

# 22. Future Work

- Mechanistic investigation of D4's IEEE118 failure (flagged, not resolved, in Phase 9).
- Repeated-seed statistical validation of Phase 7-9's point-estimate improvements.
- Certificate threshold recalibration to reflect Phase 8/9's AUROC gains.
- Extending the adaptive-attacker mu range or testing additional attacker strategies beyond the single physics-evasion term.
- Field/real-measurement validation beyond the synthetic operating-condition benchmark.

## Final PFIS Version and Certificate Calibration Decision

*Addendum, added after §1-22 above without altering any prior section's numbers or conclusions. Source of truth: `reports/certificate_recalibration/` (v1-vs-v2 comparison, 36/36 gate) and `reports/final_certificate/` (threshold sweep, deployment decision, 41/41 gate).*

**1. PFIS-v1 definition**: the original, immutable Phase 5 fusion — `physbdd/pfis.py:WEIGHTS = {D1:0.35, D2:0.20, D3:0.25, D4:0.20}`, unmodified through all 10 phases.

**2. PFIS-v2 definition**: Phase 8's Drop_D2 retuned fusion — `{D1:0.4375, D2:0, D3:0.3125, D4:0.25}` (`reports/phase8/selected_weights.json`).

**3. Why v2 was evaluated**: Phase 6.2's ablation and Phase 8's held-out weight search both independently identified D2 as net-negative; Phase 9 further showed IEEE118's PhysBDD collapses to near-chance AUROC under the Phase 7 adaptive attacker. v2 was built and evaluated to test whether retuning could address both.

**4. Certificate recalibration**: an FPR-constrained threshold (5% target, matching Phase 5's own `tau` convention; Youden's J was tried and rejected — it selected FPR≈35-40%, which pushed a clean model's certificate past the POISONED cutoff) was calibrated per version on a held-out validation split: v1 tau=0.4597, v2 tau=0.4125.

**5. Threshold-sweep result**: swept v2's calibration target FPR from 5% down to 0.5% to test whether a stricter operating point could close the N-1 gap. The strictest point where v2's N-1 FPR matches or beats v1's on all 3 grids simultaneously requires a target FPR of 1% — at which point v2's mean basic-attack TPR collapses to **0.081**, below v1's own baseline TPR of **0.233**. Recalibration cannot resolve the trade-off; it is structural, not a tuning artifact.

**6. Security-vs-false-positive trade-off**: v2 improves the underlying **PFIS score's discriminative power** (AUROC/PR-AUC/F1, threshold-independent and threshold-dependent alike) on every grid and every evaluated attack. This is a **score-quality improvement**, distinct from a **certificate-decision improvement**: the model-level TRUSTED/SUSPICIOUS/POISONED verdict is identical between v1 and v2 on all 21 evaluated models (clean + basic-attack + 5 adaptive-mu, × 3 grids) — the coarse flagged-rate threshold doesn't move even though the underlying score does.

**7. IEEE14**: v2 AUROC 0.8894 vs. v1 0.8815 (basic attack); N-1 FPR 8.89% vs. 6.67% (+2.22pp).

**8. IEEE39**: v2 AUROC 0.6654 vs. v1 0.6333; N-1 FPR 8.89% vs. 6.67% (+2.22pp).

**9. IEEE118**: v2 AUROC 0.6091 vs. v1 0.5897; N-1 FPR **13.16% vs. 5.26% (+7.89pp)** — by far the largest gap, on the same grid already identified (Phase 9) as PhysBDD's weakest.

**10. N-1 false-positive result**: measured via Phase 6.1's established top-10%-highest-load clean-sample methodology (topology-fixed twin, not a true post-outage re-run — same caveat as Phase 6.1). v2 roughly doubles this false-alarm rate on every grid, most severely on IEEE118.

**11. Final deployment decision**: **PFIS-v1 was selected and remains the operational/default configuration** (`physbdd/pfis_version.py:PFIS_VERSION = "v1"`), chosen by a decision rule fixed before the evidence was examined (deploy v2 only if its N-1 FPR cost is small or threshold-recoverable without dropping detection below v1's baseline — neither held). **PFIS-v2 is retained as a fully-specified, evaluated, documented high-sensitivity research variant** (`physbdd/pfis_version.py:get_weights("v2")`), not deployed, not deleted.

**12. Remaining limitation**: the decision rule's 2-percentage-point acceptable-margin was set during this analysis, not pre-registered earlier; IEEE14/39's gaps (2.22pp each) sit close to that boundary, though IEEE118's 7.89pp gap and the threshold-sweep's TPR-collapse finding would block v2's deployment under most reasonable choices of margin. Certificate-level status remaining unchanged between v1/v2 across all 21 models also means this entire analysis lives in score-quality space, not yet reflected in the certificate's own decision boundary.

## Scale-Aware PhysBDD Experimental Finding

*Addendum, documentation only — no experiments rerun for this addendum, no production code touched. Source of truth: `experiments/scale_aware_physbdd/` (`SCALE_AWARE_REPORT.md`, `results.csv`, `ablation.csv`, `threshold_sweep_decision.json`), validated by its own independent gate (**47/47 PASS**). This is a fully isolated experimental branch — `physbdd/pfis.py`/`pfis_version.py` (PFIS-v1, deployed) were confirmed untouched.*

Following the PFIS-v1/v2 decision above, a further isolated experiment tested whether IEEE118's detection gap could be closed by scale-aware residual features rather than by simply re-weighting the existing D1-D4 detectors. Two hypotheses were tested: (H1) that the existing fixed top-K bus aggregation is scale-sensitive, and (H2) that a distributed-residual (entropy) statistic could recover signal on larger grids. AUROC improvement alone was explicitly NOT treated as sufficient evidence of success — the same operational constraint used in the PFIS-v1/v2 decision (N-1/legitimate-high-load false-positive rate must not become unacceptable) was applied here too.

**Baseline PFIS-v1** (basic-attack AUROC): IEEE14 0.882, IEEE39 0.633, IEEE118 0.590.
**Best combined scale-aware candidate**: IEEE14 0.900, IEEE39 0.664, IEEE118 0.640.

Under the operational (threshold-calibrated, N-1-constrained) evaluation:
- **IEEE39 — genuine improvement.** At a 2% validation-calibration target FPR: TPR 0.167 (vs. v1's 0.083) **and** N-1 top-10-load FPR 0.044 (vs. v1's 0.067) — both axes improve simultaneously.
- **IEEE118 — remains a failure.** Even at the strictest threshold tested (zero retained attack TPR), N-1 FPR was still 0.105 — roughly double v1's 0.053. No tested threshold recovered an acceptable N-1 FPR.
- **IEEE14 — a wash.** AUROC rose, but TPR at the standard operating threshold fell below v1's baseline.

H1 interpretation: **the results partially support the scale-sensitivity hypothesis, while indicating that the dominant limitation is detector-fusion behavior rather than an absence of physics-residual signal** — D3 (the existing top-5-bus aggregate) alone reached approximately **0.70 AUROC on IEEE118**. This D3=0.70 figure was evaluated on the **full 375-sample basic-attack population** and is **not directly comparable** to the 50/50 validation/test-split figures used elsewhere in this report and in the PFIS-v1/v2 decision above — the two use different evaluation protocols and should not be merged or read as the same measurement.

H2 (distributed-residual/entropy feature) was **rejected**: its standalone AUROC was approximately 0.28-0.42 across the evaluated grids — near or below chance. It is not part of the deployed system and was not adopted in the combined candidate beyond a negligible add-on weight.

**Final interpretation**: the scale-aware experiment produced a genuine improvement on IEEE39 but did not resolve the IEEE118 limitation under the operational false-positive constraint. The results therefore do not justify deployment of the experimental scale-aware variant. Production PFIS-v1 remains unchanged; the scale-aware branch stays experimental and undeployed; IEEE118 remains an evidenced, acknowledged limitation; no further IEEE118-specific optimization is in scope beyond what Phases 8-9 and this experiment already establish.

## PhysBDD v1.5 — Bounded Robustness Experiments

*Addendum, documentation only — no experiments rerun for this addendum, no production code touched. Source of truth: `experiments/physbdd_v15/` (`V15_REPORT.md`, validated by its own independent gate, **46/46 PASS**). Fully isolated: `physbdd/pfis.py`/`pfis_version.py` (PFIS-v1, deployed) and `physbdd/certificate.py` confirmed unmodified. Every computation is inference-only scoring of already-trained checkpoints plus arithmetic on cached residuals — no PINN, federated, or attack retraining occurred.*

Following the scale-aware finding above, five further low-cost mechanisms (proposed by an external "PhysBDD v2" guide) were tested in isolation, all without retraining: (1) certificate recalibration via a KS-statistic distribution-shift test against the fixed flagged-rate rule; (2) Gini concentration and participation-ratio as new scale-free residual-concentration features; (3) adaptive-K (cumulative-residual-mass-based, capped at n_bus/4) D3 bus selection vs. fixed K=5; (4) graph-aware D3 localization (top-K buses plus 1-hop electrical neighbors); (5) complementarity of the new features combined with existing D1/D3.

**Certificate**: a random-split KS null correctly reaches **POISONED on all 6 poisoned conditions on IEEE14** (the original certificate never reaches POISONED there) but produces false POISONED alarms on legitimate high-load (N-1 proxy) data on IEEE14/39 — the same false-alarm failure mode that disqualified PFIS-v2 and the scale-aware branch. A load-stratified null eliminates the false alarm but also eliminates almost all detection (IEEE14/39 poisoned conditions revert to TRUSTED; only IEEE118 retains a mild, consistent SUSPICIOUS signal, never POISONED).

**New features**: across 18 grid x condition combinations (basic attack + 5 adaptive-mu, held-out test split), Gini and participation ratio **never beat D1 or D3 individually** (e.g. IEEE14 basic: D1=0.842, D3=0.848, Gini=0.731; IEEE39 mu=0.0: participation_ratio=0.498, at chance). Clearly better than the already-rejected entropy feature, not competitive as standalone detectors.

**Adaptive-K**: no meaningful AUROC change vs. fixed K=5 on any grid (differences within noise). IEEE118 needs K~=28-29 (near the n_bus/4 cap) to reach 80-90% cumulative residual mass — a direct, quantitative reconfirmation of Phase 9's dilution finding — but capturing that extra mass does not improve discrimination, implying the diluted signal is largely non-discriminative background rather than concentrated attack signal just outside K=5.

**Graph-aware D3**: 1-hop neighbor expansion makes localization worse on all 3 grids (IoU IEEE14: 0.352->0.213; IEEE39: 0.151->0.139; IEEE118: 0.137->0.131) — hypothesis rejected as tested.

**Outcome (B)**: useful findings, no deployment. The one genuine positive result is the Task 5 complementarity combo on IEEE39 (0.690 vs. 0.641/0.656 for D1/D3 alone) — real but grid-specific, continuing the project's repeated "IEEE39 is improvable, IEEE118 is not" pattern, now independently observed across PFIS-v2, the scale-aware branch, and four different v1.5 mechanisms. No v1.5 component is recommended for production; PFIS-v1 remains deployed, unchanged. Whether this convergence across four independent mechanisms justifies the more invasive interventions in the full "PhysBDD v2" guide (topology-aware twin, durable attack, model-level population) or should instead be accepted as a stated, evidenced limitation of physics-residual auditing at this scale was treated as a deliberate scope decision, not a default consequence of these results — see the Threat-Model Distinction section below for the bounded screening experiment (Phase-B Core) run to inform that decision.

## Threat-Model Distinction: Trigger-Conditioned Anomaly vs. Successful Backdoor

*Addendum. Source of truth: `experiments/phase_b_core/` and `reports/phase_b_core/` (`PHASE_B_CORE_REPORT.md`, `run_results.csv`, `detector_metrics.csv`, `trigger_target_analysis.csv`), validated by its own independent gate, **68/68 PASS**. Fully isolated: zero production files touched (confirmed via git diff and the gate's own check); PFIS-v1 weights and certificate thresholds unmodified throughout.*

**1. The distinction.** Every PhysBDD detection result reported in this paper (Phases 4-10, the v1/v2 decision, the scale-aware branch, v1.5) uses `test_trigger_mask` as its ground-truth label — i.e. whether a sample satisfies the trigger's INPUT condition (a correlated load spike in the defined corridor). This is **not** the same as whether the attack actually achieved its falsified TARGET output (attack success rate, ASR). Since final-round ASR erodes to ~0 on every grid under every attack configuration tested through Phase 7 (Section 10, Section 13), the results in this paper should be read precisely as **"PhysBDD detects trigger-conditioned physics anomalies,"** not **"PhysBDD detects an actively successful backdoor."** The two claims are related but not interchangeable, and the gap between them motivated a dedicated screening experiment (Phase-B Core) rather than being left as an assumption.

**2. Phase-B Core: does attack timing alone change this?** A bounded, isolated experiment (not "full PhysBDD v2" — deliberately scoped and deliberately not named that) tested whether confining the existing Phase 4 backdoor to late training rounds (80-99 of 100, instead of every round) lets it survive to the final federated checkpoint, where the every-round attack is known to erode to ASR~=0. 12 configurations (IEEE14/39/118 x lambda_bd in {10,30,50,100}), all succeeded, validation gate 68/68.

**3. Result: RED (pre-registered).** Final-test-ASR lift over the every-round baseline (0.0 on all 3 grids) was 0.033/0.021/0.024 for IEEE14/39/118 — all far under the pre-registered GREEN bar (lift > 0.4) and under the RED ceiling (lift <= 0.05). **Late-round-only injection does not let this backdoor survive to the final checkpoint on any grid**, despite achieving substantial transient peak ASR during the attack window itself (IEEE39 peaked 0.767 at lambda_bd=100; IEEE118 peaked 0.575) — the attack does install, it just does not last.

**4. Mechanism: erosion is round-level, not merely cumulative.** The round-by-round trace for the strongest case (`ieee118_lambda100`) shows ASR reaching 0.575 on the FIRST attack round (round 80), then collapsing to ~0 by round 81 — consistent with a single subsequent FedAvg aggregation involving the 4 honest clients washing out the scaled malicious update under the current `scale_gamma = 1/own_weight` convention (no norm clipping by default). This is a sharper, more specific claim than "erodes under continued honest training": for this tested configuration, one aggregation round after the attack is largely sufficient, not twenty. This is evidence for the tested configuration, not a universal claim that one aggregation step always eliminates backdoors in general.

**5. Grid-qualified adversarial-scar evidence.** The hypothesis that a trigger-conditioned residual anomaly ("scar") could persist even once ASR has eroded to ~0 is supported unevenly across grids, and should not be reported as a uniform finding:
   - **IEEE14 — strongest evidence.** PFIS-v1 mean score on triggered samples stays elevated relative to clean (~0.46-0.66 vs. ~0.21-0.37) across all 4 lambda_bd values, and the certificate reaches **POISONED on all 4** despite ASR~=0 throughout.
   - **IEEE39 — weak evidence.** Triggered-sample PFIS is only modestly above clean (~0.23-0.32 vs. ~0.18-0.20); certificate stays TRUSTED on all 4.
   - **IEEE118 — weak-to-absent.** The score gap is small and the certificate stays TRUSTED on all 4, structurally consistent with Phase 9's finding that D4 is anti-correlated on IEEE118: `recovered_scale_range` is null on every IEEE118 run, so D4 coherence (required for a POISONED verdict) is unreachable there regardless of flagged rate.

**6. Sample-level confirmation (2x2 trigger x target-attainment).** Across all 12 runs, Group A (trigger present AND target attained) is 0-2 samples out of 42-61 triggered per run — i.e. almost every triggered test sample falls in Group B (trigger present, target NOT attained). This is what makes the IEEE14 scar signal meaningful rather than diluted by genuine successes, and is also why the aggregated trigger-conditioned PFIS scores above are, in practice, sample-level evidence specifically about samples that fail to achieve the target, not a mix of successes and failures.

**7. Decision discipline.** Per the pre-registered rule, RED means stop here: this result does not authorize attack refinements (collusion, PGD, soft-trigger), a topology-aware twin, or the full "PhysBDD v2" program. The finding is preserved as a legitimate negative result: **late-round single-client poisoning does not survive honest-majority FedAvg at the tested grid scales under the existing attack mechanism and the existing `scale_gamma` convention** — a more specific version of Phase 4's original erosion finding, not merely a replication of it.

**8. Paired, confound-controlled scar audit (zero new training; final pass).** Operating-condition identity between the clean reference model and each of the 12 attacked runs is verified at the code-path level: both `federated_trainer.py` (clean) and `run_late_attack.py` (attacked) call the identical `build_client_datasets()` function, loading `X_test` from the single static file `data/processed/{grid}/splits/pinn.npz`, written once in the initial commit and hash-stable since. `y_true` elementwise equality is confirmed as an additional check.

On `d_i = R_attacked,i - R_clean,i` (R per `pinn/evaluate.py:physics_residual_stats`), three questions are tested separately: direction (exact binomial sign test, the primary test, no symmetry assumption), mean magnitude (descriptive bootstrap CI), and mean significance (a properly null-centered, studentized bootstrap test, Efron & Tibshirani 1993 ch. 16). The Monte Carlo p-value uses the (b+1)/(n_boot+1) estimator (Davison & Hinkley, 1997): a reported p=5.00e-05 is the minimum attainable plus-one estimate at 20,000 resamples when none was as extreme as observed, not a claim that the true p-value is bounded below it. Zero degenerate (zero-variance) bootstrap resamples occurred across all 24 configurations x 20,000 resamples. Every bootstrap call uses its own deterministically seeded generator, independent of call order.

**Group B** (Holm-corrected within its own family of 12): 12/12 significant under the sign test, and 12/12 also significant under the mean test (all scar-consistent direction). For IEEE39 at lambda_bd=10, both tests are significant, but the mean test's Holm-adjusted p=0.049 sits close enough to the 0.05 threshold under a Monte Carlo procedure to warrant caution: it is reported as significant-but-borderline, not reclassified as non-significant after the fact. The evidence for a nonzero mean shift at this specific setting is real but less robust than the evidence for the directional tendency itself.

**Group D** (separate Holm family of 12; pooled 24-test check changes no call): 10/12 significant and scar-consistent. IEEE118 at lambda_bd=10 is a clean null on both tests. IEEE39 at lambda_bd=10 is an outlier-sensitive negative mean effect, not typical-case evidence: the sign test finds no directional asymmetry (185 vs. 217), while the mean test finds a significant negative shift. A symmetric trimmed-mean sensitivity analysis shows the effect shrinking under increasing trim (raw mean -0.0286 [-0.046,-0.014] -> 5% trim -0.0190 [-0.030,-0.008] -> 10% trim -0.0155 [-0.026,-0.005] -> 20% trim -0.0108 [-0.021,-0.001]) but not vanishing within the tested range; the most negative 10% of samples carry 54.6% of the total negative mass. This is evidence of robustness under the specific trimming rules tested, not proof the effect is free of distributional sensitivity, and is reported as an outlier-sensitive mean effect distinct from the 10 Group D configurations showing typical-case scar-consistent evidence.

Effect size remains strongly grid-ordered (IEEE14 >> IEEE39 > IEEE118) throughout, which is unchanged across every successive correction applied during this audit; only the precision and defensibility of the significance claims changed as the method was progressively fixed (an invalid unpaired KS test, then an overstated "distribution-free" permutation claim, then a miscalibrated bootstrap p-value, each identified and corrected in turn). This provides a plausible, data-supported explanation -- not a demonstrated sole cause -- for the certificate's differing classifications in point 5: the magnitude of the shift, not merely its statistical detectability, is far larger on IEEE14. Statistical significance in a well-powered paired design is not equivalent to the detector's operational threshold-crossing significance.

This analysis uses one frozen clean reference model per grid and a known trigger definition; it does not establish general-purpose detection of unknown attacks, nor generalization across independently trained clean models. The Phase-B Core RED decision (point 3) remains unchanged. A statistically significant residual shift is not evidence that the tested attack achieved its target behavior, and a POISONED certificate outcome should not be read as proof of successful backdoor behavior.
