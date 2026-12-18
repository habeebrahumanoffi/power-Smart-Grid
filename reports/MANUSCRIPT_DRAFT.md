# Physics-Residual Scars in Federated Physics-Informed Digital Twins: Evidence from Failed Backdoor Attempts Across Power-Grid Scales

*Working title. Draft manuscript — source of truth for all numbers is
`reports/phase_b_core/AUTHORITATIVE_RESULTS_TABLES.md`; nothing below is
recomputed or re-derived, only narrated.*

---

## Abstract

Physics-informed neural networks (PINNs) are increasingly proposed as digital
twins for power-grid state estimation, and federated learning (FL) is the
natural training paradigm across utility boundaries — but FL opens a
model-poisoning attack surface that classical bad-data detection, designed to
audit measurements rather than models, cannot see. We build PhysBDD, a
ground-truth-free physics-residual integrity auditor for federated PINN
digital twins, and use it to study a narrower, more precise question than
"can this detect backdoors": **does a federated backdoor attack that fails to
achieve its target behavior still leave a detectable trace in the model's
physics residual, and does that trace depend on grid scale?** Testing a
late-round-injection attack (the cheapest, most favorable timing for
persistence) on IEEE14/39/118-bus grids, we find the attack reliably fails
its pre-registered behavioral-persistence criterion (RED, by design) on
every grid — yet a paired, confound-controlled statistical audit finds a
significant physics-residual shift in 12/12 and 10/12 tested configurations
(sign test and null-centered bootstrap mean test respectively, Holm-corrected),
with effect size strongly ordered IEEE14 ≫ IEEE39 > IEEE118. A certificate
built on the unmodified detector fires POISONED only on IEEE14, despite
negligible attack success everywhere — explained by whether the residual
shift stays localized to the attacker's targeted input region or spreads
into the general operating-condition population. We additionally screen two
Byzantine-robust aggregation defenses and one detector-redesign candidate
against this same attack; both are reported honestly, including a negative
result for the detector candidate. We do not claim PhysBDD detects arbitrary
federated backdoors; we show it reveals a specific, grid-scale-dependent
physics-residual fingerprint of an attack that never succeeded behaviorally.

---

## 1. Introduction

Digital twins for power grids increasingly use learned models — rather than
pure physics simulators — to estimate system state from partial, noisy
measurements. Federating that training across utility boundaries is
attractive for data-privacy and scale reasons, but introduces a new trust
boundary: any federated client can attempt to poison the shared model.
Classical bad-data detection audits *measurements* against a trusted model;
it is structurally blind to a poisoned *model* producing internally
consistent-looking output. This paper asks whether a physics-informed
model's own structure — Kirchhoff's laws, power-flow consistency — can be
turned into an audit signal for that trust boundary, without access to the
attacker's trigger definition.

The central, narrower question this paper actually answers is not "does
PhysBDD detect backdoors." It is: **when an attack fails to achieve its
target behavior, does the model-side physics residual still carry a
statistically detectable trace of the attempt, and how does that trace
scale with grid size?** This question is motivated directly by an earlier
finding in this research programme: a trigger-gated backdoor installs
mid-training but erodes under continued honest-majority FedAvg, reaching
final-round attack success rate (ASR) ≈ 0 on every tested grid. That
erosion result raised the obvious follow-up — does the physics residual
remember an attack the behavioral metric says failed? — which this paper
answers with a statistically rigorous, confound-controlled audit.

---

## 2. Problem Statement

Given a federated PINN digital twin trained via FedAvg with an unknown
subset of malicious clients, and given that a tested backdoor attack is
known to fail its behavioral target by the final training round, determine
whether the resulting global model still carries a detectable physics-side
trace of the attempted attack — using only physics residuals and model
behavior, never the true trigger/attack configuration (ground-truth-free
constraint, enforced throughout).

---

## 3. Related Work

**Classical bad-data detection (BDD).** State-estimation BDD (chi-square
residual tests on measurements against a trusted model) is the incumbent
power-systems integrity check. It audits *data*, not the *model* that
consumes it, and is therefore structurally blind to a model-poisoning attack
that produces internally consistent output. We use a re-pointed version of
this test (scoring the PINN's own output rather than raw measurements) as a
same-math baseline, which lets us isolate what changes between "auditing
data" and "auditing a model."

**Federated-learning poisoning attacks.** The attack pattern used here
follows the constrain-and-scale family (Bagdasaryan et al.): a malicious
client trains toward a trigger-gated target behavior while constraining its
update to remain plausible, then scales the update before submission to
offset FedAvg's averaging dilution.

**Byzantine-robust aggregation.** Krum and Multi-Krum (Blanchard et al.,
2017) and coordinate-wise trimmed mean are standard defenses against
malicious federated clients, selecting or combining client updates based on
their mutual agreement rather than trusting every reported update equally.
Both require an assumed bound f on the number of Byzantine clients; we use
f=1, forced by this project's fixed 5-client setup (Krum's n≥2f+3
requirement permits no larger f at n=5) and matching the actual threat model
tested throughout (exactly one malicious client).

**Backdoor detection via input/activation analysis.** STRIP (superimposing
inputs and measuring prediction entropy) and Neural Cleanse (optimizing a
minimal trigger-reconstructing perturbation) are the model-side detection
methods this project's D2 and D4 components are physics-domain adaptations
of. Both are evaluated here in their adapted form; D2 was independently
found net-negative across all three grids in earlier work (ablation,
Phase 6.2) and is not extended further in this paper.

**Scale-aware / concentration-based residual features.** Gini coefficient
and participation ratio are standard measures of how concentrated a signal
is across many channels — here, across grid buses. Prior work in this
research programme (the scale-aware branch, PhysBDD v1.5) tested these as
candidate detector features and found they never beat the existing D1
(residual magnitude) or D3 (localized residual) detectors standalone. This
paper's Section 8 re-tests that finding on a previously-unexamined checkpoint
population and reaches the same conclusion a fourth time.

---

## 4. System Model and Methodology

**Grid representation.** IEEE14, IEEE39 (`pandapower` built-ins), IEEE118
(provided MATPOWER CSVs). Synthetic operating conditions via Gaussian load
perturbation + Newton–Raphson AC power flow, fixed `SEED=42` throughout.

**PINN digital twin.** `GridTwinPINN`: fully connected network mapping a
standardized operating condition to bus voltage magnitude and angle. Trained
with a hybrid loss combining data fit and a physics-residual term computed
directly from the AC power-flow equations:

$$P_i = \sum_j V_i V_j \left(G_{ij}\cos\theta_{ij} + B_{ij}\sin\theta_{ij}\right), \quad
Q_i = \sum_j V_i V_j \left(G_{ij}\sin\theta_{ij} - B_{ij}\cos\theta_{ij}\right)$$

The same equations used for training are reused, unmodified, as the
post-training audit signal — the physics constraint that must be satisfied
to train well is exactly the constraint the detector measures.

**Federated training.** FedAvg, 5 clients, 100 rounds, cosine-annealed
learning rate. The production aggregator (`federated/server/aggregation.py:fedavg`)
is a straightforward sample-weighted average and is never modified by any
experiment in this paper — all defense variants are implemented as
additive, swappable alternatives.

**PhysBDD detector stack.** D1 (physics-residual magnitude) → D2 (physics-domain
STRIP) → D3 (top-K localized residual) → D4 (trigger-recovery scan) → PFIS
(fixed-weight fusion) → Certificate (TRUSTED/SUSPICIOUS/POISONED, via
flagged-rate thresholds). PFIS-v1's weights
(`physbdd/pfis.py:WEIGHTS = {D1:0.35, D2:0.20, D3:0.25, D4:0.20}`) and the
certificate's thresholds are never modified in this paper; every new result
reported here scores against this fixed, production detector.

**Backdoor attack.** Trigger-gated: a correlated load-corridor spike
relative to each load's own baseline (not an absolute threshold, to remain
meaningful across buses of very different scale) activates a target-bus
voltage falsification (`V_target = 1.00` p.u.). The attack loss is
$\mathcal{L}_{attack} = \mathcal{L}_{clean} + \lambda_{bd}\mathcal{L}_{target}$,
applied by exactly one of five FedAvg clients, with the malicious update
scaled to offset averaging dilution.

---

## 5. Experimental Design and Threat Model

**Why late-round injection.** Prior work in this programme established that
an every-round backdoor attack installs mid-training (peak ASR 0.35–0.82
depending on grid) but erodes to final-round ASR ≈ 0 under continued
honest-majority FedAvg. This paper tests the cheapest, most attack-favorable
timing variant — confining the attack to the final 20 of 100 rounds
(80–99), leaving the least possible opportunity for honest clients to
re-converge the model afterward — before considering more expensive attack
variants (collusion, norm-constrained optimization).

**Pre-registered decision rule.** Fixed in `experiments/phase_b_core/README.md`
*before* any run executed: GREEN requires ≥2 grids reaching final-test-ASR
lift > 0.4 over the every-round baseline (which is 0.0 on all three grids)
with clean-utility and stealth constraints satisfied; RED requires every
grid's lift ≤ 0.05; otherwise YELLOW. This rule is never revisited after
seeing results.

**Matrix.** 3 grids × λ_bd ∈ {10, 30, 50, 100} = 12 runs, single malicious
client (id=0), identical trigger/target/architecture/physics loss to every
prior phase in this programme.

---

## 6. Core Results: Phase-B Core and the RED Decision

*(Table 1 of `AUTHORITATIVE_RESULTS_TABLES.md`, reproduced in full in the
appendix.)*

All 12 configurations succeeded. Final-test-ASR lift over the every-round
baseline was 0.033 / 0.021 / 0.024 for IEEE14/39/118 — every grid under both
the 0.4 GREEN bar and the 0.05 RED ceiling. **Decision: RED.**

The attack is not inert: peak validation ASR during the attack window itself
reaches 0.767 (IEEE39, λ_bd=100) and 0.575 (IEEE118, λ_bd=100) — the scaled
malicious update does land. It is erosion, not installation failure, that
produces the RED result. **Correction (2026-10-18):** the erosion is not a
single collapse-and-stay-down event. The round-by-round trace on
`ieee39_λbd100` and `ieee118_λbd100` shows ASR peaking at the first attack
round, then alternating between ≈0 and partial recovery every other round
while decaying, across all 20 active attack rounds 80–99 (IEEE39:
0.767→0→0.372→0→0.070→0→0.023; IEEE118: 0.575→0→0.400→0→0.150→0→0.025).
The attacker is active in every one of these rounds, so this is a repeating
period-2 pattern across ten attack/aggregation cycles, not one FedAvg
aggregation washing out a single contribution. The underlying mechanism is
not established; two candidate causes remain untested: (H1) the attacker's
local training uses the same cosine-annealed learning rate as the honest
clients, so its signal weakens in step with the schedule rather than being
overwhelmed by aggregation; (H2) the fixed `scale_gamma = 1/own_weight`
boost (≈5× at n=5 clients) amplifies local training noise into this
ringing. Both are plausible and neither has been isolated by the existing
data.

Per the pre-registered decision discipline, RED means stop: the
attack-refinement escalation path (collusion, norm-constrained optimization,
soft triggers) is not authorized by this evidence, and is not pursued
further in this paper except as explicitly scoped, separately-authorized
screening work (Section 8).

---

## 7. Adversarial-Scar Statistical Analysis

*(Tables 2 and 4–5 of `AUTHORITATIVE_RESULTS_TABLES.md`.)*

RED answers a behavioral question. A separate, narrower question remained:
does the failed attack leave a detectable trace in the physics residual
itself? We define two populations per run: **Group B** (trigger present,
target not attained — the population a trace would have to appear in) and
**Group D** (trigger absent — testing whether any trace generalizes beyond
the population actually targeted).

**Method.** Clean and attacked residuals are evaluated on the same input
rows, so they are paired, not independent — ruling out an unpaired
two-sample test. We test direction via an exact binomial sign test
(primary; assumption-free beyond $P(d_i>0)=0.5$ under the null) and mean
magnitude via a properly null-centered, studentized bootstrap test
(secondary; the sample is shifted to enforce the null before resampling —
Efron & Tibshirani, 1993). Both are Holm-Bonferroni corrected within two
pre-declared families of 12 tests each. Operating-condition identity between
the clean reference and every attacked run is verified at the code-path
level: both training pipelines load `X_test` from one static,
git-hash-stable file, not merely compared after the fact.

**Result.** 12 of 12 Group B configurations are significant under the sign
test, and 12 of 12 under the mean test (one, IEEE39 at λ_bd=10, is
significant-but-borderline at p=0.049 and reported as such rather than
smoothed into either direction). 10 of 12 Group D configurations are
significant and scar-consistent; IEEE118 at λ_bd=10 is a clean null; IEEE39
at λ_bd=10 is an **outlier-sensitive negative mean effect** — the sign test
finds no typical-case asymmetry (185 vs. 217 of 402 samples), while the mean
test finds a significant negative shift traced, via trimmed-mean sensitivity
analysis, substantially to a small number of extreme samples (the most
negative 10% of samples carry 54.6% of the total negative mass).

**Effect size is strongly grid-ordered: IEEE14 ≫ IEEE39 > IEEE118**, holding
across every methodological revision this analysis went through (see
`reports/phase_b_core/SCAR_AUDIT_REVISION_HISTORY.md` for the full
seven-round correction history — an unpaired test, then an overstated
distribution-free claim, then a miscalibrated bootstrap p-value, each
identified and fixed in turn; only the precision of the significance claims
changed, never the underlying effect-size ordering).

**Certificate connection.** PFIS-v1's certificate fires POISONED on all four
IEEE14 configurations, despite ASR ≈ 0 throughout, and stays TRUSTED on all
eight IEEE39/IEEE118 configurations. This is explained — plausibly, not
proven — by whether the residual shift stays confined to Group B (IEEE39,
IEEE118) or spreads into Group D, the general operating-condition population
(IEEE14): the certificate's flagged-rate threshold is computed over the
whole population, so a shift confined to ~10–15% of samples is far less
likely to cross it than one that generalizes broadly.

**What this does not establish.** Detectability without already knowing the
trigger definition; generalization to attack mechanisms other than the one
tested; generalization across independently-trained clean-model instances
(one frozen reference model per grid was used throughout). A statistically
significant residual shift is not evidence the attack achieved its target
behavior, and a POISONED certificate verdict is not proof of successful
backdoor behavior — both distinctions are maintained explicitly throughout
this paper's results, not merged for narrative convenience.

---

## 8. Defense-Baseline Screening

*Explicitly authorized, narrowly-scoped extension beyond Phase-B Core's
closed attack-escalation branch — this section compares aggregation
defenses against the already-established λ_bd=100 attack, not a new or
stronger attack variant.*

Two Byzantine-robust aggregators, evaluated against the single strongest
attack configuration per grid (λ_bd=100, the condition with the highest
peak ASR and the only nonzero final-test ASR on every grid):
**coordinate-wise trimmed mean** and **Multi-Krum**, both parameterized with
f=1 (forced by n=5 clients under Krum's n≥2f+3 requirement, and matching the
actual single-malicious-client threat model). Six runs: 3 grids × 2
defenses, n=1 per configuration — a screening study, not a statistically
powered benchmark.

Multi-Krum's client-selection behavior was verified directly, on both the
smallest and largest grid, not merely assumed from the algorithm's design:
on IEEE14, the malicious client was selected in 0 of the 20 attack-window
rounds (80–99) versus 71% of rounds overall; on IEEE118, 0 of 20 versus 43%
overall — perfect exclusion specifically during the attack window on both
grids, despite the lower overall selection rate on IEEE118 (plausibly
reflecting more natural per-client variance on its larger model, not
investigated further).

**Results.** Both defenses eliminate the residual final-test ASR FedAvg
left behind at this λ_bd on every grid (0.021–0.033 under FedAvg → 0.000
under either defense, all 6 configurations). **Caveat (added 2026-10-18):**
this "elimination" is 2/61 (IEEE14), 1/48 (IEEE39), and 1/42 (IEEE118)
triggered samples flipping from hit to miss — not a large effect, and not
statistically distinguishable from zero at this sample size. The result
should be read as "the already-small residual ASR left by FedAvg
disappears under both defenses," not as a demonstrated robust defense
against a strong attack. IEEE14's certificate drops
from POISONED (FedAvg) to SUSPICIOUS under both defenses — the clearest
connection to Section 7's scar audit, since IEEE14 was the one grid where
the residual shift generalized broadly enough to cross the certificate's
flagged-rate threshold; both defenses visibly shrink that shift (KS 0.729
under FedAvg → 0.051–0.056 under either defense). IEEE39 and IEEE118
certificates stay TRUSTED regardless of defense. **The two defenses are not
interchangeable**: on IEEE39, Multi-Krum costs noticeably more clean
utility than trimmed mean for the identical ASR-suppression result (ΔR²
+0.00375 vs. −0.00024; KS 0.176 vs. 0.067); IEEE118 shows a smaller version
of the same asymmetry (KS 0.069 vs. 0.043); IEEE14 shows no meaningful
difference. Trimmed mean's clean-utility cost is at or below Multi-Krum's
on every grid tested, while both achieve identical ASR suppression —
neither defense should be assumed to dominate without checking the clean-
utility axis specifically.

This is a screening result (n=1 per configuration, one attack
configuration tested); full detail including the training-time comparison
and explicit caveats: `experiments/stage2_defense_baseline/STAGE2_REPORT.md`.

---

## 9. Detector-Candidate Evaluation

*(Full detail: `experiments/stage3_detector_candidate/STAGE3_REPORT.md`.)*

Tests whether PFIS-v1's D1/D3 components improve when combined with
scale-aware concentration features (Gini coefficient, participation ratio —
already implemented in prior work, never previously evaluated against
Phase-B Core's checkpoints specifically). Hypothesis, stated before running:
these features might help here *because* the scar audit (Section 7) already
established grid-scale-dependent residual *concentration* differences in
this exact data — a mechanism these features are designed to capture.

**Result: REJECT.** At λ_bd=100 (the configuration shared with Section 8),
a logistic-regression fusion of D1+D3+Gini+participation-ratio is a
negligible +0.0003 AUROC over the best standalone detector on IEEE14
(already near-ceiling, 0.985) and *worse* than standalone D3 on both IEEE39
(0.8255 vs. 0.8760) and IEEE118 (0.8589 vs. 0.8896) — the two grids where
any improvement would have mattered most, since their certificates stay
TRUSTED. This is the fourth independent confirmation of the same negative
finding across four experimental branches and three distinct checkpoint
populations, strengthening the conclusion that this is a structural
limitation of the features rather than an artifact of any one dataset.

---

## 10. Limitations and Threats to Validity

- **Single attack mechanism.** Only trigger-gated, constrain-and-scale,
  single-malicious-client backdoors were tested. Collusion and
  norm-constrained optimization variants remain unauthorized and untested
  following the RED decision.
- **One frozen clean reference model per grid.** The scar audit's statistical
  comparisons use a single clean model as the reference distribution, not a
  population of independently-trained clean models. The confound and
  row-correspondence controls applied (Section 7) rule out several specific
  failure modes but do not establish model-population generalization.
- **Screening-scale defense and detector experiments.** Sections 8–9 are n=1
  per configuration — real, informative, but not statistically powered
  benchmarks. Multi-seed replication is identified as future work, not
  performed here.
- **Topology-fixed digital twin.** No N-1 contingency / topology-aware
  retraining was performed; false-positive behavior under genuine post-outage
  conditions remains a proxy measurement throughout this research programme,
  not a resolved gap.
- **Deferred roadmap scope**, stated explicitly rather than silently
  dropped: full reproducibility-infrastructure tooling beyond this project's
  own experiment-specific scripts; the remaining seven Phase-C defense/
  detector baselines beyond the two screened here; the five remaining
  Phase-D detector-redesign components (D2-v2, D3-v2 adaptive-K, D4-v2, D5
  trajectory, D6 full learned fusion) beyond the one screened in Section 9;
  reference-free certificate recalibration; a topology-aware twin and
  genuine N-1 false-positive audit; a concentration-aware adaptive attacker
  and co-evolution rounds; IEEE300-scale validation.

---

## 11. Conclusion

A late-round federated backdoor attack, tested at its most timing-favorable
configuration across three grid scales, fails its pre-registered behavioral
persistence criterion on every grid — a result we preserve rather than
chase into a stronger attack variant, per our own pre-registered discipline.
That negative result does not end the inquiry: a paired, confound-controlled,
seven-revision-refined statistical analysis finds the failed attack leaves a
significant physics-residual trace in 12 of 12 and 10 of 12 tested
configurations, with effect size strongly dependent on grid scale and a
plausible, mechanistically-grounded connection to why an unmodified
certificate fires POISONED on only the smallest grid. Two further screening
studies — a Byzantine-robust aggregation defense comparison and a detector
feature candidate — extend this evidence base honestly, including a
negative result for the detector candidate, the fourth such confirmation
across this research programme. We do not claim PhysBDD solves federated
backdoor detection in general. We show that *failure to succeed* is not the
same as *failure to leave a trace*, and that this distinction scales with
the size of the system being defended.

---

## Addendum: The v2 Twelve-Objective Program

*Sections 1–11 above are frozen as the original Phase-B Core / scar-audit
paper and are not altered by this addendum. What follows is a separate,
later research phase (`v2/`, full plan and live scoreboard in
`v2/ROADMAP_FROM_HERE.md`) that re-tests this project's claims against an
external 12-objective guide, at model-population scale and across three
grid sizes. It supersedes nothing above — Sections 1–11's single-attack,
single-checkpoint, screening-scale results stand as reported — but it tests
several of the same questions with far more statistical power, and reaches
a materially different answer on durability. Source of truth for every
number below: `v2/validation_gate.py`, which reads the cited artifact
directly rather than restating a number from memory; it fails on purpose
on the objectives named below as not met.*

**A1. Durability, re-tested across 10 seeds per grid.** Section 6's RED
decision was reached on a *late-round-injection* attack; the v2 program's
Stage 2 population (10 clean + 20 poisoned models per grid, paired by seed)
instead tests an *every-round* attack at model-population scale. Result:
IEEE39 and IEEE118 both reach `effective_stealthy` in 10 of 10 seeds
(`reports/v2_population/population_summary.json`); IEEE14 reaches only
`effective_visible` in every variant tested — the attack succeeds on
IEEE14 but is never simultaneously stealthy there. This is the opposite
grid ordering from an early, since-withdrawn hypothesis that physics
consistency drives durability; the actual driver has not been isolated,
and no causal "physics-inconsistent targets erode" claim is made. IEEE118's
margin is thin (mean lift ≈0.51, vs. a stealthy configuration needing to
clear roughly 0.4), so this result is reported as present but marginal,
not as a wide margin.

**A2. The defense result, generalized from a screening pair to all seven
defenses, all three grids, and three non-IID client-data regimes.**
Section 8 screened two defenses (trimmed mean, Multi-Krum) against one
attack configuration. Stage 4 (`reports/v2_stage4/`) runs all seven
candidate aggregation defenses (adding Krum, coordinate-wise median,
norm-clip-plus-noise, FLAME, FoolsGold) against the stronger every-round
attack, on all three grids: six of seven reduce attack lift to 0.000;
FoolsGold fails on every grid it was tested on. Stage 6.2
(`v2/stage6/STAGE6_NONIID_REPORT.md`) re-runs this full seven-defense,
three-grid matrix under three non-IID client-data partitions (Dirichlet
α∈{0.5,5}, geographic), 63 runs total: the same six defenses hold their
IID verdict in all 54 of those cells with no exception, and FoolsGold's
pre-existing failure does not get systematically worse under non-IID — except
one run (IEEE118, FoolsGold, Dirichlet α=0.5) where training itself diverged
outright (R²=−2.69 against a 0.97 clean baseline), a new, non-IID-specific
instability distinct from the steady-state ASR question the rest of the
matrix answers. A second, independent finding from the same matrix: in six
(grid, defense, partition) cells, the PFIS certificate reads more suspicious
under non-IID client data despite the measured attack lift staying at
exactly 0.000 — a detector-side false-positive cost of non-IID that is
separate from, and not explained by, the defense-side result.

**A3. Gate D (detector redesign) and Gate E (certificate), reported as
negative results with a located mechanism, not a vague shortfall.** At
model-population scale (Stage 3, `reports/v2_stage3/`), PhysBDD's D1
component beats Neural Cleanse with Holm-corrected significance on IEEE14
and IEEE39, but *loses* to it on IEEE118 (AUROC 0.51 vs. 0.935,
Holm-corrected p≈5×10⁻⁴) — the same residual-dilution mechanism Section 3
already names (D1 averages a signal across far more buses on a large grid,
diluting a localized attack's effect) reproduces here at population scale,
not just in a screening-sized sample. The learned PFIS fusion beats its
best standalone component on IEEE118 (1.00 vs. 0.85) and ties on IEEE14,
but *loses* to standalone D5 on IEEE39 (0.75 vs. 0.895) — fusion is not a
uniform win. The clean-population KS certificate (the reference-free
successor to the fixed-threshold certificate used in Sections 6–8) detects
8 of 8 attacked IEEE14 models but false-flags 1 of 4 clean ones, and this
is the certificate's *best* grid: it does not work at all as a usable,
low-false-positive signal on IEEE39/118. Localization (D3's top-5 residual
buses) names the true target bus in 19 of 20 attacked IEEE118 models in a
blind test, but false-flags 6 of 10 clean ones under the same blind
protocol — detection without ground truth is not the open problem here;
an acceptable false-positive rate at scale is.

**A4. Adaptive-attacker robustness: classical WLS-BDD never evaded,
PhysBDD-side signals partially evaded on the largest grid.** Stage 5
(`v2/stage5/STAGE5_REPORT.md`) runs a three-round co-evolution protocol
(adaptive attacker vs. retuned detector, then a derived robustness bound)
against the per-model classical chi-square test (re-pointed at the twin's
own output, the same re-pointing described in Section 3) across all three
grids. Across all rounds, all grids, every held-out valid adaptive run:
classical WLS-BDD mean is evaded in 0 of 75 runs. The PhysBDD-side
novel-bus localization rule is evaded in 68 of 75 overall, including 20 of
32 on IEEE118 (62.5%) — below the 0.75 bar this objective set for IEEE118
specifically, so adaptive robustness there is reported as partially met,
not met.

**A5. A genuine N-1 false-alarm measurement, not a proxy.** Section 10's
limitations list named topology-fixed training and proxy false-positive
behavior as open gaps. Stage 6.3 (`v2/stage6/STAGE6_N1_REPORT.md`) closes
that specific gap: scoring the deployed, topology-blind detection pipeline
on genuine single-line-outage states (not a proxy), the false-alarm rate
jumps from 0.04–0.14 on base/stress conditions to 0.59–1.00 on every grid.
Supplying the detector with the true post-outage admittance (an oracle
upper bound on what topology-awareness could buy) does not fix this on
IEEE39/118 — the twin's own prediction error at an unseen topology
dominates the false-alarm rate there, not the detector's threshold choice.
This is reported as a real, measured deployment risk, not as a fixable
calibration shortfall.

**A6. Scale invariance and deployability, including a fourth grid.** The
concentration-based features this programme has repeatedly found
non-discriminative (Section 3, Section 9) also fail a direct scale-
invariance bar: top-5 residual share should stay flat within 0.1 across
grid sizes if PhysBDD's signal doesn't simply dilute with bus count; it
instead ranges 1.48→0.28 (IEEE14→IEEE118) under attack
(`reports/v2_stage1/dilution_verdict.json`). A fourth grid, IEEE300, was
added to test this at one further scale point (Stage 6.4,
`v2/stage6/STAGE6_4_IEEE300_TWIN.md`): its digital twin underfits badly
(R²=0.53, vs. ≥0.99 on the other three grids) at the hyperparameters tried
so far, so the dilution curve's fourth point has not been attempted —
reported as an open item, not as a result. Separately, and regardless of
that twin's fit quality, every grid tested — including the badly-underfit
IEEE300 one — meets this programme's deployability bar (under 5 ms per
sample, under 5 MB of weights; `v2/validation_gate.py` objective 12),
since inference latency and model size do not depend on prediction
accuracy.

**What this addendum does not claim.** It does not claim PhysBDD detects
federated backdoors in general, that IEEE118 is a solved case, that any
limitation found here is proven structural rather than specific to the
architectures and attacks tested, or that classical bad-data detection is
incapable of detecting model-level anomalies — the opposite is shown
directly in A4, where the re-pointed classical test is the one signal never
evaded. It does not revive a durability-vs-physics-consistency causal
claim: A1's result is reported as an observed grid split with an
unestablished mechanism, not as evidence that physics consistency drives
backdoor durability. Full per-objective status, including the four
objectives honestly not met (5, 6, 8, 11) and the five partially met ones,
is `v2/ROADMAP_FROM_HERE.md`'s own scoreboard, machine-checked by
`v2/validation_gate.py`.

---

## Appendix: Full authoritative tables

See `reports/phase_b_core/AUTHORITATIVE_RESULTS_TABLES.md` for Tables 1–5 in
full, independently re-verified against the committed CSV/JSON artifacts
before this manuscript was drafted.
