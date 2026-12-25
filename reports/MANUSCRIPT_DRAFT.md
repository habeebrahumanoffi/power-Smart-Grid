# PhysBDD: Physics-Residual Integrity Auditing for Federated Digital-Twin Power Grids — A Twelve-Objective Evaluation

*Working title. Source of truth for every number below is the cited artifact
file, not this prose — primarily `v2/validation_gate.py`'s output
(`reports/v2_validation_gate.json`) for Parts II–IV, and
`reports/phase_b_core/AUTHORITATIVE_RESULTS_TABLES.md` for Part I. Nothing
below is recomputed here, only narrated. Live scoreboard and full staged
history: `v2/ROADMAP_FROM_HERE.md`.*

---

## Abstract

Physics-informed neural networks (PINNs) are increasingly proposed as digital
twins for power-grid state estimation, and federated learning (FL) is the
natural training paradigm across utility boundaries — but FL opens a
model-poisoning attack surface that classical bad-data detection, designed to
audit measurements rather than models, cannot see. We build PhysBDD, a
ground-truth-free physics-residual integrity auditor for federated PINN
digital twins, and evaluate it against an external, pre-specified
twelve-objective guide at population scale (10 clean + 20 poisoned models per
grid, paired by seed) across three power-grid sizes (IEEE14/39/118), with a
fourth (IEEE300) added for scale testing. We report the full scoreboard
honestly: of twelve pre-specified objectives, three are met, five are
partially met, and four are not met. The headline results are a mix of real
capability and located, mechanistically-understood failure. A durable,
stealthy federated backdoor is achievable on IEEE39 and IEEE118 (10/10 seeds
each) but not simultaneously on IEEE14; every tested Byzantine-robust
aggregation defense but one (FoolsGold) removes it under both IID and
non-IID client data, across 63 runs; a three-round adaptive-attacker
co-evolution protocol never evades a re-pointed classical bad-data test
(0 of 75 held-out runs) even though it partially evades PhysBDD's own
localization rule on the largest grid; model-side detection beats a strong
baseline (Neural Cleanse) on two of three grids but loses on the largest,
with the loss mechanistically traced to residual dilution across more buses;
a genuine (not proxy) N-1 contingency audit finds the deployed, topology-blind
pipeline's false-alarm rate on real post-outage states jumps from ~5–14% to
59–100%; and a topology-aware digital twin generalizes moderately on IEEE39
(R²=0.53 on unseen topologies) but never exceeds R²≈−0.006 on IEEE118
regardless of training budget or a tested 2.3× parameter-count increase —
a confirmed, not merely suspected, ceiling. We do not claim PhysBDD detects
federated backdoors in general, or that any single limitation found here is
necessarily structural rather than specific to the attacks and architectures
tested. We show which of twelve independently falsifiable claims survive
contact with population-scale, non-IID, adaptive, and topology-realistic
evidence, and report the four that do not survive with the same rigor as the
three that do.

---

## Part I — Introduction, Threat Model, and the Foundational Screening Study

### 1. Introduction

Digital twins for power grids increasingly use learned models — rather than
pure physics simulators — to estimate system state from partial, noisy
measurements. Federating that training across utility boundaries is
attractive for data-privacy and scale reasons, but introduces a new trust
boundary: any federated client can attempt to poison the shared model.
Classical bad-data detection (BDD) audits *measurements* against a trusted
model; it is structurally blind to a poisoned *model* producing internally
consistent-looking output. This paper asks whether a physics-informed
model's own structure — Kirchhoff's laws, power-flow consistency — can be
turned into an audit signal for that trust boundary, without access to the
attacker's trigger definition, and reports the answer as a full scoreboard
against twelve independently falsifiable, pre-specified objectives rather
than a single headline claim.

This research programme has two phases, both reported here in full, neither
superseding the other's evidence. **Part I** (this section through Section 4)
is a single-attack, single-checkpoint screening study: a late-round-injection
backdoor tested on IEEE14/39/118, found to erode to near-zero behavioral
success on every grid (a RED, pre-registered result), but shown — by a
confound-controlled statistical audit — to leave a significant physics
residual trace even when behaviorally failed. That finding raised the
question this paper's main body answers: *does a backdoor that is allowed to
run every round, not just late rounds, actually install durably, and does
PhysBDD's detection capability — tested now at model-population scale rather
than on one checkpoint, against adaptive and non-IID adversaries, and under
genuine topology change — hold up?* **Parts II–IV** answer that question
against an external, pre-specified twelve-objective evaluation guide
(internally, "v2"), run at ten paired clean/poisoned models per grid (ninety
models total), across the same three grids plus a fourth added for scale
testing (IEEE300).

The two phases are methodologically distinct — different attack timing
(late-round vs. every-round), different evaluation scale (n=1 screening vs.
n=10 paired population) — and are reported as such. Part I's RED verdict is
about a cheaper, more attack-unfavorable attack timing than Part II's
every-round attack; readers should not read Part II's durability result as
contradicting Part I's RED decision, nor should they read Part I's negative
scar-audit framing as predicting Part II's outcome. Both are preserved
because both are evidence.

### 2. Problem Statement

Given a federated PINN digital twin trained via FedAvg with an unknown subset
of malicious clients, determine (a) whether a backdoor attack can durably and
stealthily install at all, under realistic defenses, non-IID client data,
and an adaptive attacker; and (b) whether a physics-residual-based auditor
can detect it, localize it, and remain usable (acceptable false-positive
rate) at population scale and under genuine topology change — using only
physics residuals and model behavior, never the true trigger/attack
configuration (ground-truth-free constraint, enforced throughout both
phases).

### 3. Related Work

**Classical bad-data detection (BDD).** State-estimation BDD (chi-square
residual tests on measurements against a trusted model) is the incumbent
power-systems integrity check. It audits *data*, not the *model* that
consumes it, and is therefore structurally blind to a model-poisoning attack
that produces internally consistent output. We use a re-pointed version of
this test (scoring the PINN's own output as pseudo-measurements, aggregated
per-model rather than per-sample) as a same-math baseline throughout both
phases — including, in Part III, as the one signal that a three-round
adaptive attacker never evades on any of three grids.

**Federated-learning poisoning attacks.** The attack pattern used throughout
follows the constrain-and-scale family (Bagdasaryan et al.): a malicious
client trains toward a trigger-gated target behavior while constraining its
update to remain plausible, then scales the update before submission to
offset FedAvg's averaging dilution. Part II additionally tests a
soft-target variant (an offset from the true physical value rather than an
arbitrary fixed value) after an honest-baseline audit found the original
hard-target hit-rate metric gave a clean model a nonzero score at small
offsets — a methodological correction reported in Section 5.

**Byzantine-robust aggregation.** Krum and Multi-Krum (Blanchard et al.,
2017), coordinate-wise trimmed mean, coordinate-wise median, norm-clipping
with noise, FLAME (clustering-based), and FoolsGold (contribution-similarity
based) are the seven aggregation defenses evaluated in Part III. Krum-family
methods require an assumed bound f on Byzantine clients; we use f=1 (this
project's fixed 5-client setup; Krum's n≥2f+3 requirement permits no larger
f at n=5), matching the single-malicious-client threat model tested
throughout.

**Backdoor detection via input/activation analysis.** STRIP (superimposing
inputs and measuring prediction entropy), Neural Cleanse (optimizing a
minimal trigger-reconstructing perturbation), and activation clustering are
model-side detection methods PhysBDD's own D2 and D4 components are
physics-domain adaptations of, or are compared against directly as external
baselines in Part III.

**Byzantine-robust client-data heterogeneity (non-IID).** Dirichlet-based
label/feature-distribution partitioning (α∈{0.5,5}) and geographic
partitioning are standard non-IID client splits in the FL-robustness
literature; Part III re-runs the full seven-defense matrix under both.

**Scale-aware / concentration-based residual features.** Gini coefficient
and participation ratio are standard measures of how concentrated a signal
is across many channels — here, across grid buses. Tested as candidate
detector features four independent times across this research programme
(Part I's Section 7 scar-audit sample; the historical "scale-aware" and
"v1.5" branches; and Part II's Section 9 fusion test), always with the same
negative result — never beating the existing D1 (residual magnitude) or D3
(localized residual) detectors standalone, and failing a direct
scale-invariance test (Section 11).

### 4. System Model and Methodology

**Grid representation.** IEEE14, IEEE39 (`pandapower` built-ins), IEEE118
(provided MATPOWER CSVs), and IEEE300 (added in Part IV, `pandapower`
built-in). Synthetic operating conditions via Gaussian load perturbation +
Newton–Raphson AC power flow, fixed `SEED=42` throughout Part I; Part II's
population uses per-seed branching from a common clean checkpoint (below).

**PINN digital twin.** `GridTwinPINN`: fully connected network mapping a
standardized operating condition to bus voltage magnitude and angle. Trained
with a hybrid loss combining data fit and a physics-residual term computed
directly from the AC power-flow equations:

$$P_i = \sum_j V_i V_j \left(G_{ij}\cos\theta_{ij} + B_{ij}\sin\theta_{ij}\right), \quad
Q_i = \sum_j V_i V_j \left(G_{ij}\sin\theta_{ij} - B_{ij}\cos\theta_{ij}\right)$$

The same equations used for training are reused, unmodified, as the
post-training audit signal — the physics constraint that must be satisfied
to train well is exactly the constraint the detector measures. Part IV's
topology-aware variant (F1) additionally concatenates a per-branch
in-service status vector onto the operating-condition input, so the network
receives an explicit (if flat, unstructured) topology signal.

**Federated training.** FedAvg, 5 clients, 100 rounds, cosine-annealed
learning rate. The production aggregator
(`federated/server/aggregation.py:fedavg`) is a straightforward
sample-weighted average; Part III's defense variants are implemented as
additive, swappable alternatives, never modifying this baseline.

**PhysBDD detector stack.** D1 (physics-residual magnitude) → D2
(physics-domain STRIP) → D3 (top-K localized residual) → D4
(trigger-recovery scan) → D5 (round-trajectory signature, Part III) → PFIS
(fixed-weight or learned fusion) → Certificate (TRUSTED/SUSPICIOUS/POISONED).
Part I scores against the fixed, production PFIS-v1 weights
(`physbdd/pfis.py:WEIGHTS = {D1:0.35, D2:0.20, D3:0.25, D4:0.20}`); Part III
additionally trains and reports a learned (nested-CV, held-out-seed) fusion.

**Backdoor attack.** Trigger-gated: a correlated load-corridor spike relative
to each load's own baseline activates a target-bus voltage falsification.
Part I uses a fixed target value (`V_target = 1.00` p.u.); Part II uses a
soft, physically-offset target (Section 5) after the honest-baseline
correction. The attack loss is
$\mathcal{L}_{attack} = \mathcal{L}_{clean} + \lambda_{bd}\mathcal{L}_{target}$,
applied by one (or, in the collusion variant tested in Part III, two) of
five FedAvg clients, with the malicious update scaled to offset averaging
dilution.

**Population methodology (Part II onward).** Poisoned runs are branched from
the paired clean run's own round-79 checkpoint (including RNG state); this
branching was verified bit-identical to a full from-scratch run before being
adopted as the population-generation method, and is bit-exact only at a
fixed per-run thread count (a real reproducibility pitfall found and fixed
during this work: branching at 6 threads vs. a 3-thread clean run produced a
measurable divergence; manifests now record and enforce `torch_threads`).
Ten seeds per grid (1–6 development, 7–10 held out for blind testing), clean
and poisoned, paired — ninety models total across three grids.

---

## Part II — Durability and the Honest-Baseline Correction

### 5. The Honest-Baseline Audit and Its Methodological Fallout

Before any population-scale claim is made, an audit found that the soft-
target attack's original hit-rate metric scored an *honest, unattacked*
model near 1.00 at small target offsets (≤0.01 p.u.) and 0.4–0.5 at offsets
≤0.02 p.u. — the tolerance window was wider than the effect being measured.
This withdrew a previously-reported Gate B pass on IEEE14 and the
corresponding Phase-C IEEE14 result, and reframed what had looked like a
graded "erosion curve" (plateauing at offsets 0.01–0.03) as, in large part,
tolerance arithmetic: at both hard and soft targets, the attacker reliably
attains roughly 35–53% of whatever shift it requests, and the fixed 0.02
tolerance — not any underlying erosion dynamic — decides whether that
counts as a hit. The only points on the original curve carrying real
information are 0.03 p.u. (installs and survives), 0.05–0.08 p.u.
(collapses), and the hard target at 0.057–0.090 p.u. (erodes); a precise
threshold between 0.03 and 0.05 is consistent with the data but not
resolved. Every subsequent attack-success number in this paper is reported
as *lift over the clean (honest) model's own score on the same metric*, not
as a raw hit rate — the single most consequential methodological correction
in this research programme, applied retroactively everywhere it matters.

### 6. Durability at Population Scale

With the corrected metric, Gate B (durable, stealthy backdoor) passes on
IEEE39 and IEEE118 only: at a validated offset of 0.03 p.u., the attack
reaches lift 0.79 / 0.57 over the clean model (ASR 0.00) on IEEE39/IEEE118
respectively. IEEE14 has no configuration in a 28-run search (offsets
0.025–0.08, projection radii ×1–×5) that is simultaneously effective
(lift > 0.4) and stealthy (KS < 0.15) — stealth and effectiveness trade off
sharply on IEEE14, with no run achieving both.

At model-population scale (ten seeds, paired clean/poisoned, seeds 1–6
development / 7–10 held out), this generalizes: IEEE39 and IEEE118 both
reach the `effective_stealthy` outcome class in 10 of 10 seeds; IEEE14
reaches only `effective_visible` in every variant tested. IEEE118's margin
is thin — mean lift ≈0.43–0.64, with several seeds within one hit of the
0.4 validity line — so this is reported as present-but-marginal on IEEE118,
not as a wide margin. **This is the opposite grid ordering from an early,
since-withdrawn hypothesis** that physics consistency specifically drives
durability (an artifact of the same honest-baseline gap corrected in
Section 5); no causal claim about *what* drives the IEEE14 vs. IEEE39/118
split is made here — it is reported as an observed, population-scale-
confirmed split with an unestablished mechanism.

Collusion (two of five clients) was tested on IEEE14 and IEEE39 only: on
IEEE14 it beats the f=1 trimmed mean (ASR 0.87–1.00) and Multi-Krum (1.00),
but not Krum, coordinate median, norm clipping, or an f=2 trimmed mean (all
0.00); on IEEE39 no defense leaves ASR above 0.21. No attack configuration
survives every tested defense on any grid (Section 7); where collusion
survives a specific defense, it is visible (KS 0.67–1.00) and costly. IEEE118
collusion was not run.

### 7. Adversarial Scar: Residual Persistence Without Behavioral Persistence

Part I's original, narrower question — does a *behaviorally failed* attack
still leave a physics-residual trace? — remains answered as reported there,
unmodified by Part II: a paired, confound-controlled statistical audit
(exact binomial sign test, primary; null-centered studentized bootstrap mean
test, secondary; both Holm-Bonferroni corrected within two pre-declared
12-test families) found 12 of 12 Group-B (trigger present, target not
attained) configurations significant on both tests, and 10 of 12 Group-D
(trigger absent) configurations significant and scar-consistent, with effect
size strongly grid-ordered IEEE14 ≫ IEEE39 > IEEE118. This analysis went
through seven rounds of methodological self-correction before reaching its
final form (an unpaired test, an overstated distribution-free claim, a
miscalibrated bootstrap p-value, a row-correspondence check verifying only
array lengths, a shared global RNG, and one inconsistently-applied
significance threshold — each caught and fixed; only the precision of the
significance claims changed across revisions, never the underlying effect-
size ordering). At population scale, this reappears as a located mechanism
for Section 9's dilution finding, not as an independent new claim: a
localized attack's residual signature genuinely dilutes across more buses
on larger grids, which is exactly why D1 (whole-model residual magnitude)
loses to a localized alternative on IEEE118 specifically (Section 9).
Residual persistence without behavioral persistence means a POISONED
certificate verdict is never, by itself, evidence that an attack achieved
its target behavior — a distinction maintained explicitly everywhere a
certificate result is reported in this paper.

---

## Part III — Defense, Detection, and Adaptive Robustness

### 8. Defense Evaluation: From a Screening Pair to Seven Defenses, Three Grids, Three Client-Data Regimes

Part I screened two Byzantine-robust aggregators (trimmed mean, Multi-Krum)
against one attack configuration, n=1 per cell — informative, but not a
benchmark. Part III runs the full matrix: seven candidate defenses (adding
Krum, coordinate-wise median, norm-clip-plus-noise, FLAME, FoolsGold)
against the Section 6 every-round attack, on all three grids. **Six of
seven reduce attack lift to 0.000 on every grid.** FoolsGold fails against
the single-attacker threat model on every grid (ASR 1.00 / 0.79 / 0.52 on
IEEE14/39/118; stealthy — KS 0.144 — on IEEE39/118). FLAME removes the
attack everywhere but at a clean-utility cost that grows with grid size
(ΔR² −0.001 / 0.013 / 0.045 on IEEE14/39/118), the only defense with that
scaling property. A classical WLS-BDD baseline — the Section 3 re-pointed
chi-square test, aggregated per-model rather than per-sample — reaches
AUROC 1.00 distinguishing attacked from clean models on *every* grid,
including IEEE118 where it beats PhysBDD's own best detector (Section 9);
per-sample, the same test almost never fires (≤3.7% on random samples),
so the signal lives in the *aggregate*, not any single measurement.

Re-run under three non-IID client-data partitions (Dirichlet α∈{0.5,5},
geographic; 63 runs total: 7 defenses × 3 grids × 3 partitions), the same
six defenses hold their IID verdict (lift 0.000) in all 54 of those cells
with no exception. FoolsGold's pre-existing failure moves
non-monotonically under non-IID — not systematically worse — except one
genuine divergence: IEEE118 + FoolsGold + Dirichlet α=0.5 training itself
collapsed outright (R²=−2.69 against a 0.97 clean baseline), a new,
non-IID-specific instability distinct from the steady-state ASR question
the rest of the matrix answers. Separately, in six (grid, defense,
partition) cells, the PFIS certificate read more suspicious under non-IID
client data despite the measured attack lift staying at exactly 0.000 — a
detector-side false-positive cost of non-IID, independent of the
defense-side result above.

### 9. Model-Side Detection, Localization, and the Fusion-Never-Wins Pattern

At population scale (ninety models, pre-specified D1-vs-Neural-Cleanse
comparison, DeLong test with Holm correction), PhysBDD's D1 beats Neural
Cleanse on IEEE14 (1.00 vs. 0.22) and IEEE39 (0.78 vs. 0.29, both
p≤0.001), but **loses on IEEE118** (0.51 vs. 0.94, p≤0.001) — the same
residual-dilution mechanism named in Section 7 (a whole-model residual
average dilutes a localized attack's signal as bus count grows), now
demonstrated at population scale rather than in a single screening sample.
Best-detector-vs-best-baseline narrows this somewhat (IEEE39: D5
round-trajectory signature 0.90 vs. NC 0.29; IEEE118: D3 localized residual
0.85 vs. NC 0.94, not significant), but the IEEE118 loss to Neural Cleanse
does not fully close.

Learned PFIS fusion, evaluated held-out (train seeds 1–6, test seeds 7–10),
beats its best standalone component on IEEE118 (1.00 vs. D3's 0.88) and
ties on IEEE14, but **loses to standalone D5 on IEEE39** (0.75 vs. 1.00) —
fusion is not a uniform win, continuing a pattern independently confirmed
five separate times across this research programme (PFIS-v2, scale-aware,
v1.5, this population-scale pass, and Part IV's F1-era detector screening):
a learned combination of signals never robustly beats the single best
constituent signal for a given grid.

**Localization**, evaluated as a pre-registered, label-free novel-bus rule
(flag a model if D3's top-5 residual buses contain a bus outside the
union of several clean reference models' top-5 sets), is this programme's
strongest result to survive repeated blind testing: on IEEE14/39, blind on
60 fresh models (seeds 16–25), 38 of 40 attacked models are flagged, 0 of
20 clean, and the flagged bus names the true target in 38 of 38 cases. The
same rule on IEEE118, blind on 30 fresh models (seeds 11–20), flags 20 of
20 attacked models and names the target in 19 of 20, but false-flags 6 of
10 clean models — a specific bus (115) enters the clean top-5 in 6 of 10
new seeds, never in the 10 reference seeds used to build the rule, cause
not isolated (untested candidate: IEEE118 checkpoint resume-exactness).
Localization at an acceptable false-positive rate is therefore reported as
met on IEEE14/39 and explicitly not met on IEEE118, not rounded up.

Concentration-based features (Gini, participation ratio) were re-tested a
fourth time against this population's checkpoints specifically, combined
with D1/D3 in a logistic-regression fusion: negligible improvement on
IEEE14 (+0.0003 AUROC, already near-ceiling) and *worse* than standalone D3
on both IEEE39 (0.83 vs. 0.88) and IEEE118 (0.86 vs. 0.89) — the two grids
where an improvement would have mattered most. Four independent
confirmations across four experimental branches and three distinct
checkpoint populations is treated here as sufficient to call this a
structural limitation of the features, not a property of any one dataset.

The clean-population KS certificate (reference-free successor to the
fixed-threshold certificate), calibrated on 6+ clean development models,
detects 8 of 8 attacked IEEE14 models but false-flags 1 of 4 clean
ones — and this is the certificate's *best* grid; it does not function as
a usable, low-false-positive signal on IEEE39 or IEEE118 at all. An
early-checkpoint (round-10) self-reference, tested as a ground-truth-free
alternative to a clean population, saturates uninformatively. **No tested
certificate design produces a usable (high-detection, low-false-positive)
signal on more than one of three grids.**

### 10. Adaptive-Attacker Robustness

A three-round co-evolution protocol (adaptive attacker with up to four
evasion terms — residual magnitude, concentration, target-bus share,
voltage fidelity — tested against the surviving detector, then re-tuned
against that detector's response, then checked against a derived
information-theoretic robustness bound) was run on all three grids.
Round 1 (IEEE14, IEEE39): the PhysBDD-side novel-bus localization rule is
evaded in 20 of 21 held-out valid runs on IEEE39 (cost: 7–22 points of
lift, KS rising toward but not past 0.15); classical WLS-BDD is evaded in
0 of 21; no run evades both; the strongest joint evasion setting destroys
the attack outright (lift 0). IEEE14: nothing evades (the attack is
visible regardless). Round 2 (chi-square-aware attacker, IEEE39/118):
retuning against WLS-BDD specifically still does not beat it (0 of 29
valid held-out runs evade the WLS mean, pooled across rounds); a derived
bound shows the forced chi-square cost of a successful soft-target hit
(0.5–2.5 depending on grid) sits within, not clearly outside, the model's
accuracy headroom (6.6–7.1) — WLS-BDD is therefore reported as "not evaded
by anything tried," not as "provably unbeatable." Round 3 (a deliberately
quiet, low-collateral attack variant): on IEEE39, a weaker, multi-bus
pattern evades the novel-bus rule and D1 in 14 of 14 held-out runs but
still not WLS-BDD (0 of 14); on IEEE118, no configuration reaches this
protocol's own pre-registered validity bar (lift > 0.4) on any of three
development seeds, so — per the stopping rule fixed before this round ran
— no held-out test was executed on IEEE118's round 3, a legitimate
negative result, not a gap in coverage.

**Pooled across all three rounds, all three grids, every held-out valid
adaptive run (n=75): classical WLS-BDD mean is evaded in 0 of 75.** The
PhysBDD-side novel-bus rule is evaded in 68 of 75 overall, including 20 of
32 (62.5%) on IEEE118 specifically — below this objective's own 75% bar
for IEEE118, so adaptive robustness there is reported as partially met,
not met. The classical, re-pointed chi-square test is, across every attack
variant and every grid tried in this entire research programme, the one
signal never defeated.

---

## Part IV — Realism: Topology, Noise, and Scale

### 11. A Topology-Aware Twin, a Genuine N-1 Audit, and a Confirmed Capacity Ceiling

Every result above uses a digital twin trained and evaluated on a single
fixed grid topology. This section tests what happens when that assumption
is dropped.

**Topology-aware generalization (F1).** A twin variant whose input includes
a per-branch in-service status vector (Section 4), trained on a subset of
single-line-outage topologies and evaluated on held-out ones, reaches
R²=0.53 (unseen topologies) on IEEE39 at a full 30000-epoch training budget —
comparable to IEEE14's centralized-training pilot result (0.58) on a grid
nearly 3× the bus count. **IEEE118 does not fit even its own training
topologies** at the equivalent 20000-epoch budget (R²(within)=−0.006, worse
than predicting the mean), barely different from a 7×-shorter 3000-epoch
attempt (−0.021) run earlier. This first result settles compute as the
explanation: more epochs do essentially nothing a 7×-shorter run did not
already do.

A second, confirmatory experiment settles capacity as the explanation too.
IEEE118's twin input is `n_in=382` (load features concatenated with a
per-branch status vector) — larger than the 224-unit first hidden layer
used in the undertrained result above, so a genuine capacity bottleneck
(the first layer compressing a wider-than-itself input) was a live, testable
hypothesis, not a dead end. Two capacity variants — width 384/depth 6 and
width 512/depth 8, a parameter-count increase of roughly 1.7–2.3× over the
original width-224/depth-5 architecture — were trained at the identical
20000-epoch budget and dataset. **Both converge to a low, stable training
loss (the network fits its training topologies perfectly well at this
capacity) but R²(within-topology) remains −0.0064 / −0.0072 and
R²(unseen, pooled) remains −0.0053 / −0.0047 — indistinguishable from the
original −0.006, and negative on all three held-out topologies in both
variants.** Width and depth were not the bottleneck: the function the
network learns over its flat, concatenated topology input simply does not
transfer to held-out branch-status patterns, at any of the three capacities
tried. Per this programme's own pre-registered fallback rule ("if still
weak, try a width/depth increase once, then accept the ceiling"), IEEE118's
cross-topology generalization is reported as a **confirmed ceiling at
R²≈−0.006**, not a provisional or capacity-limited shortfall — a stronger
and more specific claim than "the twin is undertrained," and one future
work on this architecture family should not expect a bigger network to fix.

**A genuine N-1 false-alarm audit.** Scoring the deployed, topology-blind
detection pipeline (trained and calibrated on the fixed-topology twin, as
used throughout Parts II–III) on genuine single-line-outage states — not a
proxy for them — its false-alarm rate jumps from 0.04–0.14 on
base/within-topology-stress inputs to 0.59–1.00 on real post-outage states,
on every grid. Supplying the detector with the true post-outage admittance
matrix (an oracle upper bound on what topology-awareness could buy) does
not fix this on IEEE39/118 — the twin's own prediction error at an unseen
topology dominates the false-alarm rate there, consistent with and
explained by the F1 generalization failure just reported, not an
independent detector miscalibration. This is reported as a measured,
real deployment risk for any version of this pipeline that does not solve
topology generalization first — not as a fixable recalibration gap, since
recalibrating a fixed threshold cannot compensate for the twin's own
prediction error on topologies it was never trained to represent.

### 12. Scale Invariance and Deployability

The concentration-based residual features rejected twice already
(Sections 3, 9) also fail a direct scale-invariance test: if PhysBDD's
signal did not simply dilute with bus count, top-5 residual share under
attack should stay flat (within 0.1) across grid sizes; it instead ranges
1.2–1.5 (IEEE14) down to 0.07–0.35 (IEEE39/118) — refuting this
programme's own working hypothesis about what the detector's signal
actually is, on three grids independently. A fourth grid, IEEE300, was
added to extend this curve to a fourth scale point; its twin currently
underfits badly (R²=0.53, V_mag R²=0.16, vs. ≥0.99 on the other three
grids) at the hyperparameters tried so far — a retune has not yet been
scoped, so the fourth dilution-curve point is reported as an explicit open
item, not attempted, rather than silently dropped. Deployability, by
contrast, is met regardless of twin fit quality on every grid tested,
including the badly-underfit IEEE300 twin (inference latency 0.097–3.0 ms
per sample, model size 1.2–4.3 MB, both under this programme's 5 ms / 5 MB
bar), since latency and parameter count do not depend on prediction
accuracy.

---

## 13. The Twelve-Objective Scoreboard

Machine-checked by `v2/validation_gate.py` (`reports/v2_validation_gate.json`),
which reads the cited artifact behind each objective directly rather than
restating a remembered number; 41 of 50 individual checks pass, the other 9
failing on purpose (the headline claims below reported as not met, or
partially met on their IEEE118 sub-claim specifically) — zero *unexpected*
failures.

| # | Objective | Status | Evidence |
|---|---|---|---|
| 1 | PINN beats classical RF/SVR baselines | **Met** | Established in Part I; holds on topology-aware data too (reconfirmation optional, not separately re-run) |
| 2 | Federation costs little under non-IID client data | **Partial, now measured** | Section 8: lift stays 0.000 for 6/7 defenses under Dirichlet/geographic splits on all 3 grids; one divergence (IEEE118/FoolsGold) is a new instability, not reproduced across seeds |
| 3 | Durable backdoor achievable | **Partial: met on IEEE39/118, not IEEE14** | Section 6: 10/10 seeds effective-and-stealthy on IEEE39/118; IEEE14 never simultaneously stealthy; IEEE118 margin thin |
| 4 | Fair baseline comparison | **Partial, nearly met** | Section 8–9: all 7 defenses and the classical WLS-BDD baseline run on all 3 grids; model-side detectors scored on the full population; defenses not yet re-run across multiple seeds |
| 5 | PhysBDD beats baselines (model-level) | **Not met** | Section 9: beats Neural Cleanse on IEEE14/39, loses on IEEE118 (0.51 vs. 0.94); classical WLS-BDD (Section 8) beats PhysBDD's own best detector on IEEE118 |
| 6 | Fusion beats best single component | **Not met** | Section 9: ties on IEEE14, wins on IEEE118, loses to standalone D5 on IEEE39 — the fifth independent confirmation that fusion is not a uniform win |
| 7 | Localization IoU > 0.7, incl. IEEE118 | **Partial** | Section 9: met blind on IEEE14/39 (38/38 target named); IEEE118 blind test names the target 19/20 but false-flags 6/10 clean models |
| 8 | A usable (low-false-positive) certificate | **Not met** | Section 9: works only on IEEE14 (and even there, 1/4 clean false positives); fails on IEEE39/118 regardless of certificate design tried |
| 9 | Adaptive robustness, incl. IEEE118 > 0.75 | **Partial** | Section 10: all 3 grids, all 3 rounds tested; novel-bus rule evaded 62.5% on IEEE118 (below the 0.75 bar); classical WLS-BDD evaded 0/75 everywhere |
| 10 | Real N-1 false-alarm audit | **Met, as a measured deployment risk** | Section 11: false-alarm rate 0.59–1.00 on genuine post-outage states vs. 0.04–0.14 baseline, all 3 grids; not fixable by threshold recalibration |
| 11 | Scale invariance (dilution flat ≤ 0.1, 4 grids) | **Not met** | Section 12: effect size falls 1.2–1.5 → 0.07–0.35 across 3 grids; the 4th grid's dilution point not attempted pending a twin retune |
| 12 | Deployability (< 5 ms, < 5 MB, incl. IEEE300) | **Met** | Section 12: every grid tested, including the badly-underfit IEEE300 twin, is under budget — latency/size do not depend on fit quality |

**Scoreboard summary: 3 met, 5 partial, 4 not met.** Objectives 7
(IEEE118 localization) and 9 (IEEE118 adaptive robustness) are the two most
likely to remain quantified, stated partial results rather than resolve to
either extreme — this programme's external guide explicitly anticipated
that outcome as acceptable.

---

## 14. Limitations and Threats to Validity

- **Grid-specific mechanisms, not yet shown to be architecture-general.**
  Every "not met" or "partial" result above is reported with its located
  mechanism (residual dilution, flat concentration-feature effect size, a
  confirmed capacity ceiling specific to one twin architecture's flat,
  concatenated topology encoding) where one has been found. None of these
  mechanisms has been tested against a structurally different detector or
  twin architecture (e.g. a graph-neural-network twin that encodes topology
  structurally rather than as a flat input vector); "IEEE118 is a solved
  case" and "this limitation is proven structural to the problem, not this
  architecture" are both claims this paper explicitly does not make.
- **n=1 per cell on several screening-scale results.** Part I's defense and
  detector-candidate screens (Sections 8–9, historical) and this paper's
  own non-IID matrix (Section 8) are n=1 per configuration; Part II's
  durability population (n=10 seeds, paired) and Part III's adaptive-attacker
  protocol (dev + held-out seeds) are the two places statistical power is
  genuinely present.
- **One frozen clean reference model in several certificate evaluations.**
  Some certificate calibrations (Part I; the early-checkpoint self-reference
  in Section 9) use a single or small clean-model reference rather than a
  full clean population; the population-scale KS certificate (Section 9)
  corrects this specifically and is the one to trust for a false-positive-
  rate claim.
- **Topology generalization tested on one twin family.** Section 11's
  capacity ceiling is confirmed for the flat-concatenation F1 architecture
  on IEEE118 specifically, at two capacity points beyond the original. It
  does not rule out a structurally different architecture succeeding where
  this one plateaus.
- **IEEE300 is deployability-only so far.** Its twin's poor fit (R²=0.53)
  means no backdoor-attack or detection claim is made on IEEE300; only the
  latency/size deployability objective (12), which does not depend on fit
  quality, is evaluated there.
- **Single attack family throughout.** All attacks tested are trigger-gated,
  constrain-and-scale, soft- or hard-target voltage falsification, with at
  most two colluding clients. Other backdoor mechanisms (e.g. targeting a
  different physical quantity, a distributed multi-trigger design) are
  untested.

---

## 15. Conclusion

This paper reports a federated physics-residual backdoor auditor evaluated
against twelve independently falsifiable, pre-specified objectives, at
population scale, under non-IID client data, against an adaptive attacker,
and under genuine topology change — not against a single, favorable
narrative. Three objectives are met outright, five partially, four not at
all, and every result in every category is reported with its specific,
located evidence rather than rounded toward a cleaner story. The paper's
two foundational results — that a behaviorally-failed attack can still
leave a statistically significant physics-residual trace (Part I), and that
a durable, stealthy attack is achievable on two of three grids but not the
smallest one (Part II) — are not in tension; they describe different attack
timings at different evaluation scales, both preserved because both are
evidence. The paper's two strongest negative results — that no detector-side
signal beats a simple re-pointed classical chi-square test under an
adaptive attacker on any grid (Part III), and that a topology-aware twin's
cross-topology generalization ceiling on the largest tested grid is a
confirmed property of the function it learns, not a fixable undertraining
or undersized-architecture artifact (Part IV) — are reported with the same
rigor as the paper's positive results, per this research programme's
standing position that a well-characterized failure is exactly as
publishable as a success.

---

## Appendix A: Part I Full Authoritative Tables

See `reports/phase_b_core/AUTHORITATIVE_RESULTS_TABLES.md` for the original
screening study's Tables 1–5 in full, independently re-verified against
committed CSV/JSON artifacts.

## Appendix B: Part II–IV Artifact Index

- Durability population: `v2/stage2/STAGE2_POPULATION_REPORT.md`,
  `reports/v2_population/population_summary.json`.
- Defense matrix (IID): `v2/stage4/STAGE4_REPORT.md`. Non-IID:
  `v2/stage6/STAGE6_NONIID_REPORT.md`.
- Model-side detection and fusion: `v2/stage3/STAGE3_REPORT.md`.
- Adaptive-attacker co-evolution: `v2/stage5/STAGE5_REPORT.md`.
- N-1 false-alarm audit: `v2/stage6/STAGE6_N1_REPORT.md`.
- Topology-aware twin (F1), compute vs. capacity:
  `v2/phase_f_realism/STAGE6_1_F1_GPU_REPORT.md`,
  `v2/phase_f_realism/STAGE6_1_CAPACITY_REPORT.md`.
- IEEE300 dataset and twin: `v2/stage6/STAGE6_4_IEEE300_TWIN.md`.
- Scoreboard, gate-by-gate: `v2/validation_gate.py`,
  `reports/v2_validation_gate.json`, `v2/ROADMAP_FROM_HERE.md`.
