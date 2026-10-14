# Adversarial-Scar Audit — Revision History

Companion document to `PHASE_B_CORE_REPORT.md` §19b and `scar_audit_analysis.py`.
This file exists because the statistical method used to support the adversarial-scar
finding did not arrive correct on the first attempt — it went through 7 rounds of
review, each catching one specific, real defect. That history is preserved here in
full (per explicit instruction: "the paper itself should present the final corrected
method rather than narrating every intermediate mistake," but the history itself is
useful for reproducibility and should not be deleted). Read this file if you want to
know *why* the final method looks the way it does; read `PHASE_B_CORE_REPORT.md` §19b
if you just want the final, defensible result.

Zero new model training occurred across any revision. Every pass re-analyzed the same
already-saved `predictions.npz` arrays from the 12 Phase-B Core runs plus the frozen
Phase-3 clean reference model.

---

## Starting point: the question

Phase-B Core's main result is RED — late-round-only attack injection does not let the
backdoor survive to the final federated checkpoint on any grid (§18). That answers a
behavioral-persistence question. A separate, narrower question remained open: **does
the failed attack leave any detectable trace in the physics residual, even though it
did not achieve its target behavior?** The original `PHASE_B_CORE_REPORT.md` recorded
an informal version of this ("PFIS_mean_triggered stays elevated on IEEE14 despite
ASR≈0, certificate reaches POISONED there") but never put it through a real
statistical test. That gap is what this audit closes.

---

## Revision 1 (first pass): the initial, flawed comparison

**What was done.** Defined Group B (trigger present, target NOT attained) and Group D
(trigger absent) from the existing `test_trigger_mask`/`target_attained` arrays.
Compared each run's Group B residuals against the clean reference model's **entire
test-set residual distribution** using a two-sample Kolmogorov-Smirnov (KS) test.

**What was wrong, and why it mattered.** Two separate problems, caught in sequence:

1. **Confound**: triggered inputs occupy a higher-load corridor. A clean model's
   residual is already somewhat elevated there before any attack exists. Comparing
   Group B against the clean model's *overall* residual distribution (mixing in the
   easier, untriggered majority of samples) conflates "the attack did something" with
   "triggered inputs are just harder for any model." The same issue existed for the
   Group D comparison, which was run against the clean model's full distribution too.
2. **Statistical test validity**: clean and attacked residuals are evaluated on the
   *same* input rows — they are paired observations, not independent samples. An
   unpaired two-sample KS test assumes independence; applying it to paired data does
   not produce a correctly calibrated p-value. This flaw was identified one round
   later than the confound issue (Revision 3→4), not simultaneously, because it is a
   more subtle problem and only became apparent once the comparison was otherwise
   cleaned up.

**Holm-Bonferroni was applied correctly from this point on** (within a 12-test family
for Group B, a separate 12-test family for Group D) — that part of the methodology
did not need correction later.

---

## Revision 2: confound control for Group B

**Fix.** Replaced "Group B vs. clean model's full test-set residual" with "Group B vs.
clean model's residual on the *same trigger-input subset*" — i.e., restricting the
clean reference to the same higher-load corridor the attacker actually targets, so
both sides of the comparison are drawn from the same input region.

**Added.** Explicit Holm-adjusted p-values in the reported table (not just raw
p-values with a bare significant/not-significant label), an explicit ratio definition
(`ρ = mean(R_attacked,B) / mean(R_clean,trigger-subset)`), and a sanity check that the
clean reference's mean/std/median/min were not pathologically close to zero (which
would have made the large IEEE14 ratios a division artifact rather than a real
effect — confirmed they were not).

**Result at this point.** 10 of 12 Group B configurations significant.

---

## Revision 3: confound control for Group D

**What was still wrong.** Revision 2 fixed Group B but left Group D's comparison
unchanged — still "Group D vs. clean model's full test-set residual." This was
pointed out explicitly: Group D membership (trigger absent) does not itself depend on
the attack, so the right fix here is not a confound control but a stricter
same-index match — compare Group D's attacked residual against the clean model's
residual on the *identical* Group D row indices, not an unmatched population.

**Fix.** Re-ran Group D using the clean model's residual restricted to the same
boolean mask used to select Group D in the attacked run. Holm-corrected within its own
family of 12, kept separate from Group B's family (two different hypotheses), with a
pooled 24-test check run for transparency (found 0 disagreements with the per-family
correction — this held at every subsequent revision too).

**Result at this point.** Group D: 10/12 significant (IEEE118 λ=10 was the only
genuinely new null result after matching, consistent with that grid's known
sub-installation-threshold behavior at the lowest tested λ).

---

## Revision 4: the statistical test itself was invalid (paired, not independent)

**What was wrong.** Both revisions above still used the two-sample KS test for
significance. This is the deeper problem flagged at this round: clean and attacked
residuals are evaluated on the *same input rows* in every comparison in this audit —
they are paired observations. An unpaired test's p-value is not calibrated for paired
data, and no amount of Holm correction can repair an invalid input p-value; Holm only
controls the false-positive rate across a family of *already-valid* tests.

**Fix, first attempt.** Replaced the significance claim with:
- A **Wilcoxon signed-rank test** on the paired difference `d_i = R_attacked,i -
  R_clean,i`.
- A **sign-flip permutation test** on `mean(d)`, described at this point as
  "distribution-free, no symmetry assumption" — this description was itself wrong,
  and was caught and corrected in Revision 6, not this one.
- The KS statistic was kept, but demoted to a purely descriptive measure of
  distributional separation, never used again for a significance claim.

**Result at this point.** Group B: 11/12 significant (Wilcoxon). Group D: 10/12
significant, scar-consistent, plus one case (IEEE39 λ=10) where Wilcoxon found a
*significant negative* shift — flagged at the time as needing further investigation
of whether it was outlier-driven, which the next revisions pursued.

---

## Revision 5: the bootstrap "p-value" was never actually a p-value

**What was wrong.** In parallel with the Wilcoxon test, a bootstrap procedure
estimated significance by resampling `mean(d)` from the **observed** sample (whose
mean is, by construction, centered on the observed effect, not on zero) and checking
how often zero fell on the other side of the resampled distribution. This is not a
calibrated test of H0: mean(d)=0 — it describes uncertainty in the observed mean, not
whether that mean differs from the null value. A valid CI and an invalid significance
test were being conflated.

**Fix.** Split this into two separate, correctly-labeled pieces:
- `bootstrap_mean_ci()`: a percentile bootstrap CI on `mean(d)` — kept, but
  relabeled explicitly as **descriptive only, not a hypothesis test**.
- `null_centered_bootstrap_test()`: a new, properly constructed test — the sample is
  first shifted so its mean is exactly 0 (enforcing H0), *then* resampled, and a
  studentized statistic from each resample is compared against the studentized
  statistic from the original, unshifted data (Efron & Tibshirani, 1993, ch. 16 — the
  standard valid construction for a bootstrap test of a mean against a fixed value).

**Also fixed in this round**: an outlier diagnostic was requested for the IEEE39 λ=10
Group D anomaly flagged in Revision 4 — a trimmed-mean sensitivity check showing the
most negative 10% of the 402 samples carried 54.6% of the total negative mass, with
one point (-2.17) over 3x the next-most-extreme value.

**Result at this point.** Group B: 11/12 significant on the new mean test too. Group
D: 10/12 significant, with IEEE39 λ=10 confirmed as a real but outlier-influenced
negative mean effect, not a typical-case shift.

---

## Revision 6: Monte Carlo reporting precision, reproducibility, and verification depth

Four separate, smaller issues were raised and fixed together in this round:

1. **Monte Carlo p-value floor.** When zero bootstrap resamples (out of 20,000) were
   as extreme as the observed statistic, the p-value was being reported as a literal
   `0.0`. Fixed to the standard `(b+1)/(n_boot+1)` estimator (Davison & Hinkley, 1997),
   which for `b=0` and `n_boot=20000` gives `p ≈ 5.00e-05` — explicitly labeled as the
   *minimum attainable* plus-one estimate at this simulation size, not a claim that
   the true p-value is bounded below it.
2. **Degenerate resamples.** The null-centered bootstrap test could in principle draw
   a resample with zero variance (undefined studentized statistic). This was being
   silently handled by assigning a statistic of 0 with no record of how often it
   happened. Fixed to count and report these explicitly — the final count across all
   24 configurations × 20,000 resamples each was **zero**.
3. **Reproducibility.** All bootstrap routines had been sharing one global NumPy RNG,
   meaning results could in principle depend on call order. Fixed to give every
   bootstrap call its own deterministically-seeded generator, derived from
   `(grid, lambda, group, test-name)`.
4. **Operating-condition identity, strengthened.** The existing check (comparing
   `y_true` arrays for elementwise equality between clean and attacked runs) was
   upgraded to a stronger, code-path-level proof: both the clean training pipeline
   (`federated_trainer.py`) and the attack pipeline (`run_late_attack.py`) call the
   *identical* `build_client_datasets()` function, which loads `X_test` from one
   static file (`data/processed/{grid}/splits/pinn.npz`) that git history shows was
   written once, in the initial commit, and never modified since (hash-stable).

**Result at this point.** No significance calls changed numerically in any
meaningful way (the floor-corrected p-values are still far below any threshold where
it mattered); what changed was that every number in the tables became independently
reproducible and honestly bounded.

---

## Revision 7: one labeling inconsistency

**What was wrong.** In the Group B mean-test table, IEEE39 at λ=10 had a Holm-adjusted
p-value of **0.0490** — below the stated 0.05 threshold — but was labeled "No
(borderline)," i.e., treated as non-significant. This was a real inconsistency, not a
defensible judgment call: a result cannot be privately held to a stricter threshold
than the one stated and used for every other cell in the same table, just because it
landed close to the boundary.

**Fix.** Relabeled as "Yes (borderline)." The caution about Monte Carlo sensitivity at
this margin was moved into prose, where it belongs, rather than expressed by silently
flipping the significance call: *"nominally significant, but close enough to the
0.05 threshold, under a Monte Carlo procedure, to warrant caution rather than
confident emphasis... reported here as significant-but-borderline, not reclassified
as non-significant after the fact."*

**Result at this point (final).** Group B: **12/12** significant on both the sign
test and the mean test. Group D: **10/12** significant on the sign test.

---

## Why the sign test became primary (a change folded in across Revisions 4-7)

Across these revisions, the primary inferential test shifted from Wilcoxon to an
**exact binomial sign test** on `sign(d_i)`. Reason: Wilcoxon's nominal null
distribution assumes the paired differences are symmetric about their median, which
several configurations visibly violate (skew as extreme as -5.96 on IEEE39 λ=10 Group
D). The sign test requires only `P(d_i > 0) = 0.5` under the null — no symmetry
assumption — making it the more defensible primary claim about *direction*. The
null-centered bootstrap test became the secondary claim about *mean magnitude*, a
related but logically distinct question (a typical-case directional tendency and a
reliably nonzero average are not the same claim, and the two tests can and did
disagree in one case — see below).

---

## Final result (as recorded in `PHASE_B_CORE_REPORT.md` §19b)

- **Group B** (triggered, target not attained): 12/12 configurations significant on
  the sign test; 12/12 also significant on the mean test (one of them,
  IEEE39 λ=10, significant-but-borderline at p=0.049).
- **Group D** (never triggered): 10/12 configurations significant on the sign test,
  scar-consistent direction. IEEE118 λ=10 is a clean null on both tests. IEEE39 λ=10
  is an **outlier-sensitive negative mean effect** — no typical-case directional
  asymmetry (sign test: 185 vs. 217, not significant), but a significant negative
  mean, substantially attributable to a small number of extreme samples (confirmed by
  a trimmed-mean sensitivity analysis: the effect shrinks from -0.0286 raw to -0.0108
  at 20% trim but does not fully vanish).
- Effect size is strongly grid-ordered (IEEE14 >> IEEE39 > IEEE118) and was **unchanged
  across every revision** — only the precision, validity, and honesty of the
  significance claims changed as the method was progressively corrected.

**What this does not establish**, stated explicitly in every downstream document:
detectability without already knowing the trigger definition; generalization to other
attack mechanisms; generalization across independently-trained clean-model instances
(one frozen Phase-3 reference model per grid was used throughout); or that the tested
attack achieved its target behavior (it did not — the Phase-B Core RED verdict in §18
is unchanged by any of this).

---

## Durable artifacts

- `experiments/phase_b_core/scar_audit_analysis.py` — the final-form script (includes
  the sign test, the null-centered bootstrap test, the Holm-Bonferroni correction with
  explicit raw-to-adjusted trace printing, the trimmed-mean sensitivity analysis, and
  the verification checklist described above).
- `reports/phase_b_core/scar_audit_trace.txt` — a saved run's full console output,
  including every raw and Holm-adjusted p-value, for independent inspection without
  re-running the script.
- This file — the record of how the method got here, kept so the final result is not
  mistaken for having been correct on the first attempt.
