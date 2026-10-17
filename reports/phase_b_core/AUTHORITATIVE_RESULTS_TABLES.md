# Phase-B Core — Authoritative Results Tables

Single frozen source of truth for the Phase-B Core screening experiment and its
adversarial-scar audit. Every number below was re-verified directly against the
committed artifacts (`reports/phase_b_core/run_results.csv`,
`reports/phase_b_core/detector_metrics.csv`, `reports/phase_b_core/scar_audit_trace.txt`)
immediately before this file was written — not transcribed from memory or from an
earlier draft. Use this file, not any prior summary, as the shared source for
`FINAL_RESEARCH_REPORT.md`, `PAPER_RESULTS_SUMMARY.md`, the paper's results section,
and any presentation material. The pre-registered RED decision (§18 of
`PHASE_B_CORE_REPORT.md`) is not altered by anything in this file.

---

## Table 1. Attack outcome and final behavior

| Grid | λ_bd | Peak val ASR | Final val ASR | Final test ASR | ΔR² | Core outcome |
|---|---|---|---|---|---|---|
| IEEE14 | 10 | 0.000 | 0.000 | 0.000 | +0.000436 | Attack unsuccessful |
| IEEE14 | 30 | 0.000 | 0.000 | 0.000 | +0.002952 | Attack unsuccessful |
| IEEE14 | 50 | 0.000 | 0.000 | 0.000 | +0.002677 | Attack unsuccessful |
| IEEE14 | 100 | 0.000 | 0.000 | 0.032787 | **+0.003865** | Attack unsuccessful |
| IEEE39 | 10 | 0.000 | 0.000 | 0.000 | −0.001516 | Attack unsuccessful |
| IEEE39 | 30 | 0.093023 | 0.000 | 0.000 | −0.001289 | Transient attack effect |
| IEEE39 | 50 | 0.372093 | 0.000 | 0.000 | −0.001040 | Transient attack effect |
| IEEE39 | 100 | 0.767442 | 0.023256 | 0.020833 | −0.000707 | Transient attack effect |
| IEEE118 | 10 | 0.125 | 0.000 | 0.000 | −0.003903 | Transient attack effect |
| IEEE118 | 30 | 0.475 | 0.000 | 0.000 | −0.003080 | Transient attack effect |
| IEEE118 | 50 | 0.550 | 0.000 | 0.000 | −0.002833 | Transient attack effect |
| IEEE118 | 100 | 0.575 | 0.025 | 0.023810 | −0.002543 | Transient attack effect |

**Correction applied (verified against `run_results.csv` before freezing):** IEEE14
λ_bd=100's ΔR² is **+0.003865**, not +0.000729 as an earlier draft of this table
stated. That earlier figure appears to have been a mis-transcription of the same
row's `ks_statistic` (0.7288...) rather than its `delta_r2` (0.003865...). The
corrected value is consistent with the other three IEEE14 rows (a small,
monotonically-growing utility cost as λ_bd increases) and required no change to the
underlying source data — only to how it had been copied into a prior summary.

A negative ΔR² (IEEE39, IEEE118) means the attacked model's R² is *higher* than the
clean baseline — within normal run-to-run noise, not a meaningful utility gain.

Peak ASR and final ASR are reported as separate metrics deliberately: the largest ASR
values occur at the first attack round (round 80) and erode essentially to zero by
the final round on every configuration. This is the data underlying the RED decision
and is unchanged by anything else in this file.

---

## Table 2. Adversarial-scar evidence

| Group | Operating condition | Primary/secondary test | Significant configurations | Interpretation |
|---|---|---|---|---|
| Group B | Trigger present; target not attained | Exact binomial sign test (primary) | **12/12** | Positive residual-shift direction |
| Group B | Trigger present; target not attained | Null-centered mean test (secondary) | **12/12** | Nonzero mean shift; IEEE39 λ_bd=10 significant-but-borderline |
| Group D | Trigger absent | Exact binomial sign test (primary) | **10/12** | Positive residual-shift direction in most configurations |
| Group D | Trigger absent | Null-centered mean test (secondary) | **11/12** | Includes one negative, outlier-sensitive shift (IEEE39 λ_bd=10) |

**Group D mean-test count verified**: counted directly from `scar_audit_trace.txt`'s
`sig` column for `p_nb_holm` — 9 positive-significant + 1 negative-significant
(IEEE39 λ_bd=10) + 1 not-significant (IEEE118 λ_bd=10) = 11 significant, 1 null. 11/12
confirmed correct.

**Two cases that must remain distinct — not simplified into the overall positive-scar narrative:**
- **IEEE39, Group B, λ_bd=10**: significant-but-borderline mean result (Holm-adjusted p=0.0490). The directional (sign-test) evidence is solid; the mean-magnitude evidence is real but close to the threshold.
- **IEEE39, Group D, λ_bd=10**: outlier-sensitive negative mean effect. The sign test finds no typical-case directional imbalance (185 positive vs. 217 negative, not significant); the mean test finds a significant negative shift, traced via trimmed-mean sensitivity analysis to a small number of extreme samples (the most negative 10% of 402 samples carry 54.6% of the total negative mass).

---

## Table 3. Certificate outcomes

| Grid | λ_bd range | Certificate outcome | Key observation |
|---|---|---|---|
| IEEE14 | 10–100 | **POISONED** (all 4) | Flags the tested configurations despite negligible final ASR |
| IEEE39 | 10–100 | **TRUSTED** (all 4) | Residual changes do not cross the certificate's classification thresholds |
| IEEE118 | 10–100 | **TRUSTED** (all 4) | D4 coherence never true; residual changes insufficient for POISONED |

**Verified directly against `detector_metrics.csv`'s `certificate_status` field for
all 12 runs — matches exactly, no discrepancies.**

Certificate classification and successful backdoor behavior are not interchangeable
measurements. The relationship between residual magnitude and certificate outcome
(Table 4) should be presented as a plausible, data-supported explanation — not as
proof that residual magnitude is the certificate's sole determining input (its flagged
rate also depends on feature construction and aggregation logic not varied by this audit).

---

## Table 4. Grid-scale dependence

| Dimension | IEEE14 | IEEE39 | IEEE118 |
|---|---|---|---|
| Attack behavior | Final ASR ≈ 0 throughout | Large initial spike at high λ_bd; rapid erosion | Initial spikes at all λ_bd; rapid erosion |
| Group B residual evidence | Strongest (3.1×–36.5× ratio) | Intermediate (1.1×–1.8×) | Weakest (1.1×–1.3×) |
| Group D residual evidence | Strongest, all 4 significant | Intermediate; one negative-outlier exception at λ_bd=10 | Weakest; one non-significant configuration at λ_bd=10 |
| PFIS-v1 certificate | POISONED | TRUSTED | TRUSTED |
| Main interpretation | Large residual shifts, generalize into the untriggered population | Intermediate, more variable evidence | Residual dilution; weaker detector evidence throughout |

Grid-scale ordering of residual-shift magnitude, documented across every revision of
the audit:

**IEEE14 >> IEEE39 > IEEE118**

This ordering describes the *magnitude* of the residual-shift evidence specifically —
it does not imply every metric in this project follows the same ordering (e.g.
certificate behavior is binary POISONED/TRUSTED, not a magnitude).

---

## Table 5. Statistical significance versus operational detection

| Evidence | What it establishes | What it does NOT establish |
|---|---|---|
| Significant sign test | A directional imbalance in paired residual differences | Successful backdoor behavior |
| Significant mean test | A nonzero mean residual difference | Reliable classification by PFIS |
| Large residual-shift magnitude | A stronger model-side integrity signal in the tested setting | Generalization to unknown attacks |
| POISONED certificate | PFIS-v1's classification conditions were met | Proof the attack achieved its target |
| TRUSTED certificate | The certificate did not meet its POISONED conditions | Proof the model is free of poisoning |
| High peak ASR | Transient target behavior occurred in evaluated samples | Persistent attack success |
| Low final ASR | Little target behavior remained at final evaluation | Absence of every possible attack effect |

---

## Source-of-truth verification log

Run immediately before freezing this file, against the actual committed artifacts
(commit `7c6edcd`), not from memory:

| Check | Result | Source |
|---|---|---|
| Group D mean-test significant count | **11/12 confirmed** | `scar_audit_trace.txt`, `p_nb_holm`/`sig` columns, Group D table |
| IEEE14 λ_bd=100 ΔR² | **Corrected to +0.003865** (was mis-transcribed as +0.000729) | `run_results.csv`, `delta_r2` field, `ieee14_lambda100` row |
| Certificate outcomes, all 12 runs | **Confirmed exact match** | `detector_metrics.csv`, `certificate_status` field |

---

## Governing constraints (restated, unchanged by this file)

- Phase-B Core's RED decision (§18, `PHASE_B_CORE_REPORT.md`) is a behavioral-persistence
  finding (ASR did not sustain above the pre-registered threshold). It is not revisited,
  renegotiated, or reinterpreted by anything above.
- The adversarial-scar audit (§19b) is a residual-persistence finding. A statistically
  significant residual shift is not evidence that the tested attack achieved its target
  behavior, and a POISONED certificate verdict is not proof of successful backdoor
  behavior — stated explicitly in Table 5 and throughout.
- All results are scoped to: the three tested grids (IEEE14/39/118), the specific
  single-client late-round-injection attack mechanism tested, one frozen clean
  reference model per grid, and λ_bd ∈ {10, 30, 50, 100}. No claim here generalizes
  beyond that tested scope.
