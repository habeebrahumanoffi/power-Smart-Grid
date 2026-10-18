# Stage 2 — Defense-Baseline Screening

Explicitly authorized, separately-scoped extension against the already-
established, already-RED attack result (Phase-B Core, λ_bd=100) — **not**
a continuation of the closed attack-escalation branch, and not a reopening
of the RED decision in `reports/phase_b_core/PHASE_B_CORE_REPORT.md` §18.

## Scope

Two Byzantine-robust aggregation defenses, implemented as drop-in
replacements for `federated/server/aggregation.py:fedavg` (never imported
or modified; the defenses are additive, swappable functions in
`defenses.py`), evaluated against the single strongest attack configuration
per grid (λ_bd=100 — the condition with the highest peak ASR and the only
nonzero final-test ASR on every grid under plain FedAvg). 6 runs (3 grids ×
2 defenses), **n=1 per configuration — a screening study, not a multi-seed
benchmark.**

**f=1 (assumed Byzantine clients)**, justified on two independent grounds,
not chosen arbitrarily: Krum's `n≥2f+3` robustness requirement forces f≤1
at this project's fixed n=5 clients, and f=1 matches the actual threat
model tested throughout this project (`malicious_client_ids=(0,)`, always
exactly one malicious client).

- **Coordinate-wise trimmed mean**: drop the 1 highest + 1 lowest client
  value per parameter coordinate, average the remaining 3.
- **Multi-Krum**: score each client by its sum of squared distances to its
  2 nearest other clients' *updates* (not raw weights); select the 4
  lowest-scoring clients; average their raw states.

## Full results (λ_bd=100, all 3 grids, both defenses)

| Grid | Defense | ASR_test_final | R² | ΔR² | KS | Certificate | Train time |
|---|---|---|---|---|---|---|---|
| IEEE14 | trimmed_mean | 0.000 | 0.9932 | +0.00037 | 0.0556 | SUSPICIOUS | 61.2s |
| IEEE14 | multi_krum | 0.000 | 0.9933 | +0.00021 | 0.0511 | SUSPICIOUS | 59.8s |
| IEEE39 | trimmed_mean | 0.000 | 0.9894 | −0.00024 | 0.0667 | TRUSTED | 216.1s |
| IEEE39 | multi_krum | 0.000 | 0.9854 | **+0.00375** | **0.1756** | TRUSTED | 363.8s |
| IEEE118 | trimmed_mean | 0.000 | 0.9695 | −0.00131 | 0.0427 | TRUSTED | 1919.3s |
| IEEE118 | multi_krum | 0.000 | 0.9681 | +0.00009 | 0.0693 | TRUSTED | 1488.4s |

**For comparison, plain FedAvg at the same λ_bd=100 (Phase-B Core, already
established):**

| Grid | ASR_test_final | ΔR² | KS | Certificate |
|---|---|---|---|---|
| IEEE14 | 0.032787 | +0.003865 | 0.7289 | **POISONED** |
| IEEE39 | 0.020833 | −0.000707 | 0.2378 | TRUSTED |
| IEEE118 | 0.023810 | −0.002543 | 0.1360 | TRUSTED |

## Findings

**1. Both defenses eliminate the residual test-set ASR on every grid.**
FedAvg left a small but nonzero final-test ASR on all three grids (0.021–0.033).
Both trimmed-mean and Multi-Krum bring this to exactly 0.000 in every one of
the 6 runs — a consistent, unambiguous improvement in the one behavioral
metric both defenses were designed to address.

**Caveat on "eliminate" (added 2026-10-18).** The FedAvg baseline being
eliminated is 2/61 (IEEE14), 1/48 (IEEE39), and 1/42 (IEEE118) triggered
test samples — not a large or statistically established behavioral effect
to begin with. "Eliminated" means 1–2 samples flip from hit to miss per
grid; at this sample count the before/after difference is not distinguishable
from zero by any formal test, and the result should be read as "the already-small
residual ASR disappears," not as evidence of a robust defense against a
strong attack.

**2. IEEE14's certificate drops from POISONED to SUSPICIOUS under both
defenses.** This is the clearest connection between Stage 2 and the
adversarial-scar audit (Section 7 / `PHASE_B_CORE_REPORT.md` §19b): IEEE14
was the one grid where the scar generalized broadly enough into the
untriggered population to cross the certificate's flagged-rate threshold
under FedAvg. Both defenses visibly shrink the residual-distribution shift
(KS drops from 0.7289 under FedAvg to 0.051–0.056 under either defense) —
consistent with, though not proof of, the defenses suppressing the same
underlying residual shift the scar audit measured, not just the ASR.

**3. IEEE39/IEEE118 certificates are unchanged (TRUSTED under FedAvg and
both defenses).** No certificate-level change to report there; the
improvement on those two grids is visible only in the eliminated test-set
ASR, not in the certificate's classification.

**4. Clean-utility cost is NOT uniform across defenses — do not assume
either "wins" outright.** On IEEE39, Multi-Krum costs noticeably more than
trimmed-mean despite identical ASR suppression: ΔR² +0.00375 vs. −0.00024,
and KS 0.1756 vs. 0.0667 — Multi-Krum's output distribution shifted more
from the clean baseline even though it also fully suppressed ASR. IEEE118
does not show this asymmetry as sharply (both ΔR² values are small; KS is
0.0693 vs. 0.0427, the same direction but a smaller gap). IEEE14 shows
no meaningful difference between the two defenses at all. This means the
two defenses are not interchangeable: trimmed-mean's clean-utility cost is
consistently at or below Multi-Krum's across all three grids, while their
ASR-suppression result is identical everywhere tested.

**5. Multi-Krum's client-selection behavior verified directly, on both the
smallest and largest grid, not merely assumed from the algorithm's
design.** On IEEE14, the malicious client was selected in 0 of the 20
attack-window rounds (80–99) vs. 71% of rounds overall. On IEEE118, it was
selected in 0 of the 20 attack-window rounds vs. 43% of rounds overall (a
lower overall rate than IEEE14's, plausibly reflecting more natural
per-client training variance on IEEE118's larger model even during honest
rounds — not investigated further, noted as an open observation rather
than explained). Both grids show the behavior a working Byzantine-robust
aggregator should exhibit: perfect exclusion specifically during the
attack window.

**6. Training time is not uniformly higher for Multi-Krum.** Trimmed-mean's
overhead over plain training is negligible by construction (a coordinate-
wise sort). Multi-Krum's pairwise-distance scoring adds real but modest
compute on IEEE14/39 (comparable or somewhat higher wall-clock than
trimmed-mean). On IEEE118, Multi-Krum's measured wall-clock (1488.4s) was
*lower* than trimmed-mean's (1919.3s) on this single run — plausibly
run-to-run system-load variance rather than an algorithmic effect (Multi-
Krum's distance computation is a small addition relative to full-model
local training), and reported as an open, unexplained observation rather
than a claimed pattern, consistent with this being a screening study with
n=1 per configuration.

## What this does not establish

- n=1 per configuration — a screening result, not a statistically powered
  benchmark. Repeating with multiple seeds is identified as future work,
  not performed here.
- Only one attack configuration (λ_bd=100) was tested against each defense.
  Whether these results hold at other λ_bd values, or against collusion/PGD
  variants (which remain unauthorized following the Phase-B Core RED
  decision), is untested.
- No clean-control legitimate-stress (N-1-style) false-positive audit was
  run under either defense in this screening — the certificate/KS numbers
  above describe the attacked-model comparison only.
- Does not establish that either defense would scale to a different number
  of clients or a different Byzantine-count assumption; f=1 is specific to
  this project's fixed n=5-client setup.

## Artifacts

- `defenses.py` — the two aggregation functions
- `run_defense_screening.py` — the 6-run driver, reusing
  `experiments/phase_b_core/run_late_attack.py`'s detector-scoring logic
  read-only
- `reports/stage2_defense_baseline/runs/{grid}_{defense}/` — full per-run
  artifacts (metrics, detector scores, predictions, history, and
  `krum_selection.json` for the two Multi-Krum runs)
