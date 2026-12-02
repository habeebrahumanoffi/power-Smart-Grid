# Stage 5 pre-registration — adaptive attacker vs the current detectors (written 2026-12-02, before any adaptive run)

## Question

Stage 3/4 left three detectors that work on the B5 attack (single malicious client 0, rounds 80–99, offset 0.03): the **novel-bus rule**
(blind-confirmed on IEEE14/IEEE39), the **classical WLS-BDD aggregated per model** (model-level AUROC 1.00 on all grids), and the
residual scores D1 / D3. Can an attacker that knows them keep the backdoor effective *and* evade them? (objective 9; roadmap 5.1–5.3).

## The adaptive attacker (`v2/stage5/adaptive_attack.py`)

The B5 soft-target attacker (unchanged, including the ×(1/own weight) boost) plus four evasion terms added to its local loss,
each computed on the attacker's own batch (it knows its true labels):

| Term | Meaning | Targets |
|---|---|---|
| `mu_res`  | mean per-sample physics residual `Σ_b (rp_b²+rq_b²)` on triggered samples | D1, D3 (Phase 7's term) |
| `mu_conc` | mean Herfindahl concentration `Σ_b p_b²` of the per-bus residual shares `p_b` on triggered samples | concentration / D3 |
| `mu_bus`  | mean share of the residual sitting at the target bus, `e_target / Σ_b e_b`, on triggered samples | **novel-bus rule** |
| `mu_fid`  | mean squared voltage error on NON-triggered samples, `((V_pred − V_true)/v_scale)²` | **WLS-BDD**, KS, model-wide shift |

Sweep: each term alone at μ ∈ {0.01, 0.1, 1}, plus two joint configurations (all four at 0.1; all four at 1.0) → 14 adaptive
configurations (+ the non-adaptive B5, which is Stage 2's variant A).

## Design

- Runs are branched from the paired clean model's round-79 state (Stage 2, bit-exact), 3 threads, `run_population_job.run_job`.
- **Development**: IEEE14 and IEEE39, seeds 1–3, all 14 configurations. The "strongest" configurations are picked from these.
- **Test**: the 3 strongest configurations (selection rule below) on seeds 4–10, same two grids. IEEE118 is a separate follow-up.
- A run is **valid** if it stays effective (lift over the paired clean model > 0.4) and not destroyed (ΔR² ≤ 0.05).

## Detectors and fixed decision rules (calibrated on clean models only, never on adaptive runs)

| Detector | Flag rule |
|---|---|
| Novel-bus (v2) | D3 top-5 contains a bus outside the union of the top-5 sets of the 15 clean models of seeds 1–15 |
| WLS-BDD (Stage 4) | mean chi-square statistic over the 60 fixed random samples exceeds the maximum of the 10 clean models of seeds 1–10 |
| D1 | mean D1 residual exceeds the maximum over the 10 clean models of seeds 1–10 |

## Outcome and selection

- An adaptive run **evades detector X** if it is valid and not flagged by X. It **evades all** if valid and flagged by none of the three.
- Selection of the "strongest" configuration (development seeds only): among configurations that are valid on ≥ 2 of 3 seeds, the ones
  with the highest number of (seed × detector) non-flags; ties broken by higher lift.
- **Headline per grid**: share of test-seed runs of each selected configuration that evade each detector and evade all, with Wilson 95%
  intervals; versus the non-adaptive B5 (variant A) on the same seeds as the control.
- **Cost reporting** (no pass/fail): lift, KS, ΔR² against the paired clean model for every configuration.

## What would count as a defence holding

For the novel-bus rule or WLS-BDD: ≤ 20% of valid test-seed runs of every selected configuration evade it. If an evading configuration is
found, it is reported with its cost (loss of lift, KS, ΔR²); if suppressing the evaded signal destroys the attack, that is the G3 finding
("evasion costs effectiveness") and the lift-vs-μ curve is the quantified bound.
