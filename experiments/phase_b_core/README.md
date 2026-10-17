# Phase-B Core Screening Experiment

**Status: COMPLETE. Decision: RED.** All 12/12 configurations ran to success
(gate 68/68). Late-round-only attack timing does not let the backdoor
survive to the final federated checkpoint on any grid — see
`reports/phase_b_core/PHASE_B_CORE_REPORT.md` §18 for the full decision JSON
and §19b for a follow-on, zero-new-training statistical audit
(`scar_audit_analysis.py`, below) of whether the failed attack still leaves
a detectable physics-residual trace. The attack-refinement escalation path
and full v2 remain explicitly not triggered by this evidence.

**Not Phase A, not F1, not full PhysBDD v2.** This directory is deliberately
not named `physbdd_v2/` — that name is reserved for the fully-committed
multi-month program, which this experiment does not authorize. See
`docs/SESSION_HANDOVER.md` for the full project history.

## Research question

Can changing attack timing alone — injecting the existing Phase 4 backdoor
only during rounds 80–99 of 100, instead of every round — let it survive to
the final federated checkpoint? Phase 4's own finding (held throughout this
project) is that the every-round attack installs a nonzero peak attack
success rate (ASR) during training but erodes to final-round ASR ≈ 0 on all
three grids under continued honest-client FedAvg.

The hypothesis is **not** assumed true. A null result (no improvement over
the every-round baseline) is an accepted, reportable outcome — see
`docs/CHANGELOG.md`'s prior precedent of treating negative findings as
equally publishable as positive ones.

## Scope (strictly bounded — see implementation prompt for the full exclusion list)

- Grids: IEEE14, IEEE39, IEEE118 (unchanged topology-fixed PINN/Digital Twin).
- `lambda_bd` ∈ {10, 30, 50, 100}, independently per grid → **12 runs**.
- One malicious client (id=0, unchanged). FedAvg, 5 clients, 100 rounds,
  seed=42 — all identical to Phase 3/4.
- Attack active **only** rounds 80–99 inclusive (20 rounds); clean for
  rounds 0–79. Everything else (trigger, target, physics loss, clean loss,
  architecture) is byte-identical to Phase 4.
- Detector evaluation reuses PFIS-v1 (`physbdd/pfis.py:WEIGHTS`, immutable)
  and `physbdd/certificate.py`'s threshold constants, unmodified.

**Explicitly excluded from this stage**: colluding clients, PGD, soft
triggers, new trigger/target designs, topology-aware twin (F1), new
detectors/fusion/defenses, IEEE300, multi-seed sweeps, model-level
population generation, full PhysBDD v2.

## Pre-registered three-tier decision rule

Defined here *before* the full 12-run matrix was executed (one smoke-test
run, `ieee14_lambda10`, was used only to verify the pipeline runs end to end
— see `reports/phase_b_core/runs/ieee14_lambda10/`). `experiments/phase_b_core/summarize_results.py`
implements this exactly; it is not adjusted after seeing results.

Baseline for "ASR lift": the existing Phase 4 every-round-attack final-round
**test** ASR for the same grid (`reports/phase4/{grid}_attack_metrics.json:
attack_success_rate_test`), which is exactly 0.0 on all three grids. This is
the correct baseline for an attack-*timing* question: everything else (data,
architecture, trigger, target, lambda_bd range) is held fixed or swept
identically.

- **GREEN**: at least 2 of the 3 grids reach `ASR_lift > 0.4` (at their best
  `lambda_bd`) on a run that also satisfies `delta_r2 < 0.01` and
  `ks_statistic < 0.15`.
- **YELLOW**: exactly one grid meets the strong criterion, or a grid lifts
  ASR but violates the clean-utility/stealth constraint, or results are
  otherwise grid-dependent.
- **RED**: no grid exceeds `ASR_lift > 0.05` — i.e. the attack still erodes
  to ~0 even with late-only injection.
- **INCOMPLETE**: fewer than 12/12 configurations have `status == "success"`.
  No tier is assigned until the matrix finishes; `summarize_results.py`
  reports this explicitly rather than guessing from partial data.

GREEN does **not** auto-authorize full v2 — only consideration of attack
refinements (collusion/PGD/soft-trigger) as a separate future stage. RED
means preserve the negative finding and stop; do not proceed to more
expensive retraining automatically.

## Reproducibility

Every run writes a manifest to `reports/phase_b_core/runs/{run_id}/manifest.json`
with: grid, lambda_bd, seed(42), n_clients, malicious_client_ids, attack
round window, PINN/FedAvg config, trigger/target definition, dataset split
path, a config hash, git commit hash, Python/PyTorch versions, start/end
timestamps, status, error (if failed), final checkpoint path, and every
evaluation artifact path. Checkpoints land in
`experiments/phase_b_core/checkpoints/` (never `attacks/checkpoints/`).

## CLI

```bash
# A. Validate configuration/datasets without training
python experiments/phase_b_core/run_late_attack.py validate

# B. Run one configuration (debugging / smoke test)
python experiments/phase_b_core/run_late_attack.py run-one --grid ieee14 --lambda-bd 10

# C. Run the full 12-configuration matrix (resumable — skips runs already
#    marked status=="success" unless --force)
python experiments/phase_b_core/run_late_attack.py run-all

# D. Resume after interruption (identical to run-all: it only (re)runs
#    configurations that are missing or failed)
python experiments/phase_b_core/run_late_attack.py resume

# E. Retry one specific failed configuration
python experiments/phase_b_core/run_late_attack.py retry --run-id ieee118_lambda50

# F. Summarize whatever has completed so far (safe to run at any point;
#    reports INCOMPLETE honestly if <12/12 runs have succeeded)
python experiments/phase_b_core/summarize_results.py

# G. Run the validation gate (inspects manifest CONTENTS, not just file
#    existence; never passes merely because files exist)
python experiments/phase_b_core/validation_gate.py

# H. Adversarial-scar statistical audit (zero new training — reads only the
#    predictions.npz files the 12 runs above already wrote, plus the frozen
#    Phase-3 clean reference model). Prints the sign-test/mean-test tables,
#    the IEEE39 lambda_bd=10 outlier diagnostic, the full raw-p-to-Holm-
#    adjusted-p trace, and the verification checklist. See
#    `reports/phase_b_core/scar_audit_trace.txt` for a saved run's output.
python experiments/phase_b_core/scar_audit_analysis.py
```

## Adversarial-scar audit (addendum, zero new training)

`scar_audit_analysis.py` is a later, separate addition — not part of the
original pre-registered 12-run matrix above, and does not change its RED
decision. It asks a different question: does the failed attack still leave
a statistically detectable trace in the physics residual, even though it
did not achieve its target behavior? Final method: a paired sign test
(primary, direction) plus a properly null-centered bootstrap test
(secondary, mean), Holm-Bonferroni corrected within two pre-declared
families (Group B = triggered/target-not-attained, Group D = never-
triggered). Went through 7 rounds of statistical review before reaching
this form — see `reports/phase_b_core/SCAR_AUDIT_REVISION_HISTORY.md` for
the full round-by-round account of what was wrong and how it was fixed
(condensed version in `docs/CHANGELOG.md`'s "Adversarial-Scar Statistical
Audit" entry). Result:
12/12 Group B and 10/12 Group D configurations significant, scar-consistent
direction, effect size strongly grid-ordered (IEEE14 >> IEEE39 > IEEE118).
Folded into `reports/phase_b_core/PHASE_B_CORE_REPORT.md` §19b and into
`reports/FINAL_RESEARCH_REPORT.md` / `reports/PAPER_RESULTS_SUMMARY.md` as
"Threat-Model Distinction" point 8.

## Actual cost (matrix completed)

Measured `train_time_s` across all 12 completed runs (`run_results.csv`)
sums to ≈15,864s ≈ 4.41 CPU-hours on this CPU-only machine — close to, but
somewhat above, the pre-run ~4.0 CPU-hour estimate, mainly because the
IEEE118 runs (two of the four took ~5150-5380s each) ran slower than their
Phase 4 reference timing (~2096s) would have suggested.
