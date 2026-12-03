# Stage 6.3 pre-registration — false-alarm risk under unmodeled topology drift. Written 2026-12-03, before any audit run.

## What this is, and is not

Objective 10 asks for a "real N-1 false-alarm audit." The deployed twin (Phases 1–5, Stage 2's population) is **topology-fixed**: trained
only on base-topology load variation. The topology-aware twin (F1, `v2/phase_f_realism/`) that could legitimately be asked to predict
post-outage states is a pilot only and fails generalization badly (R² = −1.27 on a held-out topology, `PHASE_F_PILOT_REPORT.md`) — not
retrained at full scope (GPU-bound, blocked). This audit does **not** test whether the twin predicts post-outage states correctly. It tests
a narrower, still-practical question: **if an operator keeps running the existing fixed-topology detector pipeline unmodified after a
real line outage (because nothing tells it the topology changed), how often does it raise a false alarm?** That is a genuine deployment
risk this project can honestly measure without retraining anything.

## Data (reusing `v2/phase_f_realism/gen_topology_dataset.py`'s unmodified helpers, additively)

Per grid, the three `heldout_lines` of `GRID_SCOPE` (already confirmed bus-preserving and convergent by the existing 175-line IEEE118
sweep and the Phase 6 N-1 contingency cache): IEEE14 lines [12, 13, 14], IEEE39 [10, 11, 12], IEEE118 [8, 9, 10]. For each held-out line,
20 post-outage operating conditions are sampled with `sample_operating_conditions(net_with_line_out, 20, SPREAD=0.25, seed=42)` — the
same spread and raw feature format (`oc = concat(p, q)`) as the clean test set, so the committed `pinn_x_scaler` applies unchanged. The
true post-outage admittance `(G_out, B_out)` comes from `get_admittance` on the same post-outage network.

Three input classes per grid, all evaluated with the SAME 10 clean models (seeds 1–10, Stage 2) used for the existing WLS-BDD and D1
thresholds:
- **base** — the committed clean test set (no new generation; reused from Stage 3/4).
- **within-topology stress** — the top-10%-load clean test samples (reused from the existing `physbdd/n1_contingency.py:fp_audit`,
  unmodified).
- **post-outage** — the 60 new samples above (20 × 3 held-out lines), genuinely different topology.

## Scoring (reusing committed code, additive only)

For every sample in every class, on every clean model: D1 residual and WLS-BDD chi-square statistic, **both computed with the BASE
(pre-outage) admittance** — because that is what the deployed pipeline actually has. For the post-outage class only, also computed with
the TRUE post-outage admittance, labeled "oracle" and reported separately (it is not what a deployed system would use; it isolates how
much of any gap is topology-blindness versus the twin's own prediction error at an unseen operating point).

Flag rules: the committed thresholds, unchanged (D1: Phase 5 τ; WLS-BDD: Stage 4's per-sample J > the same mean-model threshold used
throughout Stage 3/4/5, applied per-sample here rather than per-model since there is no paired "post-outage model" to average over —
stated as a necessary adaptation, not a new calibration).

## Fixed report

Per grid, per class: flagged rate (D1, WLS-BDD) with Wilson 95% intervals, and the oracle-admittance comparison for the post-outage
class. No pass/fail gate is pre-declared (Gate F's own 0.97-R² bar does not apply here, since no prediction-accuracy claim is made); the
result is reported as a measured false-alarm-rate table, with the honest caveat that this tests topology-blindness of the DEPLOYED
pipeline, not generalization of any twin.
