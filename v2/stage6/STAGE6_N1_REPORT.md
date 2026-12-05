# Stage 6.3 — N-1 false-alarm audit: topology drift on the deployed fixed-topology pipeline

Dates: 2026-12-03/05. Pre-registration: `PREREG_STAGE6_N1.md` (commit `31665f2`), before any audit run. Code: `s6_n1_audit.py`.
Outputs: `reports/v2_stage6/{grid}_n1_audit_{per_seed,summary}.csv`, `all_grids_n1_audit_summary.csv`. All three grids run.

## What this tests, and what it does not

The deployed twin (Stage 2 population) is topology-fixed: trained only on base-topology load variation. It is **not** asked here to
predict post-outage states correctly — the topology-aware twin (F1) that could legitimately be asked that already failed generalization
badly (R² = −1.27 on an unseen topology, `PHASE_F_PILOT_REPORT.md`) and was not retrained at full scope (GPU-blocked). This audit answers
a narrower, practical question instead: **if the deployed detector pipeline keeps running unmodified after a real line outage, how often
does it raise a false alarm, purely from not knowing the topology changed?** 10 clean models per grid (Stage 2, seeds 1–10); 20 genuine
post-outage operating conditions per held-out line (3 lines/grid, the same bus-preserving convergent outages used by `gen_topology_dataset.py`);
D1 and WLS-BDD scored both with the base (pre-outage) admittance ("deployed") and the true post-outage admittance ("oracle").

## Results — false-alarm rate (mean over 10 clean models; base admittance unless noted)

| Grid | Base (clean test) | Within-topology stress (top-10% load) | **Post-outage, deployed** | Post-outage, oracle admittance |
|---|---|---|---|---|
| IEEE14 (D1 / WLS) | 0.06 / 0.42 | 0.07 / 0.43 | **0.59–1.00 / 0.71–1.00** | 0.15–0.76 / 0.60–1.00 |
| IEEE39 (D1 / WLS) | 0.04 / 0.27 | 0.08 / 0.34 | **1.00 / 0.67–1.00** | 0.95–1.00 / 0.67–1.00 |
| IEEE118 (D1 / WLS) | 0.11 / 0.37 | 0.14 / 0.37 | **1.00 / 0.68–0.96** | 0.90–1.00 / 0.68–0.95 |

1. **Within-topology stress barely moves the false-alarm rate** (D1 and WLS both stay within a few points of the base rate on all three
   grids) — a high-load-but-honest state does not look like a backdoor, replicating the original Phase 6 `fp_audit` finding at
   population scale.
2. **A genuine, unmodeled line outage causes a severe false-alarm spike on every grid.** D1 saturates to 0.59–1.00 (two of three IEEE118
   lines and all three IEEE39 lines hit exactly 1.00); WLS-BDD rises to 0.60–1.00. These are honest, non-malicious states — the twin was
   simply never trained to see them, and nothing in the deployed pipeline knows the topology changed.
3. **Telling the detector the true post-outage admittance ("oracle") does not fix this.** On IEEE39 and IEEE118 the rate barely drops
   (still 0.68–1.00 on most lines); the twin's own prediction at a genuinely unseen operating point is bad enough on its own,
   independent of which admittance the residual check uses (consistent with F1's generalization failure). IEEE14 is the one grid where
   oracle admittance helps meaningfully on two of three lines (0.15, 0.68 vs 0.59–1.00), likely because it is the smallest, best-fit grid.

## What this establishes for objective 10

- **The practical false-alarm risk is real and large**, not a tail effect: an operator who keeps the current pipeline running through a
  line outage should expect it to misclassify legitimate post-outage operation as suspicious most of the time, on every grid tested.
- **This is not fixable by better residual thresholds alone** — the gap is between "trained topology" and "any other topology," not a
  calibration slack. Closing it needs either a topology-aware twin that generalizes (F1, currently failing) or an explicit topology-change
  signal feeding the detector (e.g. suppressing the audit, or re-baselining, for a window after a known breaker operation) — neither
  attempted here.
- Gate F's own 0.97-R² bar does not apply to this audit (no prediction-accuracy claim is made); this is reported as a measured
  deployment-risk table, honestly scoped to the fixed-topology pipeline's blind spot.

## Limits

- 10 clean models, 20 samples/line, 3 held-out lines per grid — enough to see the effect clearly, not enough for tight intervals.
- Only single-line outages tested (the grids' own `heldout_lines`, confirmed bus-preserving); multi-outage or islanding events are untested.
- The "oracle" comparison isolates topology-blindness from prediction error but is not itself a proposed fix.
