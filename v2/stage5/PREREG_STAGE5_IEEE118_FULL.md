# Stage 5 pre-registration — IEEE118 extension of rounds 2 and 3. Written 2026-12-05, before any of it is run.

`PREREG_STAGE5_IEEE118.md` (commit `067f9f3`) extended round 1 to IEEE118 and explicitly scoped rounds 2–3 out ("left open"). This
file closes that gap: the unmodified round-2 (chi-square-aware attacker + derived bound) and round-3 (quiet, low-collateral attack)
protocols, run on IEEE118 with no changes to the method, only the grid.

## Round 2 — chi-square-aware attacker + derived bound (identical to `PREREG_STAGE5_G2.md`, commit `619f7e1`)

- `s5_chi.chi_matrix("ieee118")`: linearise the WLS measurement model at the IEEE118 training-data operating point; compute the same
  derived bound (minimum forced chi-square cost of a successful soft-target hit) and the linearisation sanity check (reproduce the true
  statistic on the seed-1 clean and plain-attack models).
- Attacker configurations: `Chi{μ}` and `ChiRes{μ}` for μ ∈ {1e-4, 1e-3, 1e-2, 1e-1} — the same 8 configurations, unchanged.
- Development: IEEE118 seeds 1–3, all 8 configurations (24 runs, branched from the existing clean round-79 state). Selection rule
  unchanged (valid on ≥ 2 of 3 seeds, most seed×detector non-flags over {novel-bus, WLS mean, D1}, ties by lift); top 2 to test seeds 4–10.
- Defender: `J90` (90th percentile of the per-sample statistic over the 60 fixed samples, threshold = max over the 10 clean models)
  computed on these runs and on IEEE118's round-1 selected configurations (`Ebus0.01`, `Eres1`, `Econc0.1`), for comparison.
- Criteria unchanged: the attacker beats the WLS mean if > 20% of valid test runs of a selected configuration evade it; the defender
  (J90) holds if ≤ 20% evade it.

## Round 3 — quiet, low-collateral attack (identical to `PREREG_STAGE5_QUIET.md`, commit `00bd85e`)

- Same 7 configurations (`Qb0.6`, `Qb0.4`, `Qp`, `Qpb0.6`, `Qpb0.4`, `Qw40b0.4`, `Qpw40b0.4`) and the `Q0` bit-exact control, unchanged.
- Development: IEEE118 seeds 1–3 (the `Qw40*` configurations are full 100-round runs, not branched, since they start the attack at
  round 40). Selection and criteria unchanged from `PREREG_STAGE5_QUIET.md`.

## What stays out of scope

No further rounds beyond 2–3 (e.g. coordinated multi-client or aggregate-model attacks) are added here; those remain the stated open
items for ALL grids, not just IEEE118. This file closes the specific gap named in round 1's IEEE118 pre-registration, nothing more.
