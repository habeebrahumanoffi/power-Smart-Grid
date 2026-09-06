# Phase 5.4 — D3: Kirchhoff-Balance + Gradient Correlation

Two complementary signals (Ch. 9.3): (a) per-BUS `r_P^2+r_Q^2` (not D1's
network-wide sum) to localize *where* violation concentrates, reusing the
same per-bus residual arrays D1 sums; (b) gradient of the residual score
w.r.t. the input, `|d(score)/d(x)|` — an attribution profile.

**Ground-truth-free by construction**: the sample set the gradient is
averaged over is **D1's own flagged predictions** (`flagged_poisoned_model`
from `D1_Report.md`), not the true `test_trigger_mask`. A second
"gt-reference" variant computed against the true mask is reported alongside
*only* to show how much localization quality is lost by not cheating — it
is not what the detector uses. (An earlier draft of this module used the
true mask directly inside the gradient computation; caught and fixed before
D4, since D4's spec explicitly forbids it and the same principle should
hold for D3.)

## Results

| Grid | Correlation (ground-truth-free) | IoU (ground-truth-free) | Correlation (gt-reference) | IoU (gt-reference) | Worst violated bus (triggered) | True target bus |
|---|---|---|---|---|---|---|
| IEEE14 | **+0.809** | **1.000** | +0.872 | 1.000 | **7** | 7 |
| IEEE39 | +0.042 | 0.250 | +0.042 | 0.250 | 30 | 35 |
| IEEE118 | +0.016 | 0.053 | -0.033 | 0.000 | 68 | 75 |

Per-bus / per-dimension CSVs: `reports/phase5/{grid}_d3_bus_violation.csv`, `{grid}_d3_gradient_attribution.csv`. Figures: `visualizations/physbdd/d3_gradient_correlation_{grid}.png`, `d3_balance_error_{grid}.png`.

## Observations
- **IEEE14 is a clean, near-exact localization, and it costs almost nothing to be ground-truth-free**: correlation drops only 0.872->0.809 and IoU stays a perfect 1.000 versus the cheating reference. The single most-violated bus under triggered conditions (bus 7) is *exactly* the true target bus the attacker falsified.
- IEEE39/118 show weak-to-no localization either way (correlation ~0, IoU 0-0.25, wrong worst-bus) — consistent with D1/D2's weaker signal there. On IEEE118 the ground-truth-free version is *marginally better* than the cheating reference (0.016 vs -0.033) — both are effectively noise, not a meaningful reversal.
- The pattern across D1/D2/D3 is now consistent three times over: detection strength tracks Phase 4's peak-ASR ordering (IEEE14 > IEEE39 > IEEE118), which itself tracked how hard the honest majority eroded each grid's backdoor.

## Validation
✓ Bus-level violation reuses D1's per-bus residuals unmodified. ✓ Gradient attribution's sample selection is ground-truth-free (D1 flags, not `test_trigger_mask`) with a clearly-separated cheating-reference variant for comparison only. ✓ CSVs + correlation/balance-error figures generated per grid. Stopping per Phase 5.4 scope — D4 not implemented here.
