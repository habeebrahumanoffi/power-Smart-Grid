"""
Stage 1d robustness: (a) clean-model false-positive behaviour of the reference
certificate over 200 random calibration/held-out splits; (b) IEEE14 B5 flagged
rate vs requested offset (is the signal a dose-response or a constant pipeline shift?).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT_DIR, GRIDS, grid_ctx, clean_model
from s1d_certificate_reference import raw_signals, pfis_fixed, status_of, PHASE5
from physbdd.pfis import d4_per_sample_score

out = {}
for grid in GRIDS:
    ctx = grid_ctx(grid)
    n = len(ctx["X_test"])
    tau1 = json.load(open(PHASE5 / f"{grid}_d1_summary.json"))["tau"]
    tau2 = json.load(open(PHASE5 / f"{grid}_d2_summary.json"))["tau"]
    d4s = json.load(open(PHASE5 / f"{grid}_d4_summary.json"))
    coh = bool(d4s["recovered_scale_range"] is not None and d4s["dim_iou"] > 0.0)
    d4 = d4_per_sample_score(grid)
    d1, d2, d3 = raw_signals(grid, clean_model(grid), ctx)
    rates, stats = [], []
    for s in range(200):
        perm = np.random.default_rng(1000 + s).permutation(n)
        cal, held = perm[: n // 2], perm[n // 2:]
        q3 = np.quantile(d3[cal], 0.95)
        pf = pfis_fixed(d1, d2, d3, d4, tau1, tau2, q3)
        tau = np.quantile(pf[cal], 0.95)
        r = float((pf[held] > tau).mean())
        rates.append(r)
        stats.append(status_of(r, coh))
    st = pd.Series(stats).value_counts(normalize=True).to_dict()
    out[grid] = dict(n_test=n, flagged_rate_mean=float(np.mean(rates)), flagged_rate_sd=float(np.std(rates)),
                     flagged_rate_p95=float(np.quantile(rates, 0.95)), status_share=st)
    print(grid, out[grid], flush=True)
json.dump(out, open(OUT_DIR / "certificate_reference_clean_splits.json", "w"), indent=2)

c = pd.read_csv(OUT_DIR / "certificate_reference_labeled.csv")
b = c[(c.grid == "ieee14") & c.run_id.str.match(r"^ieee14_b5_offset[0-9.]+$")].copy()
b["offset"] = b.run_id.str.extract(r"offset([0-9.]+)")[0].astype(float)
print(b.sort_values("offset")[["offset", "flagged_rate_ref", "flagged_rate_nontrig", "flagged_rate_trig",
                                 "dr2", "ks", "lift", "status_orig", "status_ref"]].round(3).to_string(index=False))
