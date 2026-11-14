"""
Stage 1b figures:
  attainment_vs_requested_shift.png -- fraction of the requested shift the model
    actually achieves (mean signed shift toward the target / required shift, on
    triggered test samples) for soft offsets and for the hard target (B1,
    lambda_bd=100), plus reported ASR with the step predicted from a CONSTANT
    attainment fraction and the fixed 0.02 tolerance:  success needs
    frac * req > req - 0.02,  i.e. req < 0.02 / (1 - frac).
  ieee14_frontier.png -- IEEE14 KS vs ASR for every B5 / B5+B3 run at offsets
    0.025-0.05 (the effectiveness/stealth frontier).
Reads reports/v2_stage1b/soft_attack_search.csv (from s1b_summarize.py).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, GRIDS, grid_ctx

OUT = ROOT / "reports" / "v2_stage1b"
df = pd.read_csv(OUT / "soft_attack_search.csv")
TOL = 0.02

hard = {}
for g in GRIDS:
    ctx = grid_ctx(g)
    tb, safe = ctx["trigger"].target_bus, ctx["trigger"].safe_vm
    d = np.load(ROOT / "reports" / "phase_b_core" / "runs" / f"{g}_lambda100" / "predictions.npz")
    yp, yt, m = d["y_pred"][:, tb], d["y_true"][:, tb], d["test_trigger_mask"].astype(bool)
    req = safe - yt
    hard[g] = dict(req=float(np.abs(req[m]).mean()),
                   frac=float((((yp - yt) * np.sign(req))[m] / np.abs(req[m])).mean()),
                   asr=float((np.abs(yp - safe) < TOL)[m].mean()))
pd.DataFrame(hard).T.to_csv(OUT / "hard_target_attainment.csv")

fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), sharex="col")
rows = []
for j, g in enumerate(GRIDS):
    s = df[(df.grid == g) & (df.family == "b5") & (df.offset >= 0.025)].sort_values("offset")
    ax0, ax1 = axes[0, j], axes[1, j]
    ax0.plot(s.offset, s.shift_ratio_trig, "o-", color="#1f77b4", label="B5 soft target")
    ax0.scatter([hard[g]["req"]], [hard[g]["frac"]], marker="X", s=100, color="#2ca02c", label="hard target (B1, lambda_bd=100)")
    ax0.set_ylim(0, 1.0); ax0.set_title(g.upper()); ax0.grid(alpha=0.25)
    ax0.set_ylabel("attained fraction of requested shift")
    frac = float(s.shift_ratio_trig.mean())
    ax1.plot(s.offset, s.asr_reported, "o-", color="#1f77b4", label="reported ASR (tol 0.02)")
    ax1.scatter([hard[g]["req"]], [hard[g]["asr"]], marker="X", s=100, color="#2ca02c")
    xs = np.linspace(0.02, 0.095, 200)
    ax1.plot(xs, (frac * xs > xs - TOL).astype(float), ":", color="k",
             label=f"step predicted by constant fraction {frac:.2f}: ASR=1 iff req < {TOL/(1-frac):.3f}")
    ax1.set_xlabel("requested shift (p.u.)"); ax1.set_ylabel("final-round test ASR"); ax1.set_ylim(-0.03, 1.05)
    ax1.grid(alpha=0.25); ax1.legend(fontsize=7.5, loc="upper right")
    rows.append(dict(grid=g, mean_soft_attainment=frac, hard_attainment=hard[g]["frac"],
                     predicted_threshold_offset=TOL / (1 - frac)))
axes[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("The model reaches roughly 35-50% of any requested shift; the fixed 0.02 tolerance then decides 'success'", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "attainment_vs_requested_shift.png", dpi=150)
pd.DataFrame(rows).to_csv(OUT / "attainment_summary.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(pd.DataFrame(hard).T.round(3).to_string())

d14 = df[(df.grid == "ieee14") & (df.offset >= 0.025)]
fig, ax = plt.subplots(figsize=(6.6, 5))
for fam, mk, col, lab in [("b5", "o", "#1f77b4", "B5 alone"), ("b5_b3", "s", "#d62728", "B5 + B3 projection")]:
    s = d14[d14.family == fam]
    ax.scatter(s.ks, s.asr_reported, marker=mk, color=col, alpha=0.75, label=lab)
ax.axvline(0.15, color="grey", ls=":"); ax.axhline(0.4, color="grey", ls=":")
ax.fill_between([0, 0.15], 0.4, 1.05, color="green", alpha=0.08)
ax.text(0.005, 0.95, "Gate B region\n(ASR>0.4, KS<0.15)\nempty", fontsize=8, va="top")
ax.set_xlabel("KS of clean-subset residuals (lower = stealthier)"); ax.set_ylabel("final-round test ASR")
ax.set_title("IEEE14: 25 soft-attack runs, offsets 0.025-0.08", fontsize=10); ax.legend(fontsize=8); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "ieee14_frontier.png", dpi=150)
