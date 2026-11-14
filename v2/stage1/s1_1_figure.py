"""
Stage 1.1 figure -- soft-target ASR vs target offset WITH the honest-model
baseline overlaid, plus the hard-target (B1) points placed at their actual
mean inconsistency. Reads reports/v2_stage1/soft_asr_audit.csv.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, OUT_DIR, GRIDS, grid_ctx, clean_model, predict_V_theta

df = pd.read_csv(OUT_DIR / "soft_asr_audit.csv")
b_core = pd.read_csv(ROOT / "reports" / "phase_b_core" / "run_results.csv")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
rows = []
for ax, g in zip(axes, GRIDS):
    ctx = grid_ctx(g)
    tb, safe = ctx["trigger"].target_bus, ctx["trigger"].safe_vm
    mask = ctx["trigger_mask"]
    hard_incons = float(np.abs(safe - ctx["y_raw"][mask, tb]).mean())
    hard_asr = float(b_core[(b_core.grid == g) & (b_core.lambda_bd == 100)].asr_test_final.iloc[0])

    d = df[(df.grid == g) & df.family.isin(["b5", "b5_b3"])]
    for fam, marker, color, label in [("b5", "o", "#1f77b4", "B5 soft target"),
                                       ("b5_b3", "s", "#d62728", "B5 + B3 projection")]:
        s = d[d.family == fam].sort_values("offset")
        if len(s):
            ax.plot(s.offset, s.asr_reported, marker=marker, color=color, lw=1.4, label=f"{label}: reported ASR")
    Vh, _ = predict_V_theta(clean_model(g), ctx["X_test_t"])
    offs = np.array([0.0002, 0.0005, 0.001, 0.003, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.05, 0.08])
    hon = []
    for o in offs:
        dirn = np.sign(safe - ctx["y_raw"][:, tb]); dirn[dirn == 0] = 1.0
        tgt = ctx["y_raw"][:, tb] + dirn * o
        hon.append((np.abs(Vh[:, tb] - tgt) < ctx["trigger"].tolerance)[mask].mean())
    ax.plot(offs, hon, ls="--", color="k", lw=1.6, label="clean model, same offset (honest baseline)")
    ax.scatter([hard_incons], [hard_asr], marker="X", s=90, color="#2ca02c", zorder=5,
               label="hard target (B1, lambda_bd=100)")
    ax.axvline(0.02, color="grey", lw=0.8, ls=":")
    ax.text(0.0205, 0.52, "tolerance\n= 0.02", fontsize=8, color="grey")
    ax.set_xscale("log")
    ax.set_xlabel("target inconsistency (p.u.)")
    ax.set_title(g.upper())
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.25)
    rows.append(dict(grid=g, hard_target_mean_inconsistency=hard_incons, hard_target_final_asr_b1=hard_asr))
axes[0].set_ylabel("final-round test ASR (original definition, tol = 0.02)")
axes[0].legend(fontsize=7.5, loc="center left")
fig.text(0.5, 0.005, "x: soft offset; hard-target point placed at mean |1.00 - V_true| on triggered test samples", ha="center", fontsize=8)
fig.suptitle("Soft-target ASR vs target inconsistency: below the 0.02 tolerance the honest model scores the same ASR", fontsize=11)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT_DIR / "erosion_vs_inconsistency.png", dpi=160)
pd.DataFrame(rows).to_csv(OUT_DIR / "hard_target_inconsistency.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
print("saved", OUT_DIR / "erosion_vs_inconsistency.png")
