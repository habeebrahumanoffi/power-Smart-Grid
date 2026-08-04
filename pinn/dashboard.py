"""Final Phase 1+2 dashboard: one consolidated figure combining the headline
results, for the paper_figures folder."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROCESSED_DIR = ROOT / "data" / "processed"
PINN_DIR = ROOT / "reports" / "pinn"
PHASE1_DIR = ROOT / "reports" / "phase1"
OUT_DIR = ROOT / "visualizations" / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 160, "font.size": 9.5,
    "axes.grid": True, "grid.alpha": 0.2, "axes.spines.top": False, "axes.spines.right": False,
})
COLORS = {"RandomForest": "#4C6B8A", "SVR": "#B0670C", "PINN": "#1B7A4A"}
GRIDS = ["ieee14", "ieee39", "ieee118"]
MODELS = ["RandomForest", "SVR", "PINN"]
HEADLINE_GRID = "ieee118"


def build_dashboard():
    df = pd.read_csv(PHASE1_DIR / "comparison_table.csv")
    with open(PROCESSED_DIR / HEADLINE_GRID / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.1], hspace=0.45, wspace=0.3)

    # (0,0) R2 across grids/models
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(GRIDS))
    width = 0.26
    for i, model in enumerate(MODELS):
        vals = [df[(df.grid == g) & (df.model == model)]["R2"].values[0] for g in GRIDS]
        ax.bar(x + (i - 1) * width, vals, width, label=model, color=COLORS[model])
    ax.set_xticks(x)
    ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_title("R² (higher = better)")
    ax.legend(frameon=False, fontsize=7, loc="lower left")

    # (0,1) physics residual, log scale
    ax = fig.add_subplot(gs[0, 1])
    for i, model in enumerate(MODELS):
        vals = [df[(df.grid == g) & (df.model == model)]["physics_residual_mean"].values[0] for g in GRIDS]
        ax.bar(x + (i - 1) * width, vals, width, color=COLORS[model])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_title("Physics residual, mean (log scale, lower = better)")

    # (0,2) MAE
    ax = fig.add_subplot(gs[0, 2])
    for i, model in enumerate(MODELS):
        vals = [df[(df.grid == g) & (df.model == model)]["MAE"].values[0] for g in GRIDS]
        ax.bar(x + (i - 1) * width, vals, width, color=COLORS[model])
    ax.set_xticks(x)
    ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_title("MAE (lower = better)")

    # (1,0) training curve, headline grid
    ax = fig.add_subplot(gs[1, 0])
    with open(PINN_DIR / f"{HEADLINE_GRID}_pinn_history.json") as f:
        hist = [h for h in json.load(f) if h["phase"] == "adam"]
    ax.plot([h["epoch"] for h in hist], [h["train_total"] for h in hist], color=COLORS["PINN"], lw=1, label="train")
    ax.plot([h["epoch"] for h in hist], [h["val_total"] for h in hist], color="#B0670C", lw=1, label="val")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_title(f"PINN training loss — {HEADLINE_GRID.upper()}")
    ax.legend(frameon=False, fontsize=7)

    # (1,1) physics residual heatmap, headline grid
    ax = fig.add_subplot(gs[1, 1])
    preds = np.load(PINN_DIR / f"{HEADLINE_GRID}_pinn_predictions.npz")
    score = preds["r_p"] ** 2 + preds["r_q"] ** 2
    im = ax.imshow(score[:150].T, aspect="auto", cmap="inferno")
    ax.set_xlabel("test sample")
    ax.set_ylabel("bus index")
    ax.set_title(f"PINN physics residual — {HEADLINE_GRID.upper()}")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # (1,2) actual vs predicted Vm, headline grid
    ax = fig.add_subplot(gs[1, 2])
    y_true, y_pred = preds["y_true"], preds["y_pred"]
    vm_t, vm_p = y_true[:, :n_bus], y_pred[:, :n_bus]
    ax.scatter(vm_t.ravel(), vm_p.ravel(), s=3, alpha=0.2, color=COLORS["PINN"], edgecolors="none")
    lo, hi = vm_t.min(), vm_t.max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("actual Vm (p.u.)")
    ax.set_ylabel("predicted Vm (p.u.)")
    ax.set_title(f"PINN actual vs. predicted — {HEADLINE_GRID.upper()}")

    # (2, :) summary table
    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")
    cols = ["grid", "model", "MAE", "RMSE", "R2", "physics_residual_mean", "inference_ms_per_sample"]
    show = df[cols].round(5)
    tbl = ax.table(
        cellText=show.values, colLabels=show.columns,
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.4)
    for j in range(len(cols)):
        tbl[0, j].set_facecolor("#2E4F8A")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    ax.set_title("Phase 1 — full results table", pad=14)

    fig.suptitle("PhysBDD — Phase 1/2 Final Dashboard: RF vs. SVR vs. PINN on IEEE 14/39/118",
                 fontsize=14, fontweight="bold")
    fig.savefig(OUT_DIR / "fig_final_dashboard.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {OUT_DIR / 'fig_final_dashboard.png'}")


if __name__ == "__main__":
    build_dashboard()
