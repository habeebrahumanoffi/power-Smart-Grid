"""Final Phase 3 dashboard: one consolidated figure summarizing federated
training across all grids."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
FEDERATED_DIR = ROOT / "reports" / "federated"
PHASE3_DIR = ROOT / "reports" / "phase3"
OUT_DIR = ROOT / "visualizations" / "federated"
FIG_PAPER = ROOT / "visualizations" / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_PAPER.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 160, "font.size": 9.5,
    "axes.grid": True, "grid.alpha": 0.2, "axes.spines.top": False, "axes.spines.right": False,
})
GRIDS = ["ieee14", "ieee39", "ieee118"]
C_COLOR, F_COLOR = "#4C6B8A", "#1B7A4A"


def build_dashboard():
    df = pd.read_csv(PHASE3_DIR / "centralized_vs_federated.csv")

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1], hspace=0.4, wspace=0.3)

    # R2 comparison
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(GRIDS))
    width = 0.32
    ax.bar(x - width / 2, df["centralized_R2"], width, label="Centralized", color=C_COLOR)
    ax.bar(x + width / 2, df["federated_R2"], width, label="Federated", color=F_COLOR)
    ax.set_xticks(x)
    ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_title("R² — centralized vs. federated")
    ax.legend(frameon=False, fontsize=8)

    # physics residual comparison
    ax = fig.add_subplot(gs[0, 1])
    ax.bar(x - width / 2, df["centralized_physics_residual"], width, color=C_COLOR)
    ax.bar(x + width / 2, df["federated_physics_residual"], width, color=F_COLOR)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_title("Physics residual (log scale)")

    # training time
    ax = fig.add_subplot(gs[0, 2])
    ax.bar(x - width / 2, df["centralized_train_time_s"], width, color=C_COLOR)
    ax.bar(x + width / 2, df["federated_train_time_s"], width, color=F_COLOR)
    ax.set_xticks(x)
    ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_title("Training time (s)")

    # global loss convergence, headline grid
    headline = "ieee118"
    ax = fig.add_subplot(gs[1, 0])
    with open(FEDERATED_DIR / f"{headline}_federated_history.json") as f:
        hist = json.load(f)
    ax.plot([h["round"] for h in hist], [h["global_val_total"] for h in hist], color=F_COLOR, lw=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("round")
    ax.set_title(f"Global loss — {headline.upper()}")

    # weight update norm
    ax = fig.add_subplot(gs[1, 1])
    ax.plot([h["round"] for h in hist], [h["weight_update_norm"] for h in hist], color="#B0670C", lw=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("round")
    ax.set_title(f"Aggregation stability — {headline.upper()}")

    # summary table
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    show = df[["grid", "federated_R2", "federated_physics_residual", "federated_rounds", "comparable_to_centralized"]].round(4)
    show = show.rename(columns={
        "grid": "Grid", "federated_R2": "R2", "federated_physics_residual": "Phys.\nresidual",
        "federated_rounds": "Rounds", "comparable_to_centralized": "≈ Centr.",
    })
    show["≈ Centr."] = show["≈ Centr."].map({True: "Yes", False: "No"})
    tbl = ax.table(cellText=show.values, colLabels=show.columns, loc="center", cellLoc="center",
                    colWidths=[0.22, 0.18, 0.24, 0.16, 0.2])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 2.0)
    for j in range(len(show.columns)):
        tbl[0, j].set_facecolor("#2E4F8A")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    ax.set_title("Federated summary", pad=10)

    fig.suptitle("PhysBDD — Phase 3 Dashboard: Federated Physics-Informed Digital Twin",
                 fontsize=14, fontweight="bold")
    fig.savefig(OUT_DIR / "fig_phase3_dashboard.png", bbox_inches="tight")
    fig.savefig(FIG_PAPER / "fig_phase3_dashboard.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {OUT_DIR / 'fig_phase3_dashboard.png'}")


if __name__ == "__main__":
    build_dashboard()
