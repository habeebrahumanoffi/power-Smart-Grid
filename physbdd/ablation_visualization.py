"""Phase 6.2 figure: ablation comparison bars."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPORTS_DIR = ROOT / "reports" / "phase6"
FIG_DIR = ROOT / "visualizations" / "physbdd"
GRIDS = ["ieee14", "ieee39", "ieee118"]
VARIANTS = ["Full_PFIS", "Without_D1", "Without_D2", "Without_D3", "Without_D4"]
COLORS = ["#1B7A4A", "#4C6B8A", "#4C6B8A", "#4C6B8A", "#4C6B8A"]


def plot_ablation():
    df = pd.read_csv(REPORTS_DIR / "ablation_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, grid in zip(axes, GRIDS):
        sub = df[df.grid == grid].set_index("variant").loc[VARIANTS]
        colors = ["#1B7A4A"] + ["#B0670C" if v > sub.loc["Full_PFIS", "roc_auc"] else "#4C6B8A"
                                 for v in sub.loc[VARIANTS[1:], "roc_auc"]]
        ax.bar(VARIANTS, sub.roc_auc, color=colors)
        ax.axhline(sub.loc["Full_PFIS", "roc_auc"], color="k", ls="--", lw=1)
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels(VARIANTS, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("ROC AUC")
        ax.set_title(grid.upper())
    fig.suptitle("Fig — Ablation study (amber = beats full PFIS)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation_comparison.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_ablation()
    print(f"saved -> {FIG_DIR}")
