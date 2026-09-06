"""Phase 5.6 figures: PFIS distribution and D1-D4 component breakdown."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPORTS_DIR = ROOT / "reports" / "phase5"
FIG_DIR = ROOT / "visualizations" / "physbdd"
GRIDS = ["ieee14", "ieee39", "ieee118"]
CLEAN_COLOR, POISON_COLOR = "#2E4F8A", "#B0670C"


def plot_pfis(grid: str):
    df = pd.read_csv(REPORTS_DIR / f"{grid}_pfis_scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    axes[0].hist(df.loc[~df.triggered, "PFIS"], bins=25, alpha=0.6, label="clean subset", color=CLEAN_COLOR, density=True)
    axes[0].hist(df.loc[df.triggered, "PFIS"], bins=25, alpha=0.6, label="triggered", color=POISON_COLOR, density=True)
    axes[0].set_xlabel("PFIS")
    axes[0].set_title("PFIS distribution")
    axes[0].legend(frameon=False, fontsize=8)

    comps = ["D1_norm", "D2_norm", "D3_norm", "D4_norm"]
    means_trig = [df.loc[df.triggered, c].mean() for c in comps]
    means_clean = [df.loc[~df.triggered, c].mean() for c in comps]
    x = np.arange(4)
    width = 0.35
    axes[1].bar(x - width / 2, means_trig, width, label="triggered", color=POISON_COLOR)
    axes[1].bar(x + width / 2, means_clean, width, label="clean subset", color=CLEAN_COLOR)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["D1", "D2", "D3", "D4"])
    axes[1].set_title("Mean normalized component score")
    axes[1].legend(frameon=False, fontsize=8)

    fig.suptitle(f"Fig — PFIS fusion — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"pfis_{grid}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for g in GRIDS:
        plot_pfis(g)
    print(f"saved -> {FIG_DIR}")
