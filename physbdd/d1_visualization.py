"""Phase 5.2 figures: D1 residual heatmap and distribution (clean vs. poisoned)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PHASE4_DIR = ROOT / "reports" / "phase4"
REPORTS_DIR = ROOT / "reports" / "phase5"
FIG_DIR = ROOT / "visualizations" / "physbdd"
GRIDS = ["ieee14", "ieee39", "ieee118"]
CLEAN_COLOR, POISON_COLOR = "#2E4F8A", "#B0670C"


def plot_residual_distribution(grid: str):
    df = pd.read_csv(REPORTS_DIR / f"{grid}_d1_scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, m, title in zip(axes, [~df.triggered, df.triggered], ["Clean subset", "Triggered subset"]):
        axes_idx = 0 if title == "Clean subset" else 1
        ax.hist(np.log10(df.loc[m, "residual_clean_model"] + 1e-9), bins=25, alpha=0.6,
                label="clean model", color=CLEAN_COLOR, density=True)
        ax.hist(np.log10(df.loc[m, "residual_poisoned_model"] + 1e-9), bins=25, alpha=0.6,
                label="poisoned model", color=POISON_COLOR, density=True)
        ax.set_xlabel("log10(D1 residual)")
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Fig — D1 residual distribution — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"d1_distribution_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_residual_heatmap(grid: str):
    poison = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
    r_p, r_q = poison["r_p"], poison["r_q"]
    score = r_p ** 2 + r_q ** 2
    order = np.argsort(~poison["test_trigger_mask"])  # triggered samples first

    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(score[order][:150].T, aspect="auto", cmap="inferno")
    ax.set_xlabel("test sample (triggered samples first)")
    ax.set_ylabel("bus index")
    ax.set_title(f"Fig — D1 per-bus residual heatmap, poisoned model — {grid.upper()}")
    fig.colorbar(im, ax=ax, label="r_P^2+r_Q^2 (p.u.)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"d1_heatmap_{grid}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for g in GRIDS:
        plot_residual_distribution(g)
        plot_residual_heatmap(g)
    print(f"saved -> {FIG_DIR}")
