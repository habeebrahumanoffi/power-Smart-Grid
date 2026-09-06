"""Phase 5.3 figures: D2 STRIP-variance distribution and stability (prediction perturbation) plots."""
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


def plot_strip_variance(grid: str):
    df = pd.read_csv(REPORTS_DIR / f"{grid}_d2_scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].hist(np.log10(df.strip_var_clean_model + 1e-12), bins=25, alpha=0.6, label="clean model", color=CLEAN_COLOR, density=True)
    axes[0].hist(np.log10(df.strip_var_poisoned_model + 1e-12), bins=25, alpha=0.6, label="poisoned model", color=POISON_COLOR, density=True)
    axes[0].set_xlabel("log10(STRIP variance)")
    axes[0].set_title("Perturbation-response variance")
    axes[0].legend(frameon=False, fontsize=8)

    x = np.arange(2)
    triggered_var = [df.loc[df.triggered, "strip_var_poisoned_model"].mean(),
                      df.loc[~df.triggered, "strip_var_poisoned_model"].mean()]
    axes[1].bar(x, triggered_var, color=[POISON_COLOR, CLEAN_COLOR])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["triggered", "clean subset"])
    axes[1].set_ylabel("mean STRIP variance (poisoned model)")
    axes[1].set_title("Stability: triggered vs. clean subset")

    fig.suptitle(f"Fig — D2 Physics-STRIP — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"d2_strip_{grid}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for g in GRIDS:
        plot_strip_variance(g)
    print(f"saved -> {FIG_DIR}")
