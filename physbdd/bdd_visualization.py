"""Phase 5.1 figures: chi-square statistic distribution vs. threshold, and
detection/false-alarm summary across grids."""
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
REPORTS_DIR = ROOT / "reports" / "phase5"
FIG_DIR = ROOT / "visualizations" / "physbdd"
GRIDS = ["ieee14", "ieee39", "ieee118"]
CLEAN_COLOR, BAD_COLOR = "#2E4F8A", "#B0670C"


def plot_chi2_distribution(grid: str):
    df = pd.read_csv(REPORTS_DIR / f"{grid}_bdd_results.csv")
    threshold = df["chi2_threshold"].iloc[0]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(df[~df.is_bad_data]["chi2_statistic"], bins=25, alpha=0.65, label="clean", color=CLEAN_COLOR)
    ax.hist(df[df.is_bad_data]["chi2_statistic"], bins=25, alpha=0.65, label="bad data injected", color=BAD_COLOR)
    ax.axvline(threshold, color="k", ls="--", lw=1.5, label=f"chi2 threshold ({threshold:.1f})")
    ax.set_xlabel("chi-square statistic J(x_hat)")
    ax.set_ylabel("count")
    ax.set_title(f"Fig — Classical BDD chi-square test — {grid.upper()}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"bdd_chi2_distribution_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_summary_bars():
    with open(REPORTS_DIR / "bdd_all_grids_summary.json") as f:
        summ = json.load(f)
    metrics = ["detection_rate", "false_alarm_rate", "convergence_rate"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(len(GRIDS))
    for ax, m in zip(axes, metrics):
        vals = [summ[g][m] for g in GRIDS]
        ax.bar(x, vals, color=CLEAN_COLOR)
        ax.set_xticks(x)
        ax.set_xticklabels([g.upper() for g in GRIDS])
        ax.set_ylim(0, 1.05)
        ax.set_title(m.replace("_", " "))
    fig.suptitle("Fig — Classical BDD summary across grids")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bdd_summary.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for g in GRIDS:
        plot_chi2_distribution(g)
    plot_summary_bars()
    print(f"saved -> {FIG_DIR}")
