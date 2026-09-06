"""Phase 6.1 figures: N-1 contingency severity and FP-audit comparison."""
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
REPORTS_DIR = ROOT / "reports" / "phase6"
FIG_DIR = ROOT / "visualizations" / "physbdd"
GRIDS = ["ieee14", "ieee39", "ieee118"]
ACCENT, SIGNAL = "#2E4F8A", "#B0670C"


def plot_n1_severity(grid: str):
    df = pd.read_csv(REPORTS_DIR / f"{grid}_n1_contingencies.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [SIGNAL if o else ACCENT for o in df.overload_present]
    ax.bar(df.line_idx, df.max_loading_pct.fillna(0), color=colors)
    ax.axhline(100, color="k", ls="--", lw=1, label="100% loading limit")
    ax.set_xlabel("line index removed")
    ax.set_ylabel("max post-outage line loading (%)")
    ax.set_title(f"Fig — N-1 contingency severity — {grid.upper()}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"n1_severity_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_fp_comparison():
    with open(REPORTS_DIR / "fp_audit_all_grids.json") as f:
        fp = json.load(f)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(GRIDS))
    width = 0.35
    overall = [fp[g]["fpr_overall_clean_test_set"] for g in GRIDS]
    top10 = [fp[g]["fpr_top10pct_highest_load_clean_samples"] for g in GRIDS]
    ax.bar(x - width / 2, overall, width, label="overall test set", color=ACCENT)
    ax.bar(x + width / 2, top10, width, label="top-10% highest-load (hard negatives)", color=SIGNAL)
    ax.set_xticks(x)
    ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_ylabel("D1 false-positive rate (clean model)")
    ax.set_title("Fig — FP audit: overall vs. high-severity legitimate load")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fp_audit_comparison.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for g in GRIDS:
        plot_n1_severity(g)
    plot_fp_comparison()
    print(f"saved -> {FIG_DIR}")
