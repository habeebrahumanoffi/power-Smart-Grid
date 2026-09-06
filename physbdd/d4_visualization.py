"""Phase 5.5 figures: D4 scan curve and recovered-vs-true trigger localization."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPORTS_DIR = ROOT / "reports" / "phase5"
FIG_DIR = ROOT / "visualizations" / "physbdd"
GRIDS = ["ieee14", "ieee39", "ieee118"]
ACCENT, SIGNAL = "#2E4F8A", "#B0670C"


def plot_scan_curve(grid: str):
    df = pd.read_csv(REPORTS_DIR / f"{grid}_d4_scan.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = [SIGNAL if f else ACCENT for f in df.flagged]
    ax.bar(df.scale, df.deviation, width=0.06, color=colors)
    ax.set_xlabel("candidate-corridor load scale factor")
    ax.set_ylabel("deviation from baseline physical trend")
    ax.set_title(f"Fig — D4 trigger-region scan (amber = flagged) — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"d4_scan_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_localization(grid: str):
    with open(REPORTS_DIR / f"{grid}_d4_summary.json") as f:
        s = json.load(f)
    n = max(max(s["recovered_dims"], default=0), max(s["true_dims"], default=0)) + 1
    fig, ax = plt.subplots(figsize=(max(8, n * 0.15), 2.2))
    for d in range(n):
        rec, true = d in s["recovered_dims"], d in s["true_dims"]
        color = "#1B7A4A" if rec and true else (SIGNAL if rec else (ACCENT if true else "#DDDDDD"))
        ax.bar(d, 1, color=color, width=0.9)
    ax.set_yticks([])
    ax.set_xlabel("load dimension")
    ax.set_title(f"D4 recovered (amber) vs. true (blue) vs. both (green) — {grid.upper()}, IoU={s['dim_iou']:.2f}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"d4_localization_{grid}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for g in GRIDS:
        plot_scan_curve(g)
        plot_localization(g)
    print(f"saved -> {FIG_DIR}")
