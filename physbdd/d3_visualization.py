"""Phase 5.4 figures: gradient-attribution correlation plot and bus-level balance error."""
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


def plot_gradient_correlation(grid: str):
    df = pd.read_csv(REPORTS_DIR / f"{grid}_d3_gradient_attribution.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [SIGNAL if t else ACCENT for t in df.true_corridor]
    ax.bar(df.load_dim, df.mean_abs_gradient, color=colors)
    ax.set_xlabel("load input dimension")
    ax.set_ylabel("mean |d(residual)/d(x)| on triggered samples")
    ax.set_title(f"Fig — D3 gradient attribution (amber = true trigger corridor) — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"d3_gradient_correlation_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_bus_violation(grid: str):
    df = pd.read_csv(REPORTS_DIR / f"{grid}_d3_bus_violation.csv")
    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.1), 4.2))
    width = 0.4
    ax.bar(df.bus - width / 2, df.mean_violation_triggered, width, label="triggered", color=SIGNAL)
    ax.bar(df.bus + width / 2, df.mean_violation_clean_subset, width, label="clean subset", color=ACCENT)
    ax.set_xlabel("bus index")
    ax.set_ylabel("mean r_P^2+r_Q^2")
    ax.set_title(f"Fig — D3 bus-level Kirchhoff balance error — {grid.upper()}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"d3_balance_error_{grid}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for g in GRIDS:
        plot_gradient_correlation(g)
        plot_bus_violation(g)
    print(f"saved -> {FIG_DIR}")
