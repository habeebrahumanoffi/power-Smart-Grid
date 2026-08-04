"""Federated global model's physics-consistency figures -- same style as
Phase 2's centralized physics figures, for direct visual comparison."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
FEDERATED_DIR = ROOT / "reports" / "federated"
OUT_DIR = ROOT / "visualizations" / "federated"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})
ACCENT = "#2E4F8A"


def plot_power_balance_heatmap(grid: str):
    preds = np.load(FEDERATED_DIR / f"{grid}_federated_predictions.npz")
    r_p, r_q = preds["r_p"], preds["r_q"]
    balance_err = np.sqrt(r_p ** 2 + r_q ** 2)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(balance_err[:200].T, aspect="auto", cmap="magma")
    ax.set_xlabel("test sample")
    ax.set_ylabel("bus index")
    ax.set_title(f"Federated PINN power balance error — {grid.upper()} (first 200 test samples)")
    fig.colorbar(im, ax=ax, label="p.u.")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"power_balance_heatmap_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_residual_distribution(grid: str):
    preds = np.load(FEDERATED_DIR / f"{grid}_federated_predictions.npz")
    per_sample = preds["physics_residual_per_sample"]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(np.log10(per_sample + 1e-12), bins=50, color=ACCENT, alpha=0.85)
    ax.set_xlabel("log10(physics residual), per test sample")
    ax.set_title(f"Federated PINN physics-residual distribution — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"physics_residual_distribution_{grid}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        plot_power_balance_heatmap(grid)
        plot_residual_distribution(grid)
        print(f"[{grid}] federated physics figures -> {OUT_DIR}")
