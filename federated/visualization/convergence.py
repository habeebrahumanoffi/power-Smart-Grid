"""Convergence diagnostics: weight-update norm decay (aggregation stability)
and centralized-vs-federated overlay."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
CENTRALIZED_DIR = ROOT / "reports" / "pinn"
FEDERATED_DIR = ROOT / "reports" / "federated"
OUT_DIR = ROOT / "visualizations" / "federated"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})
ACCENT, SIGNAL = "#2E4F8A", "#B0670C"


def plot_weight_update_norm(grid: str):
    with open(FEDERATED_DIR / f"{grid}_federated_history.json") as f:
        hist = json.load(f)
    rounds = [h["round"] for h in hist]
    norms = [h["weight_update_norm"] for h in hist]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(rounds, norms, color=ACCENT, lw=1.5)
    ax.set_yscale("log")
    ax.set_xlabel("communication round")
    ax.set_ylabel("||global_weights(r) - global_weights(r-1)||")
    ax.set_title(f"Aggregation stability — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"weight_update_norm_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_centralized_vs_federated_curves(grid: str):
    with open(CENTRALIZED_DIR / f"{grid}_pinn_history.json") as f:
        c_hist = [h for h in json.load(f) if h["phase"] == "adam"]
    with open(FEDERATED_DIR / f"{grid}_federated_history.json") as f:
        f_hist = json.load(f)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([h["epoch"] for h in c_hist], [h["val_total"] for h in c_hist],
            color=ACCENT, lw=1.4, label="Centralized (per epoch)")
    ax.plot([h["round"] for h in f_hist], [h["global_val_total"] for h in f_hist],
            color=SIGNAL, lw=1.4, label="Federated (per round)")
    ax.set_yscale("log")
    ax.set_xlabel("epoch / communication round")
    ax.set_ylabel("validation total loss")
    ax.set_title(f"Centralized vs. federated convergence — {grid.upper()}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"centralized_vs_federated_convergence_{grid}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        plot_weight_update_norm(grid)
        plot_centralized_vs_federated_curves(grid)
        print(f"[{grid}] convergence figures -> {OUT_DIR}")
