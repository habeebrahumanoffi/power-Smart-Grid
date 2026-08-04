"""Each client's own last-round model vs. the aggregated global model, on the
shared test set -- shows what aggregation buys over any single client alone."""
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
ACCENT, SIGNAL = "#2E4F8A", "#1B7A4A"


def plot_client_performance(grid: str):
    with open(FEDERATED_DIR / f"{grid}_per_client_final_eval.json") as f:
        per_client = json.load(f)
    with open(FEDERATED_DIR / f"{grid}_federated_metrics.json") as f:
        global_metrics = json.load(f)

    cids = [c["client_id"] for c in per_client]
    r2 = [c["R2"] for c in per_client]
    mae = [c["MAE"] for c in per_client]
    phys = [c["physics_residual_mean"] for c in per_client]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, vals, gval, title in zip(
        axes, [r2, mae, phys],
        [global_metrics["overall"]["R2"], global_metrics["overall"]["MAE"], global_metrics["physics_residual"]["residual_mean"]],
        ["R² (test set)", "MAE (test set)", "Physics residual (test set)"],
    ):
        ax.bar(cids, vals, color=ACCENT, label="individual client model")
        ax.axhline(gval, color=SIGNAL, ls="--", lw=1.8, label="aggregated global model")
        ax.set_xlabel("client")
        ax.set_xticks(cids)
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"Client vs. aggregated global model, last round — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"client_performance_{grid}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        try:
            plot_client_performance(grid)
            print(f"[{grid}] client performance figure -> {OUT_DIR}")
        except FileNotFoundError as e:
            print(f"[{grid}] skipped: {e}")
