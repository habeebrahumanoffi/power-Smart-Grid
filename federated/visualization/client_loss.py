"""Per-client local loss across communication rounds -- shows whether
clients stay in agreement (tight cluster) or drift apart under FedAvg."""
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


def plot_client_loss(grid: str):
    with open(FEDERATED_DIR / f"{grid}_federated_history.json") as f:
        hist = json.load(f)
    rounds = [h["round"] for h in hist]
    client_losses = np.array([h["client_final_losses"] for h in hist])  # (rounds, n_clients)
    n_clients = client_losses.shape[1]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cmap = plt.get_cmap("viridis", n_clients)
    for c in range(n_clients):
        axes[0].plot(rounds, client_losses[:, c], color=cmap(c), lw=1.1, label=f"client {c}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("communication round")
    axes[0].set_ylabel("local training loss (end of round)")
    axes[0].set_title("Per-client loss")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)

    dispersion = client_losses.std(axis=1)
    axes[1].plot(rounds, dispersion, color="#B0670C", lw=1.4)
    axes[1].set_xlabel("communication round")
    axes[1].set_ylabel("std across clients")
    axes[1].set_title("Cross-client loss dispersion")

    fig.suptitle(f"Client-level training — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"client_loss_{grid}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        plot_client_loss(grid)
        print(f"[{grid}] client loss figure -> {OUT_DIR}")
