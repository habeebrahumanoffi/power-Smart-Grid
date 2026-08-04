"""Global model validation loss across communication rounds."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
FEDERATED_DIR = ROOT / "reports" / "federated"
OUT_DIR = ROOT / "visualizations" / "federated"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})
ACCENT, SIGNAL = "#2E4F8A", "#B0670C"


def plot_global_loss(grid: str):
    with open(FEDERATED_DIR / f"{grid}_federated_history.json") as f:
        hist = json.load(f)
    rounds = [h["round"] for h in hist]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, key, title in zip(axes, ["global_val_total", "global_val_data", "global_val_phys"],
                               ["Global Total Loss", "Global Data Loss", "Global Physics Loss"]):
        ax.plot(rounds, [h[key] for h in hist], color=ACCENT, lw=1.4)
        ax.set_yscale("log")
        ax.set_xlabel("communication round")
        ax.set_title(title)
    fig.suptitle(f"Federated global model loss — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"global_loss_{grid}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        plot_global_loss(grid)
        print(f"[{grid}] global loss figure -> {OUT_DIR}")
