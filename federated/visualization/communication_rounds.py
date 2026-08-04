"""Communication cost: per-round payload and cumulative bytes transferred
over the course of training -- the timeline a real deployment would care about."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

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


def plot_communication(grid: str):
    df = pd.read_csv(FEDERATED_DIR / f"{grid}_communication_log.csv")
    per_round = df.groupby("round")["n_bytes"].sum() / 1e6  # MB per round (up+down, all clients)
    cumulative = per_round.cumsum()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(per_round.index, per_round.values, color=ACCENT, width=0.8)
    axes[0].set_xlabel("communication round")
    axes[0].set_ylabel("MB transferred (all clients, up+down)")
    axes[0].set_title("Per-round communication volume")

    axes[1].plot(cumulative.index, cumulative.values, color=SIGNAL, lw=1.6)
    axes[1].set_xlabel("communication round")
    axes[1].set_ylabel("cumulative MB")
    axes[1].set_title("Communication timeline (cumulative)")

    fig.suptitle(f"Federated communication cost — {grid.upper()}  "
                 f"(total: {cumulative.iloc[-1]:.1f} MB over {len(per_round)} rounds)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"communication_{grid}.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        plot_communication(grid)
        print(f"[{grid}] communication figure -> {OUT_DIR}")
