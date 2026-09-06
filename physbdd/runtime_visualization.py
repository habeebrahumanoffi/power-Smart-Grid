"""Phase 6.3 figure: training/detection time and model size across grids."""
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


def plot_runtime():
    df = pd.read_csv(REPORTS_DIR / "runtime_summary.csv").set_index("grid").loc[GRIDS]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    x = np.arange(len(GRIDS))

    axes[0].bar(x - 0.25, df.centralized_train_s, 0.25, label="centralized", color="#4C6B8A")
    axes[0].bar(x, df.federated_train_s, 0.25, label="federated", color="#B0670C")
    axes[0].bar(x + 0.25, df.attack_train_s, 0.25, label="attack", color="#1B7A4A")
    axes[0].set_xticks(x); axes[0].set_xticklabels([g.upper() for g in GRIDS])
    axes[0].set_ylabel("seconds"); axes[0].set_title("Training time")
    axes[0].legend(frameon=False, fontsize=7)

    axes[1].bar(x, df.per_sample_ms, color="#2E4F8A")
    axes[1].set_xticks(x); axes[1].set_xticklabels([g.upper() for g in GRIDS])
    axes[1].set_ylabel("ms/sample"); axes[1].set_title("Detection time (D1+D2)")

    axes[2].bar(x, df.size_kb_fp32, color="#B0670C")
    axes[2].set_xticks(x); axes[2].set_xticklabels([g.upper() for g in GRIDS])
    axes[2].set_ylabel("KB (fp32)"); axes[2].set_title("Model size")

    fig.suptitle("Fig — Runtime & memory across grids")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "runtime_analysis.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_runtime()
    print(f"saved -> {FIG_DIR}")
