"""Random Forest vs. SVR comparison figures (classical baselines only --
the full three-way comparison including the PINN lives in evaluation/final_results.py)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROCESSED_DIR = ROOT / "data" / "processed"
BASELINE_DIR = ROOT / "reports" / "baseline"
FIG_PRED = ROOT / "visualizations" / "prediction"
FIG_CMP = ROOT / "visualizations" / "comparisons"
FIG_PRED.mkdir(parents=True, exist_ok=True)
FIG_CMP.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})
COLORS = {"RandomForest": "#4C6B8A", "SVR": "#B0670C"}
GRIDS = ["ieee14", "ieee39", "ieee118"]


def plot_feature_importance(grid: str, top_n: int = 20):
    preds = np.load(BASELINE_DIR / f"{grid}_random_forest_predictions.npz")
    importances = preds["feature_importances"]
    with open(PROCESSED_DIR / grid / "feature_columns.json") as f:
        cols = json.load(f)["classical_input_cols"]

    order = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([cols[i] for i in order][::-1], importances[order][::-1], color=COLORS["RandomForest"])
    ax.set_xlabel("importance")
    ax.set_title(f"Random Forest feature importance — {grid.upper()} (top {top_n})")
    fig.tight_layout()
    fig.savefig(FIG_PRED / f"rf_feature_importance_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_rf_vs_svr_bars():
    metrics = ["MAE", "RMSE", "R2", "MAPE"]
    data = {m: {"RandomForest": [], "SVR": []} for m in metrics}
    for grid in GRIDS:
        for model, tag in [("RandomForest", "random_forest"), ("SVR", "svr")]:
            with open(BASELINE_DIR / f"{grid}_{tag}_metrics.json") as f:
                r = json.load(f)["overall"]
            for m in metrics:
                data[m][model].append(r[m])

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    x = np.arange(len(GRIDS))
    width = 0.35
    for ax, m in zip(axes, metrics):
        ax.bar(x - width / 2, data[m]["RandomForest"], width, label="Random Forest", color=COLORS["RandomForest"])
        ax.bar(x + width / 2, data[m]["SVR"], width, label="SVR", color=COLORS["SVR"])
        ax.set_xticks(x)
        ax.set_xticklabels([g.upper() for g in GRIDS])
        ax.set_title(m)
        if m in ("MAPE",):
            ax.set_yscale("log")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Random Forest vs. SVR — baseline comparison")
    fig.tight_layout()
    fig.savefig(FIG_CMP / "rf_vs_svr_metrics.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for grid in GRIDS:
        plot_feature_importance(grid)
    plot_rf_vs_svr_bars()
    print(f"saved -> {FIG_PRED} , {FIG_CMP}")
