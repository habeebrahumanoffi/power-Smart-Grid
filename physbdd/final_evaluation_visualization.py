"""Phase 5.8 figures: ROC, PR, and confusion matrices, PhysBDD vs. Classical BDD."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPORTS_DIR = ROOT / "reports" / "phase5"
FIG_DIR = ROOT / "visualizations" / "physbdd"
FIG_PAPER = ROOT / "visualizations" / "paper_figures"
GRIDS = ["ieee14", "ieee39", "ieee118"]
PHYSBDD_COLOR, BDD_COLOR = "#1B7A4A", "#4C6B8A"


def plot_roc_pr(grid: str):
    with open(REPORTS_DIR / f"{grid}_evaluation.json") as f:
        ev = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, color in [("PhysBDD", PHYSBDD_COLOR), ("ClassicalBDD", BDD_COLOR)]:
        d = ev[name]
        axes[0].plot(d["roc_curve"]["fpr"], d["roc_curve"]["tpr"], color=color, lw=1.8,
                     label=f"{name} (AUC={d['roc_auc']:.3f})")
        axes[1].plot(d["pr_curve"]["recall"], d["pr_curve"]["precision"], color=color, lw=1.8,
                     label=f"{name} (AUC={d['pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[0].set_title("ROC")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("Precision-Recall")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Fig — PhysBDD vs. Classical BDD — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"eval_roc_pr_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusion(grid: str):
    with open(REPORTS_DIR / f"{grid}_evaluation.json") as f:
        ev = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name in zip(axes, ["PhysBDD", "ClassicalBDD"]):
        d = ev[name]
        cm = np.array([[d["tn"], d["fp"]], [d["fn"], d["tp"]]])
        im = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["clean", "triggered"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["clean", "triggered"])
        ax.set_xlabel("predicted"); ax.set_ylabel("actual")
        ax.set_title(name)
    fig.suptitle(f"Fig — Confusion matrices — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"eval_confusion_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_summary_bars():
    import pandas as pd
    df = pd.read_csv(REPORTS_DIR / "evaluation_summary.csv")
    metrics = ["roc_auc", "f1", "false_positive_rate"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    x = np.arange(len(GRIDS))
    width = 0.35
    for ax, m in zip(axes, metrics):
        phys = [df[(df.grid == g) & (df.detector == "PhysBDD")][m].values[0] for g in GRIDS]
        bdd = [df[(df.grid == g) & (df.detector == "ClassicalBDD")][m].values[0] for g in GRIDS]
        ax.bar(x - width / 2, phys, width, label="PhysBDD", color=PHYSBDD_COLOR)
        ax.bar(x + width / 2, bdd, width, label="ClassicalBDD (on model output)", color=BDD_COLOR)
        ax.set_xticks(x); ax.set_xticklabels([g.upper() for g in GRIDS])
        ax.set_title(m)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Fig — Phase 5.8 summary: PhysBDD vs. Classical BDD")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_summary.png", bbox_inches="tight")
    FIG_PAPER.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PAPER / "fig_phase5_eval_summary.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for g in GRIDS:
        plot_roc_pr(g)
        plot_confusion(g)
    plot_summary_bars()
    print(f"saved -> {FIG_DIR}")
