"""Certificate Recalibration — required figures."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.phase8_retune import load_grid, split_val_test, fuse as fuse_df  # noqa: E402
from physbdd.certrecal_pfis_v2 import PFIS_V1_WEIGHTS, PFIS_V2_WEIGHTS  # noqa: E402

OUT_DIR = ROOT / "reports" / "certificate_recalibration"
FIG_DIR = ROOT / "visualizations" / "certificate_recalibration"
FIG_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]


def fig_pfis_distributions():
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    with open(OUT_DIR / "selected_thresholds.json") as f:
        thresholds = json.load(f)
    for row, (version, weights) in enumerate([("v1", PFIS_V1_WEIGHTS), ("v2", PFIS_V2_WEIGHTS)]):
        for col, g in enumerate(GRIDS):
            _, test_df = split_val_test(load_grid(g))
            scores, mask = fuse_df(test_df, weights), test_df["triggered"].to_numpy().astype(bool)
            tau_info = thresholds[version]
            tau = tau_info["global_threshold"] if tau_info["using"] == "global" else tau_info["per_grid_threshold"][g]
            ax = axes[row, col]
            ax.hist(scores[~mask], bins=25, alpha=0.6, label="clean", color="#1B7A4A", density=True)
            ax.hist(scores[mask], bins=25, alpha=0.6, label="triggered", color="#B0670C", density=True)
            ax.axvline(tau, color="k", ls="--", lw=1.2, label=f"tau={tau:.3f}")
            ax.set_title(f"PFIS-{version} — {g.upper()}"); ax.legend(fontsize=7)
    fig.suptitle("PFIS-v1 vs v2 score distributions with calibrated thresholds (test split)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pfis_distributions.png", bbox_inches="tight")
    plt.close(fig)


def fig_roc_pr():
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for g_i, g in enumerate(GRIDS):
        _, test_df = split_val_test(load_grid(g))
        labels = test_df["triggered"].to_numpy()
        for version, weights, color in [("v1", PFIS_V1_WEIGHTS, "#B0670C"), ("v2", PFIS_V2_WEIGHTS, "#2E4F8A")]:
            scores = fuse_df(test_df, weights)
            fpr, tpr, _ = roc_curve(labels, scores)
            prec, rec, _ = precision_recall_curve(labels, scores)
            axes[0, g_i].plot(fpr, tpr, label=f"PFIS-{version}", color=color, lw=1.6)
            axes[1, g_i].plot(rec, prec, label=f"PFIS-{version}", color=color, lw=1.6)
        axes[0, g_i].plot([0, 1], [0, 1], "k--", lw=0.6)
        axes[0, g_i].set_title(f"{g.upper()} ROC"); axes[0, g_i].legend(fontsize=8)
        axes[1, g_i].set_title(f"{g.upper()} PR"); axes[1, g_i].legend(fontsize=8)
    fig.suptitle("PFIS-v1 vs v2 — ROC / PR (test split)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_pr_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig_confusion_matrices():
    df = pd.read_csv(OUT_DIR / "certificate_metrics.csv")
    basic = df[df.attack == "basic"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for row, version in enumerate(["v1", "v2"]):
        for col, g in enumerate(GRIDS):
            r = basic[(basic.grid == g) & (basic.version == version)].iloc[0]
            cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
            ax = axes[row, col]
            ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["clean", "triggered"])
            ax.set_yticks([0, 1]); ax.set_yticklabels(["clean", "triggered"])
            ax.set_title(f"PFIS-{version} {g.upper()}")
    fig.suptitle("Confusion matrices, basic attack, test split")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def fig_certificate_decisions():
    certs = pd.read_csv(OUT_DIR / "certificate_decisions.csv")
    order = ["TRUSTED", "SUSPICIOUS", "POISONED"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, version in zip(axes, ["v1", "v2"]):
        sub = certs[certs.version == version]
        counts = sub.status.value_counts().reindex(order, fill_value=0)
        ax.bar(order, counts, color=["#1B7A4A", "#B0670C", "#8A2E2E"])
        ax.set_title(f"PFIS-{version} certificate decisions\n(across clean + basic + 5 adaptive mu, x3 grids)")
    fig.suptitle("Certificate decision distribution — old (v1) vs. calibrated (v2)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "certificate_decision_distribution.png", bbox_inches="tight")
    plt.close(fig)


def fig_n1_fp_analysis():
    n1 = pd.read_csv(OUT_DIR / "n1_fp_analysis.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(GRIDS)); width = 0.35
    for i, version in enumerate(["v1", "v2"]):
        vals = [n1[(n1.grid == g) & (n1.version == version)]["fpr_top10pct_highest_load"].values[0] for g in GRIDS]
        ax.bar(x + i * width, vals, width, label=f"PFIS-{version}")
    ax.axhline(0.05, color="k", ls="--", lw=0.7, label="target FPR (0.05)")
    ax.set_xticks(x + width / 2); ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_ylabel("FPR, top-10%-highest-load clean samples"); ax.legend(fontsize=8)
    ax.set_title("N-1 / legitimate-stress false-positive rate — old vs. calibrated")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "n1_fp_analysis.png", bbox_inches="tight")
    plt.close(fig)


def fig_threshold_comparison():
    with open(OUT_DIR / "selected_thresholds.json") as f:
        thresholds = json.load(f)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(GRIDS)); width = 0.35
    for i, version in enumerate(["v1", "v2"]):
        t = thresholds[version]
        vals = [t["global_threshold"] if t["using"] == "global" else t["per_grid_threshold"][g] for g in GRIDS]
        ax.bar(x + i * width, vals, width, label=f"PFIS-{version} ({thresholds[version]['using']})")
    ax.set_xticks(x + width / 2); ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_ylabel("Calibrated threshold (tau)"); ax.legend(fontsize=8)
    ax.set_title("Calibrated thresholds, 5%-FPR-constrained on validation split")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "threshold_comparison.png", bbox_inches="tight")
    plt.close(fig)


def generate_all():
    fig_pfis_distributions()
    fig_roc_pr()
    fig_confusion_matrices()
    fig_certificate_decisions()
    fig_n1_fp_analysis()
    fig_threshold_comparison()
    print(f"figures -> {FIG_DIR}")


if __name__ == "__main__":
    generate_all()
