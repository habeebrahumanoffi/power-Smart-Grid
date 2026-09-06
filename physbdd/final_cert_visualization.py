"""Final Certificate Decision — figures. Reuses certificate_recalibration's
already-computed data plus this phase's own sweep/stability results."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_curve, precision_recall_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.phase8_retune import load_grid, split_val_test, fuse as fuse_df  # noqa: E402
from physbdd.certrecal_pfis_v2 import PFIS_V1_WEIGHTS, PFIS_V2_WEIGHTS  # noqa: E402

CERTRECAL_DIR = ROOT / "reports" / "certificate_recalibration"
FINAL_DIR = ROOT / "reports" / "final_certificate"
FIG_DIR = ROOT / "visualizations" / "final_certificate"
FIG_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]
COLORS = {"v1": "#B0670C", "v2": "#2E4F8A"}


def fig_roc_pr():
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for i, g in enumerate(GRIDS):
        _, test_df = split_val_test(load_grid(g))
        labels = test_df["triggered"].to_numpy()
        for version, weights in [("v1", PFIS_V1_WEIGHTS), ("v2", PFIS_V2_WEIGHTS)]:
            scores = fuse_df(test_df, weights)
            fpr, tpr, _ = roc_curve(labels, scores)
            axes[0, i].plot(fpr, tpr, label=f"PFIS-{version}", color=COLORS[version], lw=1.6)
            prec, rec, _ = precision_recall_curve(labels, scores)
            axes[1, i].plot(rec, prec, label=f"PFIS-{version}", color=COLORS[version], lw=1.6)
        axes[0, i].plot([0, 1], [0, 1], "k--", lw=0.6)
        axes[0, i].set_title(f"{g.upper()} ROC"); axes[0, i].legend(fontsize=8)
        axes[1, i].set_title(f"{g.upper()} PR"); axes[1, i].legend(fontsize=8)
    fig.suptitle("Fig 1-2 — PFIS-v1 vs v2, ROC/PR (held-out test split)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_pr_v1_vs_v2.png", bbox_inches="tight")
    plt.close(fig)


def fig_distributions_and_thresholds():
    import json
    with open(CERTRECAL_DIR / "selected_thresholds.json") as f:
        thresholds = json.load(f)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for i, g in enumerate(GRIDS):
        _, test_df = split_val_test(load_grid(g))
        mask = test_df["triggered"].to_numpy().astype(bool)
        v2_scores = fuse_df(test_df, PFIS_V2_WEIGHTS)
        axes[i].hist(v2_scores[~mask], bins=25, alpha=0.6, label="clean", color="#1B7A4A", density=True)
        axes[i].hist(v2_scores[mask], bins=25, alpha=0.6, label="triggered", color="#B0670C", density=True)
        axes[i].axvline(thresholds["v1"]["global_threshold"], color=COLORS["v1"], ls="--", label="v1 tau")
        axes[i].axvline(thresholds["v2"]["global_threshold"], color=COLORS["v2"], ls="--", label="v2 tau")
        axes[i].set_title(f"{g.upper()} PFIS-v2 distribution + thresholds"); axes[i].legend(fontsize=7)
    fig.suptitle("Fig 3-4 — PFIS distributions and calibrated thresholds")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "distributions_and_thresholds.png", bbox_inches="tight")
    plt.close(fig)


def fig_n1_comparison():
    df = pd.read_csv(CERTRECAL_DIR / "n1_fp_analysis.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(GRIDS)); width = 0.35
    for i, version in enumerate(["v1", "v2"]):
        vals = [df[(df.grid == g) & (df.version == version)]["fpr_top10pct_highest_load"].values[0] for g in GRIDS]
        ax.bar(x + i * width, vals, width, label=f"PFIS-{version}", color=COLORS[version])
    ax.set_xticks(x + width / 2); ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_ylabel("N-1 / top-10%-load FPR"); ax.legend()
    ax.set_title("Fig 5 — N-1 legitimate-stress false-positive rate, v1 vs v2")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "n1_fp_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_basic_adaptive_detection():
    df = pd.read_csv(CERTRECAL_DIR / "certificate_metrics.csv")
    basic = df[df.attack == "basic"]
    adaptive = df[df.attack.str.startswith("adaptive")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, data, title in [(axes[0], basic, "Fig 6 — Basic attack TPR"), (axes[1], adaptive, "Fig 7 — Adaptive attack mean TPR")]:
        piv = data.groupby(["grid", "version"])["tpr"].mean().unstack()
        piv = piv.reindex(GRIDS)
        x = np.arange(len(GRIDS)); width = 0.35
        for i, version in enumerate(["v1", "v2"]):
            ax.bar(x + i * width, piv[version], width, label=f"PFIS-{version}", color=COLORS[version])
        ax.set_xticks(x + width / 2); ax.set_xticklabels([g.upper() for g in GRIDS])
        ax.set_ylabel("TPR"); ax.set_title(title); ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "basic_adaptive_detection.png", bbox_inches="tight")
    plt.close(fig)


def fig_threshold_sweep():
    df = pd.read_csv(FINAL_DIR / "v2_threshold_sweep.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for g, color in zip(GRIDS, ["#1B7A4A", "#B0670C", "#2E4F8A"]):
        sub = df[df.grid == g]
        axes[0].plot(sub.target_val_fpr, sub.n1_top10_fpr_v2, "o-", color=color, label=f"{g.upper()} v2")
        axes[0].axhline(sub.n1_top10_fpr_v1_reference.iloc[0], color=color, ls=":", lw=1)
        axes[1].plot(sub.target_val_fpr, sub.basic_tpr, "o-", color=color, label=f"{g.upper()} v2")
    axes[0].invert_xaxis(); axes[0].set_xlabel("v2 validation target FPR (stricter →)")
    axes[0].set_ylabel("N-1 top10 FPR (dotted = v1 reference)"); axes[0].legend(fontsize=7)
    axes[0].set_title("Fig 8a — Can stricter v2 threshold match v1's N-1 FPR?")
    axes[1].invert_xaxis(); axes[1].set_xlabel("v2 validation target FPR (stricter →)")
    axes[1].set_ylabel("Basic-attack TPR"); axes[1].legend(fontsize=7)
    axes[1].set_title("Fig 8b — ...at what cost to detection?")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v2_threshold_sweep.png", bbox_inches="tight")
    plt.close(fig)


def generate_all():
    fig_roc_pr()
    fig_distributions_and_thresholds()
    fig_n1_comparison()
    fig_basic_adaptive_detection()
    fig_threshold_sweep()
    print(f"Final certificate figures -> {FIG_DIR}")


if __name__ == "__main__":
    generate_all()
