"""Phase 8 — required figures: ROC/PR curves, PFIS distributions, weight
sensitivity, ablation/comparison bars. Reads only Phase 8's own CSV/JSON
outputs plus the reused Phase 5 per-sample score files."""
import json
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
from physbdd.phase8_retune import load_grid, split_val_test, fuse, GRIDS, OUT_DIR  # noqa: E402

FIG_DIR = ROOT / "visualizations" / "phase8"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fig_roc_pr(selected_weights: dict):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for i, g in enumerate(GRIDS):
        _, test_df = split_val_test(load_grid(g))
        labels = test_df["triggered"].to_numpy()
        orig = fuse(test_df, {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20})
        retuned = fuse(test_df, selected_weights)
        for scores, label, color in [(orig, "Original PFIS", "#B0670C"), (retuned, "Retuned PFIS", "#2E4F8A")]:
            fpr, tpr, _ = roc_curve(labels, scores)
            axes[0, i].plot(fpr, tpr, label=label, color=color, lw=1.6)
            prec, rec, _ = precision_recall_curve(labels, scores)
            axes[1, i].plot(rec, prec, label=label, color=color, lw=1.6)
        axes[0, i].plot([0, 1], [0, 1], "k--", lw=0.7)
        axes[0, i].set_title(f"{g.upper()} — ROC (test split)"); axes[0, i].set_xlabel("FPR"); axes[0, i].set_ylabel("TPR")
        axes[1, i].set_title(f"{g.upper()} — PR (test split)"); axes[1, i].set_xlabel("Recall"); axes[1, i].set_ylabel("Precision")
        axes[0, i].legend(fontsize=8); axes[1, i].legend(fontsize=8)
    fig.suptitle("Fig 7-8 — Original vs. Retuned PFIS, ROC/PR curves per grid")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_pr_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig_distributions(selected_weights: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for i, g in enumerate(GRIDS):
        _, test_df = split_val_test(load_grid(g))
        mask = test_df["triggered"].to_numpy().astype(bool)
        retuned = fuse(test_df, selected_weights)
        axes[i].hist(retuned[~mask], bins=25, alpha=0.6, label="clean", color="#1B7A4A", density=True)
        axes[i].hist(retuned[mask], bins=25, alpha=0.6, label="triggered", color="#B0670C", density=True)
        axes[i].set_title(f"{g.upper()} — Retuned PFIS distribution"); axes[i].legend(fontsize=8)
    fig.suptitle("Fig 9 — Retuned PFIS score distributions (test split)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pfis_distributions.png", bbox_inches="tight")
    plt.close(fig)


def fig_weight_sensitivity():
    search = pd.read_csv(OUT_DIR / "weight_search_results.csv")
    grid_only = search[search["strategy"].str.startswith("grid_")].dropna(subset=["w_D2"])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sc = ax.scatter(grid_only["w_D2"], grid_only["macro_val_auc"], c=grid_only["w_D1"], cmap="viridis", s=18)
    ax.set_xlabel("D2 weight"); ax.set_ylabel("Macro validation AUROC")
    ax.set_title("Fig 10 — weight sensitivity: D2 weight vs. macro val AUROC\n(color = D1 weight)")
    fig.colorbar(sc, label="D1 weight")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "weight_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def fig_ablation_comparison():
    abl = pd.read_csv(OUT_DIR / "ablation_comparison.csv").sort_values("macro_val_auc", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#2E4F8A" if s == "Drop_D2" else "#B0670C" if s == "Original_PFIS" else "#888888"
              for s in abl["strategy"]]
    ax.bar(abl["strategy"], abl["macro_val_auc"], color=colors)
    ax.set_xticks(range(len(abl))); ax.set_xticklabels(abl["strategy"], rotation=30, ha="right")
    ax.set_ylabel("Macro validation AUROC")
    ax.set_title("Fig 6 — ablation: individual detectors vs. fusion strategies (validation split)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_original_vs_retuned_bars():
    df = pd.read_csv(OUT_DIR / "per_grid_test_metrics.csv")
    sel = df[df["method"].isin(["Original_PFIS"]) | df["method"].str.startswith("Retuned_PFIS")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(GRIDS)); width = 0.35
    for i, method in enumerate(sel["method"].unique()):
        vals = [sel[(sel.method == method) & (sel.grid == g)]["roc_auc"].values[0] for g in GRIDS]
        ax.bar(x + i * width, vals, width, label=method)
    ax.set_xticks(x + width / 2); ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_ylabel("Test-split ROC-AUC"); ax.legend(fontsize=8)
    ax.set_title("Fig 5 — Original vs. Retuned PFIS, per-grid test AUROC")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "original_vs_retuned_bars.png", bbox_inches="tight")
    plt.close(fig)


def fig_phase7_robustness():
    p = OUT_DIR / "phase7_robustness_check.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
    for i, g in enumerate(GRIDS):
        sub = df[df.grid == g]
        axes[i].plot(sub.mu, sub.original_pfis_auc, "o-", label="Original PFIS", color="#B0670C")
        axes[i].plot(sub.mu, sub.retuned_pfis_auc, "o-", label="Retuned PFIS", color="#2E4F8A")
        axes[i].axhline(0.5, color="k", ls="--", lw=0.7)
        axes[i].set_xscale("symlog", linthresh=1e-3); axes[i].set_xlabel("mu (Phase 7 adaptive attacker)")
        axes[i].set_title(g.upper()); axes[i].legend(fontsize=8)
    axes[0].set_ylabel("AUROC vs. Phase 7 adaptive attacker")
    fig.suptitle("Fig 11 — Phase 8 robustness check against Phase 7's adaptive attacker")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "phase7_robustness.png", bbox_inches="tight")
    plt.close(fig)


def generate_all():
    with open(OUT_DIR / "selected_weights.json") as f:
        selected = json.load(f)
    fig_roc_pr(selected["weights"])
    fig_distributions(selected["weights"])
    fig_weight_sensitivity()
    fig_ablation_comparison()
    fig_original_vs_retuned_bars()
    fig_phase7_robustness()
    print(f"Phase 8 figures -> {FIG_DIR}")


if __name__ == "__main__":
    generate_all()
