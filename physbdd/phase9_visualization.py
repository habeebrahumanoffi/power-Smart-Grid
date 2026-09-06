"""Phase 9 — required figures (Step 8)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "reports" / "phase9"
FIG_DIR = ROOT / "visualizations" / "phase9"
FIG_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]
COLORS = {"ieee14": "#1B7A4A", "ieee39": "#B0670C", "ieee118": "#2E4F8A"}


def fig_auroc_asr_residual_vs_mu():
    df = pd.read_csv(OUT_DIR / "grid_comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for g in GRIDS:
        sub = df[df.grid == g]
        axes[0].plot(sub.mu, sub.roc_auc, "o-", label=g.upper(), color=COLORS[g])
        axes[1].plot(sub.mu, sub.peak_asr, "o-", label=g.upper(), color=COLORS[g])
        axes[2].plot(sub.mu, sub.physics_residual, "o-", label=g.upper(), color=COLORS[g])
    for ax, title, ylab in zip(axes, ["AUROC vs mu", "Peak ASR vs mu", "Physics residual vs mu"],
                                 ["Original PFIS AUROC", "Peak ASR", "Physics residual"]):
        ax.set_xscale("symlog", linthresh=1e-3); ax.set_xlabel("mu"); ax.set_ylabel(ylab); ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Fig 1-3 — cross-grid comparison vs. adaptive-attack strength")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "auroc_asr_residual_vs_mu.png", bbox_inches="tight")
    plt.close(fig)


def fig_detector_comparison():
    df = pd.read_csv(OUT_DIR / "detector_level_auroc.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for i, g in enumerate(GRIDS):
        sub = df[df.grid == g]
        for d, color in zip(["D1", "D2", "D3", "D4"], ["#1B7A4A", "#B0670C", "#2E4F8A", "#8A2E6F"]):
            dsub = sub[sub.detector == d]
            axes[i].plot(dsub.mu, dsub.roc_auc, "o-", label=d, color=color)
        axes[i].axhline(0.5, color="k", ls="--", lw=0.7)
        axes[i].set_xscale("symlog", linthresh=1e-3); axes[i].set_title(g.upper()); axes[i].set_xlabel("mu")
        axes[i].legend(fontsize=8)
    axes[0].set_ylabel("Per-detector AUROC")
    fig.suptitle("Fig 4 — D1-D4 individual AUROC vs mu, per grid (note D4 < 0.5 on IEEE118)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "detector_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_residual_distribution():
    df = pd.read_csv(OUT_DIR / "residual_dilution_analysis.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for g in GRIDS:
        sub = df[df.grid == g]
        axes[0].plot(sub.mu, sub.triggered_mean, "o-", label=g.upper(), color=COLORS[g])
        axes[1].plot(sub.mu, sub.top5_bus_mass_fraction_triggered, "o-", label=g.upper(), color=COLORS[g])
    axes[0].set_xscale("symlog", linthresh=1e-3); axes[0].set_title("Mean triggered-sample residual vs mu")
    axes[0].set_xlabel("mu"); axes[0].legend(fontsize=8)
    axes[1].set_xscale("symlog", linthresh=1e-3); axes[1].set_title("Top-5-bus residual mass fraction vs mu\n(dilution: lower = residual spread across more buses)")
    axes[1].set_xlabel("mu"); axes[1].legend(fontsize=8)
    fig.suptitle("Fig 5-6 — IEEE118 residual dilution (structural root cause)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "residual_dilution.png", bbox_inches="tight")
    plt.close(fig)


def fig_original_vs_retuned_vs_improved():
    df = pd.read_csv(OUT_DIR / "ieee118_phase7_generalization.csv")
    fig, ax = plt.subplots(figsize=(7, 5))
    for method, color in zip(df.method.unique(), ["#B0670C", "#2E4F8A", "#1B7A4A"]):
        sub = df[df.method == method]
        ax.plot(sub.mu, sub.roc_auc, "o-", label=method, color=color)
    ax.axhline(0.5, color="k", ls="--", lw=0.7)
    ax.set_xscale("symlog", linthresh=1e-3); ax.set_xlabel("mu"); ax.set_ylabel("AUROC")
    ax.set_title("Fig 7 — IEEE118: Original vs. Global-Retuned vs. IEEE118-Specific PFIS\n(out-of-sample: weights calibrated on Phase 5 data only, tested on Phase 7 mu-sweep)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "original_vs_retuned_vs_improved.png", bbox_inches="tight")
    plt.close(fig)


def fig_grid_comparison_summary():
    df = pd.read_csv(OUT_DIR / "grid_comparison.csv")
    mu1 = df[df.mu == 1.0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(mu1.grid.str.upper(), mu1.roc_auc, color=[COLORS[g] for g in mu1.grid])
    axes[0].axhline(0.5, color="k", ls="--", lw=0.7); axes[0].set_title("Original PFIS AUROC at mu=1.0")
    axes[1].bar(mu1.grid.str.upper(), mu1.n_bus, color=[COLORS[g] for g in mu1.grid])
    axes[1].set_title("Grid size (n_bus)")
    fig.suptitle("Fig 8 — IEEE14 vs IEEE39 vs IEEE118 at the strongest adaptive attack (mu=1.0)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "grid_comparison_summary.png", bbox_inches="tight")
    plt.close(fig)


def generate_all():
    fig_auroc_asr_residual_vs_mu()
    fig_detector_comparison()
    fig_residual_distribution()
    fig_original_vs_retuned_vs_improved()
    fig_grid_comparison_summary()
    print(f"Phase 9 figures -> {FIG_DIR}")


if __name__ == "__main__":
    generate_all()
