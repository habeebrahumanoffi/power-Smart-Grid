"""Scale-Aware PhysBDD — required figures."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import basic_attack_features, GRIDS  # noqa: E402

OUT_DIR = ROOT / "experiments" / "scale_aware_physbdd"
FIG_DIR = ROOT / "visualizations" / "scale_aware_physbdd"
FIG_DIR.mkdir(parents=True, exist_ok=True)
COLORS = {"ieee14": "#1B7A4A", "ieee39": "#B0670C", "ieee118": "#2E4F8A"}


def fig_auroc_prauc_comparison():
    df = pd.read_csv(OUT_DIR / "results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    variants = df.variant.unique()
    x = np.arange(len(variants)); width = 0.25
    for i, g in enumerate(GRIDS):
        sub = df[df.grid == g].set_index("variant").reindex(variants)
        axes[0].bar(x + i * width, sub.basic_auroc, width, label=g.upper(), color=COLORS[g])
    axes[0].set_xticks(x + width); axes[0].set_xticklabels(variants, rotation=30, ha="right", fontsize=7)
    axes[0].set_ylabel("Basic-attack AUROC"); axes[0].legend(fontsize=8)
    axes[0].set_title("Fig 1 — AUROC across candidates")
    for i, g in enumerate(GRIDS):
        sub = df[df.grid == g].set_index("variant").reindex(variants)
        axes[1].bar(x + i * width, sub.basic_prauc, width, label=g.upper(), color=COLORS[g])
    axes[1].set_xticks(x + width); axes[1].set_xticklabels(variants, rotation=30, ha="right", fontsize=7)
    axes[1].set_ylabel("Basic-attack PR-AUC"); axes[1].legend(fontsize=8)
    axes[1].set_title("Fig 2 — PR-AUC across candidates")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "auroc_prauc_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_tpr_f1_comparison():
    df = pd.read_csv(OUT_DIR / "results.csv")
    variants = df.variant.unique()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(variants)); width = 0.25
    for i, g in enumerate(GRIDS):
        sub = df[df.grid == g].set_index("variant").reindex(variants)
        axes[0].bar(x + i * width, sub.basic_tpr, width, label=g.upper(), color=COLORS[g])
        axes[1].bar(x + i * width, sub.basic_f1, width, label=g.upper(), color=COLORS[g])
    for ax, title, ylab in [(axes[0], "Fig 3 — TPR (at 5% target-FPR tau)", "TPR"),
                              (axes[1], "Fig 4 — F1", "F1")]:
        ax.set_xticks(x + width); ax.set_xticklabels(variants, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(ylab); ax.set_title(title); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tpr_f1_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_n1_fpr_comparison():
    df = pd.read_csv(OUT_DIR / "results.csv")
    variants = df.variant.unique()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(variants)); width = 0.25
    for i, g in enumerate(GRIDS):
        sub = df[df.grid == g].set_index("variant").reindex(variants)
        ax.bar(x + i * width, sub.n1_top10_fpr, width, label=g.upper(), color=COLORS[g])
    ax.set_xticks(x + width); ax.set_xticklabels(variants, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("N-1 / top-10%-load FPR"); ax.legend(fontsize=8)
    ax.set_title("Fig 5 — N-1 false-positive rate across candidates (lower is better)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "n1_fpr_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_residual_mass_distribution():
    # reuses Phase 9's already-established top-5-bus mass fraction finding, cited not recomputed
    findings = json.load(open(ROOT / "reports" / "phase9" / "structural_findings.json"))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    fracs = [findings[g]["top5_bus_mass_fraction_mu0"] for g in GRIDS]
    ax.bar([g.upper() for g in GRIDS], fracs, color=[COLORS[g] for g in GRIDS])
    ax.set_ylabel("Top-5-bus residual mass fraction"); ax.set_ylim(0, 1)
    ax.set_title("Fig 6 — Residual-mass concentration by grid (Phase 9, reused)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "residual_mass_distribution.png", bbox_inches="tight")
    plt.close(fig)


def fig_residual_entropy_by_label():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, g in enumerate(GRIDS):
        f = basic_attack_features(g)
        mask = f["labels"].astype(bool)
        axes[i].hist(f["entropy"][~mask], bins=25, alpha=0.6, label="clean", color="#1B7A4A", density=True)
        axes[i].hist(f["entropy"][mask], bins=25, alpha=0.6, label="triggered", color="#B0670C", density=True)
        axes[i].set_title(f"{g.upper()} — normalized residual entropy"); axes[i].legend(fontsize=8)
    fig.suptitle("Fig 7 — residual concentration/distribution by trigger label (H2 test)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "residual_entropy_by_label.png", bbox_inches="tight")
    plt.close(fig)


def fig_grid_comparison_summary():
    df = pd.read_csv(OUT_DIR / "results.csv")
    baseline = df[df.variant == "A_baseline_v1"].set_index("grid")
    combined = df[df.variant == "F_combined"].set_index("grid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(GRIDS)); width = 0.35
    ax.bar(x, baseline.reindex(GRIDS).basic_auroc, width, label="A_baseline_v1", color="#888888")
    ax.bar(x + width, combined.reindex(GRIDS).basic_auroc, width, label="F_combined", color="#2E4F8A")
    ax.set_xticks(x + width / 2); ax.set_xticklabels([g.upper() for g in GRIDS])
    ax.set_ylabel("Basic-attack AUROC"); ax.legend()
    ax.set_title("Fig 8 — IEEE14/39/118: baseline vs. combined candidate")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "grid_comparison_summary.png", bbox_inches="tight")
    plt.close(fig)


def generate_all():
    fig_auroc_prauc_comparison()
    fig_tpr_f1_comparison()
    fig_n1_fpr_comparison()
    fig_residual_mass_distribution()
    fig_residual_entropy_by_label()
    fig_grid_comparison_summary()
    print(f"Scale-aware figures -> {FIG_DIR}")


if __name__ == "__main__":
    generate_all()
