"""Phase 7 — the 9 required figures per grid."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
REPORTS_DIR = ROOT / "reports" / "phase7"
FIG_DIR = ROOT / "visualizations" / "adaptive"
FIG_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]
MU_COLOR = plt.get_cmap("viridis")


def _load(grid):
    return pd.read_csv(REPORTS_DIR / f"{grid}_mu_sweep_summary.csv")


def fig_vs_mu(grid: str):
    df = _load(grid)
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    specs = [("peak_asr", "Peak ASR"), ("physics_residual", "Physics residual"),
             ("roc_auc", "PhysBDD AUROC"), ("PFIS_mean", "Mean PFIS"), ("MAE", "Prediction MAE")]
    for ax, (col, title) in zip(axes, specs):
        ax.plot(df.mu, df[col], "o-", color="#B0670C")
        ax.set_xscale("symlog", linthresh=1e-3)
        ax.set_xlabel("mu")
        ax.set_title(title)
    fig.suptitle(f"Fig 1-5 — metrics vs. mu — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"vs_mu_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def fig_asr_vs_residual(grid: str):
    df = _load(grid)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sc = ax.scatter(df.physics_residual, df.peak_asr, c=np.log10(df.mu.replace(0, 1e-4)),
                     cmap=MU_COLOR, s=100, edgecolors="k")
    for _, row in df.iterrows():
        ax.annotate(f"mu={row.mu}", (row.physics_residual, row.peak_asr), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("physics residual (final)")
    ax.set_ylabel("peak ASR")
    fig.colorbar(sc, label="log10(mu)")
    ax.set_title(f"Fig 6 — ASR vs. physics residual — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"asr_vs_residual_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def fig_roundwise(grid: str, mus: list):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for i, mu in enumerate(mus):
        with open(REPORTS_DIR / f"{grid}_mu_{mu}_history.json") as f:
            hist = json.load(f)
        rounds = [h["round"] for h in hist]
        color = MU_COLOR(i / max(len(mus) - 1, 1))
        axes[0].plot(rounds, [h["attack_success_rate"] for h in hist], color=color, lw=1.3, label=f"mu={mu}")
        axes[1].plot(rounds, [h["global_val_phys"] for h in hist], color=color, lw=1.3, label=f"mu={mu}")
    axes[0].set_xlabel("round"); axes[0].set_ylabel("attack success rate"); axes[0].set_title("Round-wise ASR")
    axes[1].set_xlabel("round"); axes[1].set_ylabel("global val physics loss"); axes[1].set_yscale("log")
    axes[1].set_title("Round-wise physics residual")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Fig 7-8 — round-wise trajectories — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"roundwise_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def fig_clean_vs_baseline_vs_adaptive(grid: str, best_mu: float):
    with open(ROOT / "reports" / "federated" / f"{grid}_federated_metrics.json") as f:
        clean = json.load(f)
    with open(ROOT / "reports" / "phase4" / f"{grid}_attack_metrics.json") as f:
        baseline = json.load(f)
    df = _load(grid)
    adaptive = df[df.mu == best_mu].iloc[0]

    metrics = ["R2", "physics_residual"]
    clean_vals = [clean["overall"]["R2"], clean["physics_residual"]["residual_mean"]]
    baseline_vals = [baseline["overall"]["R2"], baseline["physics_residual"]["residual_mean"]]
    adaptive_vals = [adaptive.R2, adaptive.physics_residual]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = np.arange(3)
    labels = ["Clean\n(Phase 3)", "Baseline attack\n(Phase 4)", f"Adaptive attack\n(mu={best_mu})"]
    for ax, i, title in zip(axes, range(2), metrics):
        vals = [clean_vals[i], baseline_vals[i], adaptive_vals[i]]
        ax.bar(x, vals, color=["#1B7A4A", "#B0670C", "#2E4F8A"])
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title)
    fig.suptitle(f"Fig 9 — clean vs. baseline vs. adaptive attack — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"clean_vs_baseline_vs_adaptive_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def generate_all(grid: str, mus: list, best_mu: float):
    fig_vs_mu(grid)
    fig_asr_vs_residual(grid)
    fig_roundwise(grid, mus)
    fig_clean_vs_baseline_vs_adaptive(grid, best_mu)
    print(f"[{grid}] 9 figures -> {FIG_DIR}")


if __name__ == "__main__":
    from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP
    for g in GRIDS:
        if (REPORTS_DIR / f"{g}_mu_sweep_summary.csv").exists():
            generate_all(g, DEFAULT_MU_SWEEP, DEFAULT_MU_SWEEP[-1])
