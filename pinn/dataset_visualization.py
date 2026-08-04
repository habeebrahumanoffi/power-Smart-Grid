"""Phase 2 dataset-analysis figures: load/voltage distributions, correlation
matrix, operating-condition spread -- generated before any model is trained,
purely characterizing the data itself."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "visualizations" / "dataset_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})
ACCENT = "#2E4F8A"
SIGNAL = "#B0670C"


def plot_load_distribution(grid: str):
    df = pd.read_csv(PROCESSED_DIR / grid / "operating_conditions_clean.csv")
    p_cols = sorted([c for c in df.columns if c.startswith("p_load_")], key=lambda s: int(s.split("_")[-1]))
    q_cols = sorted([c for c in df.columns if c.startswith("q_load_")], key=lambda s: int(s.split("_")[-1]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(df[p_cols].to_numpy().ravel(), bins=60, color=ACCENT, alpha=0.85)
    axes[0].set_xlabel("active load per bus (MW)")
    axes[0].set_title("Active load distribution")
    axes[1].hist(df[q_cols].to_numpy().ravel(), bins=60, color=SIGNAL, alpha=0.85)
    axes[1].set_xlabel("reactive load per bus (MVAr)")
    axes[1].set_title("Reactive load distribution")
    fig.suptitle(f"Load distribution across sampled operating conditions — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"load_distribution_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_voltage_distribution(grid: str):
    df = pd.read_csv(PROCESSED_DIR / grid / "operating_conditions_clean.csv")
    vm_cols = sorted([c for c in df.columns if c.startswith("vm_")], key=lambda s: int(s.split("_")[-1]))
    va_cols = sorted([c for c in df.columns if c.startswith("va_")], key=lambda s: int(s.split("_")[-1]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(df[vm_cols].to_numpy().ravel(), bins=60, color=ACCENT, alpha=0.85)
    axes[0].set_xlabel("voltage magnitude (p.u.)")
    axes[0].set_title("Voltage magnitude distribution")
    axes[1].hist(df[va_cols].to_numpy().ravel(), bins=60, color=SIGNAL, alpha=0.85)
    axes[1].set_xlabel("voltage angle (deg)")
    axes[1].set_title("Voltage angle distribution")
    fig.suptitle(f"Converged-state distribution — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"voltage_distribution_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_correlation_matrix(grid: str, max_dim: int = 40):
    df = pd.read_csv(PROCESSED_DIR / grid / "operating_conditions_clean.csv")
    p_cols = sorted([c for c in df.columns if c.startswith("p_load_")], key=lambda s: int(s.split("_")[-1]))
    vm_cols = sorted([c for c in df.columns if c.startswith("vm_")], key=lambda s: int(s.split("_")[-1]))
    cols = (p_cols + vm_cols)
    if len(cols) > max_dim:
        step = len(cols) // max_dim
        cols = cols[::step][:max_dim]
    corr = df[cols].corr().to_numpy()

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title(f"Load / voltage correlation matrix — {grid.upper()}\n(subsampled to {len(cols)} vars)")
    fig.colorbar(im, ax=ax, label="Pearson r")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"correlation_matrix_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_oc_spread(grid: str):
    df = pd.read_csv(PROCESSED_DIR / grid / "operating_conditions_clean.csv")
    p_cols = sorted([c for c in df.columns if c.startswith("p_load_")], key=lambda s: int(s.split("_")[-1]))
    total_p = df[p_cols].sum(axis=1)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(total_p, bins=60, color=ACCENT, alpha=0.85)
    ax.axvline(total_p.mean(), color=SIGNAL, ls="--", lw=1.5, label=f"mean = {total_p.mean():.1f} MW")
    ax.set_xlabel("total system load (MW)")
    ax.set_title(f"Operating-condition spread — {grid.upper()}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"operating_condition_spread_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def generate_all(grid: str):
    plot_load_distribution(grid)
    plot_voltage_distribution(grid)
    plot_correlation_matrix(grid)
    plot_oc_spread(grid)
    print(f"[{grid}] dataset-analysis figures -> {OUT_DIR}")


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        generate_all(grid)
