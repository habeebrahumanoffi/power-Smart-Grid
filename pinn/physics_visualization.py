"""Phase 2 physics figures: bus-wise voltage error, power-balance error
heatmap, voltage heatmap, physics-residual distribution -- for the trained PINN."""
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
PINN_DIR = ROOT / "reports" / "pinn"
OUT_DIR = ROOT / "visualizations" / "physics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})
ACCENT = "#2E4F8A"


def plot_bus_wise_error(grid: str):
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    preds = np.load(PINN_DIR / f"{grid}_pinn_predictions.npz")
    y_true, y_pred = preds["y_true"], preds["y_pred"]
    vm_err = np.abs(y_true[:, :n_bus] - y_pred[:, :n_bus]).mean(axis=0)
    va_err = np.abs(y_true[:, n_bus:] - y_pred[:, n_bus:]).mean(axis=0)

    fig, axes = plt.subplots(2, 1, figsize=(max(8, n_bus * 0.12), 6), sharex=True)
    axes[0].bar(np.arange(n_bus), vm_err, color=ACCENT)
    axes[0].set_ylabel("mean |Vm error| (p.u.)")
    axes[0].set_title(f"Bus-wise prediction error — {grid.upper()}")
    axes[1].bar(np.arange(n_bus), va_err, color="#B0670C")
    axes[1].set_ylabel("mean |Va error| (deg)")
    axes[1].set_xlabel("bus index")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"bus_wise_error_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_power_balance_heatmap(grid: str):
    preds = np.load(PINN_DIR / f"{grid}_pinn_predictions.npz")
    r_p, r_q = preds["r_p"], preds["r_q"]  # (n_test, n_bus), per-unit
    balance_err = np.sqrt(r_p ** 2 + r_q ** 2)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(balance_err[:200].T, aspect="auto", cmap="magma")
    ax.set_xlabel("test sample")
    ax.set_ylabel("bus index")
    ax.set_title(f"Power balance error |r_P, r_Q| — {grid.upper()} (first 200 test samples)")
    fig.colorbar(im, ax=ax, label="p.u.")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"power_balance_heatmap_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_voltage_heatmap(grid: str):
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    preds = np.load(PINN_DIR / f"{grid}_pinn_predictions.npz")
    vm_true = preds["y_true"][:, :n_bus]
    vm_pred = preds["y_pred"][:, :n_bus]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, data, title in zip(axes, [vm_true, vm_pred], ["Actual", "PINN predicted"]):
        im = ax.imshow(data[:200].T, aspect="auto", cmap="viridis", vmin=vm_true.min(), vmax=vm_true.max())
        ax.set_xlabel("test sample")
        ax.set_title(f"{title} Vm — {grid.upper()}")
    axes[0].set_ylabel("bus index")
    fig.colorbar(im, ax=axes, label="p.u.", fraction=0.025)
    fig.savefig(OUT_DIR / f"voltage_heatmap_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_physics_residual_distribution(grid: str):
    preds = np.load(PINN_DIR / f"{grid}_pinn_predictions.npz")
    per_sample = preds["physics_residual_per_sample"]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(np.log10(per_sample + 1e-12), bins=50, color=ACCENT, alpha=0.85)
    ax.set_xlabel("log10(physics residual), per test sample")
    ax.set_title(f"Physics-residual distribution — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"physics_residual_distribution_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def generate_all(grid: str):
    plot_bus_wise_error(grid)
    plot_power_balance_heatmap(grid)
    plot_voltage_heatmap(grid)
    plot_physics_residual_distribution(grid)
    print(f"[{grid}] physics figures -> {OUT_DIR}")


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        generate_all(grid)
