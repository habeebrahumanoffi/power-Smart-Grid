"""Publication-quality figures for the trained PINN: loss curves, physics
residual heatmap, and actual-vs-predicted state plots."""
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
OUT_DIR = ROOT / "visualizations" / "prediction"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})
ACCENT = "#2E4F8A"
SIGNAL = "#B0670C"


def plot_training_curves(grid: str):
    with open(PINN_DIR / f"{grid}_pinn_history.json") as f:
        history = [h for h in json.load(f) if h["phase"] == "adam"]
    epochs = [h["epoch"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, key, title in zip(
        axes, ["total", "data", "phys"], ["Total Loss", "Data Loss", "Physics Loss"]
    ):
        ax.plot(epochs, [h[f"train_{key}"] for h in history], label="train", color=ACCENT, lw=1.3)
        ax.plot(epochs, [h[f"val_{key}"] for h in history], label="val", color=SIGNAL, lw=1.3)
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"PINN training curves — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"training_curves_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_physics_residual_heatmap(grid: str):
    preds = np.load(PINN_DIR / f"{grid}_pinn_predictions.npz")
    r_p, r_q = preds["r_p"], preds["r_q"]
    score = r_p ** 2 + r_q ** 2  # (n_test, n_bus)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [3, 1]})
    im = axes[0].imshow(score[:150].T, aspect="auto", cmap="inferno")
    axes[0].set_xlabel("test sample")
    axes[0].set_ylabel("bus index")
    axes[0].set_title(f"Per-bus physics residual — {grid.upper()} (first 150 test samples)")
    fig.colorbar(im, ax=axes[0], label="$r_P^2+r_Q^2$ (p.u.)")

    per_bus_mean = score.mean(axis=0)
    axes[1].barh(np.arange(len(per_bus_mean)), per_bus_mean, color=ACCENT, height=1.0)
    axes[1].set_xlabel("mean residual")
    axes[1].set_title("mean per bus")
    axes[1].set_ylim(-0.5, len(per_bus_mean) - 0.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"physics_residual_heatmap_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def plot_state_predictions(grid: str):
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    preds = np.load(PINN_DIR / f"{grid}_pinn_predictions.npz")
    y_true, y_pred = preds["y_true"], preds["y_pred"]
    vm_true, va_true = y_true[:, :n_bus], y_true[:, n_bus:]
    vm_pred, va_pred = y_pred[:, :n_bus], y_pred[:, n_bus:]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, t, p, label, color in zip(
        axes, [vm_true, va_true], [vm_pred, va_pred],
        ["Voltage magnitude (p.u.)", "Voltage angle (deg)"], [ACCENT, SIGNAL],
    ):
        t_flat, p_flat = t.ravel(), p.ravel()
        ax.scatter(t_flat, p_flat, s=4, alpha=0.25, color=color, edgecolors="none")
        lo, hi = t_flat.min(), t_flat.max()
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.6)
        ax.set_xlabel("actual")
        ax.set_ylabel("predicted")
        ax.set_title(label)
    fig.suptitle(f"PINN: actual vs. predicted state — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"pinn_state_prediction_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def generate_all(grid: str):
    plot_training_curves(grid)
    plot_physics_residual_heatmap(grid)
    plot_state_predictions(grid)
    print(f"[{grid}] PINN figures -> {OUT_DIR}")


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        generate_all(grid)
