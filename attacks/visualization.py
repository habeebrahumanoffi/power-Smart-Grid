"""Phase 4 publication-quality figures: the 7 required views of the attack,
clean vs. poisoned, per grid."""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as CENTRALIZED_CONFIG  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from federated.clients.dataset_partition import build_client_datasets  # noqa: E402
from federated.training.federated_trainer import FED_CONFIG  # noqa: E402

FEDERATED_DIR = ROOT / "reports" / "federated"
PHASE4_DIR = ROOT / "reports" / "phase4"
CLEAN_CKPT_DIR = ROOT / "federated" / "checkpoints"
POISON_CKPT_DIR = ROOT / "attacks" / "checkpoints"
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "visualizations" / "attack"
FIG_PAPER = ROOT / "visualizations" / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_PAPER.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
})
CLEAN_COLOR, POISON_COLOR = "#2E4F8A", "#B0670C"
GRIDS = ["ieee14", "ieee39", "ieee118"]


# ---------------------------------------------------------------------- #
# Figure 1: training loss, clean vs. poisoned
# ---------------------------------------------------------------------- #
def fig1_training_loss(grid: str):
    with open(FEDERATED_DIR / f"{grid}_federated_history.json") as f:
        clean_hist = json.load(f)
    with open(PHASE4_DIR / f"{grid}_attack_history.json") as f:
        poison_hist = json.load(f)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([h["round"] for h in clean_hist], [h["global_val_total"] for h in clean_hist],
            color=CLEAN_COLOR, lw=1.5, label="Clean federated")
    ax.plot([h["round"] for h in poison_hist], [h["global_val_total"] for h in poison_hist],
            color=POISON_COLOR, lw=1.5, label="Poisoned federated")
    ax.set_yscale("log")
    ax.set_xlabel("communication round")
    ax.set_ylabel("global validation loss")
    ax.set_title(f"Fig 1 — Training loss, clean vs. poisoned — {grid.upper()}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"fig1_training_loss_{grid}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# Figure 2: global accuracy (R2) across rounds, clean vs poisoned
# ---------------------------------------------------------------------- #
def _r2_at_checkpoints(grid: str, ckpt_dir: Path, tag_fn) -> pd.DataFrame:
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    arch_cfg = CENTRALIZED_CONFIG[grid]
    _, shared = build_client_datasets(grid, FED_CONFIG[grid]["n_clients"], seed=42)
    n_in = shared["X_val"].shape[1]
    model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=arch_cfg["width"], depth=arch_cfg["depth"])

    rounds = FED_CONFIG[grid]["rounds"]
    checkpoint_rounds = list(range(0, rounds, 10)) + [rounds]
    rows = []
    for r in checkpoint_rounds:
        path = ckpt_dir / f"{grid}_{tag_fn(r, rounds)}.pt"
        if not path.exists():
            continue
        model.load_state_dict(torch.load(path, map_location="cpu"))
        V_pred, theta_pred = predict(model, shared["X_test"], device="cpu")
        n_bus_ = n_bus
        report, _, _, _ = full_report(V_pred, theta_pred, shared["y_test_raw"][:, :n_bus_],
                                       shared["y_test_raw"][:, n_bus_:], G, B, device="cpu")
        rows.append({"round": r, "R2": report["overall"]["R2"], "MAE": report["overall"]["MAE"]})
    return pd.DataFrame(rows)


def fig2_global_accuracy(grid: str):
    clean_df = _r2_at_checkpoints(grid, CLEAN_CKPT_DIR, lambda r, R: "global_final" if r == R else f"global_round{r:03d}")
    poison_df = _r2_at_checkpoints(grid, POISON_CKPT_DIR, lambda r, R: "poisoned_global_final" if r == R else f"poisoned_round{r:03d}")
    clean_df.to_csv(PHASE4_DIR / f"{grid}_global_accuracy_clean.csv", index=False)
    poison_df.to_csv(PHASE4_DIR / f"{grid}_global_accuracy_poisoned.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(clean_df["round"], clean_df["R2"], "o-", color=CLEAN_COLOR, label="Clean federated")
    ax.plot(poison_df["round"], poison_df["R2"], "o-", color=POISON_COLOR, label="Poisoned federated")
    ax.set_xlabel("communication round")
    ax.set_ylabel("test R²")
    ax.set_title(f"Fig 2 — Global accuracy across rounds — {grid.upper()}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"fig2_global_accuracy_{grid}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# Figure 3: physics residual before vs after
# ---------------------------------------------------------------------- #
def fig3_physics_residual(grid: str):
    before = pd.read_csv(PHASE4_DIR / f"{grid}_physics_residual_before.csv")
    after = pd.read_csv(PHASE4_DIR / f"{grid}_physics_residual_after.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, subset_name, m in zip(axes, ["Clean subset", "Triggered subset"], [False, True]):
        b = before[before.triggered == m]["physics_residual"]
        a = after[after.triggered == m]["physics_residual"]
        ax.hist(np.log10(b + 1e-9), bins=30, alpha=0.55, label="Before (clean model)", color=CLEAN_COLOR, density=True)
        ax.hist(np.log10(a + 1e-9), bins=30, alpha=0.55, label="After (poisoned model)", color=POISON_COLOR, density=True)
        ax.set_xlabel("log10(physics residual)")
        ax.set_title(subset_name)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Fig 3 — Physics residual before vs. after attack — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"fig3_physics_residual_{grid}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# Figure 4: weight difference across rounds
# ---------------------------------------------------------------------- #
def fig4_weight_difference(grid: str):
    df = pd.read_csv(PHASE4_DIR / f"{grid}_weight_difference.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["round"], df["l2_weight_difference"], "o-", color=POISON_COLOR, lw=1.6)
    ax.set_xlabel("communication round")
    ax.set_ylabel("||W_clean - W_poisoned||_2")
    ax.set_title(f"Fig 4 — Weight difference across rounds — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"fig4_weight_difference_{grid}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# Figure 5: prediction error before vs after
# ---------------------------------------------------------------------- #
def fig5_prediction_error(grid: str):
    with open(PHASE4_DIR / f"{grid}_before_after_summary.json") as f:
        s = json.load(f)

    metrics = ["MAE", "RMSE"]
    subsets = ["clean_subset", "triggered_subset"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, subset in zip(axes, subsets):
        b = s["before"][subset] or {}
        a = s["after"][subset] or {}
        x = np.arange(len(metrics))
        width = 0.32
        ax.bar(x - width / 2, [b.get(m, 0) for m in metrics], width, label="Before", color=CLEAN_COLOR)
        ax.bar(x + width / 2, [a.get(m, 0) for m in metrics], width, label="After", color=POISON_COLOR)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_title(subset.replace("_", " ").title())
    axes[0].legend(frameon=False)
    fig.suptitle(f"Fig 5 — Prediction error before vs. after — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"fig5_prediction_error_{grid}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# Figure 6: attack success rate across rounds
# ---------------------------------------------------------------------- #
def fig6_attack_success_rate(grid: str):
    df = pd.read_csv(PHASE4_DIR / f"{grid}_attack_success_rate.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["round"], df["attack_success_rate"], color=POISON_COLOR, lw=1.2, alpha=0.5)
    roll = df["attack_success_rate"].rolling(5, min_periods=1).mean()
    ax.plot(df["round"], roll, color=POISON_COLOR, lw=2.2, label="5-round rolling mean")
    ax.set_xlabel("communication round")
    ax.set_ylabel("attack success rate (validation trigger set)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Fig 6 — Attack success rate across rounds — {grid.upper()}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"fig6_attack_success_rate_{grid}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- #
# Figure 7: client contribution, honest vs malicious
# ---------------------------------------------------------------------- #
def fig7_client_contribution(grid: str):
    df = pd.read_csv(PHASE4_DIR / f"{grid}_client_log.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for cid in sorted(df.client_id.unique()):
        sub = df[df.client_id == cid]
        role = sub.role.iloc[0]
        color = POISON_COLOR if role == "malicious" else "#4C6B8A"
        alpha = 1.0 if role == "malicious" else 0.6
        lw = 2.2 if role == "malicious" else 1.0
        axes[0].plot(sub["round"], sub["local_loss"], color=color, alpha=alpha, lw=lw,
                     label=f"client {cid} ({role})")
        axes[1].plot(sub["round"], sub["weight_norm"], color=color, alpha=alpha, lw=lw,
                     label=f"client {cid} ({role})")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("round")
    axes[0].set_ylabel("local training loss")
    axes[0].set_title("Local loss")
    axes[1].set_xlabel("round")
    axes[1].set_ylabel("uploaded weight norm")
    axes[1].set_title("Uploaded update norm")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle(f"Fig 7 — Client contribution, honest vs. malicious — {grid.upper()}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"fig7_client_contribution_{grid}.png", bbox_inches="tight")
    plt.close(fig)


def generate_all(grid: str):
    fig1_training_loss(grid)
    fig2_global_accuracy(grid)
    fig3_physics_residual(grid)
    fig4_weight_difference(grid)
    fig5_prediction_error(grid)
    fig6_attack_success_rate(grid)
    fig7_client_contribution(grid)
    print(f"[{grid}] all 7 figures -> {OUT_DIR}")


if __name__ == "__main__":
    for grid in GRIDS:
        generate_all(grid)
