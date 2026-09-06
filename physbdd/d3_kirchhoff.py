"""
Phase 5.4 — D3: Kirchhoff-Balance + Gradient Correlation.

(a) Bus-level KCL violation: per-bus r_P^2+r_Q^2 (not just D1's network-wide
    aggregate) -- localizes WHERE inconsistency concentrates. Reuses the
    per-bus r_p/r_q already saved by Phase 4 (same quantity D1 sums).
(b) Gradient correlation: |d(score)/d(x_i)| per input dimension, averaged
    over triggered samples -- an input-attribution profile a defender could
    compute without knowing the true trigger. Its correlation with the TRUE
    trigger corridor is then measured, but only as an evaluation metric
    (`attacks/threat_model.md` read here for scoring only, not fed to the
    detector's own computation).
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402  (evaluation-only: true corridor for scoring)

PROCESSED_DIR = ROOT / "data" / "processed"
POISON_CKPT = ROOT / "attacks" / "checkpoints"
PHASE4_DIR = ROOT / "reports" / "phase4"
REPORTS_DIR = ROOT / "reports" / "phase5"
FIG_DIR = ROOT / "visualizations" / "physbdd"
GRIDS = ["ieee14", "ieee39", "ieee118"]


def bus_level_violation(grid: str) -> pd.DataFrame:
    poison = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
    r_p, r_q = poison["r_p"], poison["r_q"]
    mask = poison["test_trigger_mask"]
    per_bus = (r_p ** 2 + r_q ** 2)  # (n_test, n_bus)
    return pd.DataFrame({
        "bus": np.arange(per_bus.shape[1]),
        "mean_violation_triggered": per_bus[mask].mean(axis=0) if mask.any() else np.full(per_bus.shape[1], np.nan),
        "mean_violation_clean_subset": per_bus[~mask].mean(axis=0),
    })


def gradient_attribution(grid: str, use_ground_truth: bool = False) -> np.ndarray:
    """|d(residual score)/d(x)| per input dim, averaged over a sample set.

    Ground-truth-free by default: the sample set is D1's OWN flagged
    (residual > tau) poisoned-model predictions (`{grid}_d1_scores.csv`,
    `flagged_poisoned_model`), never the true `test_trigger_mask` -- D3 must
    not need to already know which samples are triggered to localize the
    trigger. `use_ground_truth=True` recomputes it against the true trigger
    mask instead, kept ONLY as an evaluation reference to see how much
    localization quality is lost by not cheating (see D3_Report.md).
    """
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    Gt, Bt = torch.tensor(G, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)
    arch = ARCH_CONFIG[grid]

    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    X = torch.tensor(data["X_test"], dtype=torch.float32, requires_grad=True)
    V_true = torch.tensor(data["y_test_raw"][:, :n_bus], dtype=torch.float32)
    theta_true_rad = torch.deg2rad(torch.tensor(data["y_test_raw"][:, n_bus:], dtype=torch.float32))
    P_spec, Q_spec = precompute_spec_injection(V_true, theta_true_rad, Gt, Bt)

    model = GridTwinPINN(n_in=X.shape[1], n_bus=n_bus, width=arch["width"], depth=arch["depth"])
    model.load_state_dict(torch.load(POISON_CKPT / f"{grid}_poisoned_global_final.pt", map_location="cpu"))
    model.eval()

    V, theta_deg = model(X)
    theta_rad = torch.deg2rad(theta_deg)
    P, Q = power_flow_pq(V, theta_rad, Gt, Bt)
    score = ((P_spec - P) ** 2 + (Q_spec - Q) ** 2).sum(dim=1)

    if use_ground_truth:
        poison = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
        mask = torch.tensor(poison["test_trigger_mask"])
    else:
        d1 = pd.read_csv(REPORTS_DIR / f"{grid}_d1_scores.csv")
        mask = torch.tensor(d1["flagged_poisoned_model"].to_numpy())
    if not mask.any():
        return np.zeros(X.shape[1])
    grads = torch.autograd.grad(score[mask].sum(), X)[0]
    return grads[mask].abs().mean(dim=0).detach().numpy()


def run_grid(grid: str) -> dict:
    bus_df = bus_level_violation(grid)
    bus_df.to_csv(REPORTS_DIR / f"{grid}_d3_bus_violation.csv", index=False)

    # ground-truth-free: sample set = D1's own flagged predictions
    attribution = gradient_attribution(grid, use_ground_truth=False)
    # evaluation reference only: what if D3 had cheated and used the true mask
    attribution_gt = gradient_attribution(grid, use_ground_truth=True)
    n_load = len(attribution) // 2
    p_attribution = attribution[:n_load]
    p_attribution_gt = attribution_gt[:n_load]

    cfg = AttackConfig(grid=grid)  # evaluation-only
    c0, c1 = cfg.trigger.corridor
    true_corridor_mask = np.zeros(n_load, dtype=bool)
    true_corridor_mask[c0:c1] = True

    grad_df = pd.DataFrame({"load_dim": np.arange(n_load), "mean_abs_gradient": p_attribution,
                             "mean_abs_gradient_gt_reference": p_attribution_gt,
                             "true_corridor": true_corridor_mask})
    grad_df.to_csv(REPORTS_DIR / f"{grid}_d3_gradient_attribution.csv", index=False)

    def score_localization(attr):
        corr = float(np.corrcoef(attr, true_corridor_mask.astype(float))[0, 1])
        top_k = true_corridor_mask.sum()
        top_dims = np.argsort(attr)[::-1][:top_k]
        iou = float(len(set(top_dims) & set(np.where(true_corridor_mask)[0])) /
                     len(set(top_dims) | set(np.where(true_corridor_mask)[0])))
        return corr, iou

    corr, localization_iou = score_localization(p_attribution)
    corr_gt, iou_gt = score_localization(p_attribution_gt)

    worst_bus = int(bus_df.mean_violation_triggered.idxmax()) if bus_df.mean_violation_triggered.notna().any() else None
    summary = {
        "grid": grid,
        "gradient_corridor_correlation": corr, "top_k_localization_iou": localization_iou,
        "gradient_corridor_correlation_gt_reference": corr_gt, "top_k_localization_iou_gt_reference": iou_gt,
        "worst_violated_bus_triggered": worst_bus,
        "n_load_dims": n_load, "true_corridor": [int(c0), int(c1)],
    }
    with open(REPORTS_DIR / f"{grid}_d3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{grid}] D3 (ground-truth-free): correlation={corr:+.3f} IoU={localization_iou:.3f} | "
          f"(gt-reference): correlation={corr_gt:+.3f} IoU={iou_gt:.3f} | "
          f"worst violated bus (triggered)={worst_bus}")
    return summary


if __name__ == "__main__":
    all_summaries = {g: run_grid(g) for g in GRIDS}
    with open(REPORTS_DIR / "d3_all_grids_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
