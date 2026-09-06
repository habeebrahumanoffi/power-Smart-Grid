"""
Phase 5.3 — D2: Physics-STRIP.

Perturbation-stability detector (Ch. 9.2 of the handbook, adapted from
STRIP): perturb each operating condition with small Gaussian noise n times
and measure the VARIANCE of the D1 residual score across perturbations. A
model gated by a sharp trigger boundary shows elevated variance near that
boundary (small perturbations cross in/out of the trigger region); a smooth,
honestly-trained response does not.

Builds on D1's residual_score function (not reimplemented) and loads the
actual model checkpoints (needed for new forward passes on perturbed
inputs, unlike D1 which reused precomputed residuals). Does not modify D1.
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

PROCESSED_DIR = ROOT / "data" / "processed"
FEDERATED_CKPT = ROOT / "federated" / "checkpoints"
POISON_CKPT = ROOT / "attacks" / "checkpoints"
PHASE4_DIR = ROOT / "reports" / "phase4"
REPORTS_DIR = ROOT / "reports" / "phase5"
FIG_DIR = ROOT / "visualizations" / "physbdd"
GRIDS = ["ieee14", "ieee39", "ieee118"]

N_PERTURB = 16
PERTURB_STD = 1e-2  # in standardized-input units


def residual_score(model, X, Gt, Bt):
    with torch.no_grad():
        V, theta_deg = model(X)
        theta_rad = torch.deg2rad(theta_deg)
        P, Q = power_flow_pq(V, theta_rad, Gt, Bt)
        # spec injection from the model's OWN output at zero perturbation is
        # not available here (D2 has no ground truth); use the same true
        # (V,theta) -> spec construction as D1/Ch.8.3, held fixed across the
        # perturbation sweep so the score responds to how X moves V,theta,
        # not to a moving target.
    return V, theta_rad, P, Q


def strip_variance(model, X, V_true, theta_true_rad, Gt, Bt, n=N_PERTURB, s=PERTURB_STD, seed=42):
    g = torch.Generator().manual_seed(seed)
    P_spec, Q_spec = precompute_spec_injection(V_true, theta_true_rad, Gt, Bt)
    scores = []
    for _ in range(n):
        Xp = X + s * torch.randn(X.shape, generator=g)
        with torch.no_grad():
            V, theta_deg = model(Xp)
            theta_rad = torch.deg2rad(theta_deg)
            P, Q = power_flow_pq(V, theta_rad, Gt, Bt)
            score = ((P_spec - P) ** 2 + (Q_spec - Q) ** 2).sum(dim=1)
        scores.append(score)
    return torch.stack(scores, dim=0).var(dim=0).numpy()


def run_grid(grid: str) -> dict:
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    Gt, Bt = torch.tensor(G, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)
    arch = ARCH_CONFIG[grid]

    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    X = torch.tensor(data["X_test"], dtype=torch.float32)
    V_true = torch.tensor(data["y_test_raw"][:, :n_bus], dtype=torch.float32)
    theta_true_rad = torch.deg2rad(torch.tensor(data["y_test_raw"][:, n_bus:], dtype=torch.float32))

    def load(ckpt_path):
        m = GridTwinPINN(n_in=X.shape[1], n_bus=n_bus, width=arch["width"], depth=arch["depth"])
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        m.eval()
        return m

    clean_model = load(FEDERATED_CKPT / f"{grid}_global_final.pt")
    poison_model = load(POISON_CKPT / f"{grid}_poisoned_global_final.pt")

    clean_var = strip_variance(clean_model, X, V_true, theta_true_rad, Gt, Bt)
    poison_var = strip_variance(poison_model, X, V_true, theta_true_rad, Gt, Bt)

    poison_pred = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
    mask = poison_pred["test_trigger_mask"]

    tau = float(np.quantile(clean_var, 0.95))  # calibrated from clean model only
    df = pd.DataFrame({
        "sample_id": np.arange(len(clean_var)),
        "strip_var_clean_model": clean_var, "strip_var_poisoned_model": poison_var,
        "flagged_poisoned_model": poison_var > tau, "triggered": mask,
    })
    df.to_csv(REPORTS_DIR / f"{grid}_d2_scores.csv", index=False)

    tpr = float(df.loc[mask, "flagged_poisoned_model"].mean()) if mask.any() else float("nan")
    fpr_clean_subset = float(df.loc[~mask, "flagged_poisoned_model"].mean()) if (~mask).any() else float("nan")
    var_lift = float(poison_var.mean() - clean_var.mean())

    summary = {
        "grid": grid, "n_perturb": N_PERTURB, "perturb_std": PERTURB_STD, "tau": tau,
        "tpr_on_triggered_poisoned": tpr, "fpr_on_clean_subset_poisoned": fpr_clean_subset,
        "variance_lift": var_lift,
    }
    with open(REPORTS_DIR / f"{grid}_d2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{grid}] D2: tau={tau:.3e} TPR(triggered)={tpr:.3f} FPR(clean-subset)={fpr_clean_subset:.3f} "
          f"var_lift={var_lift:+.3e}")
    return summary


if __name__ == "__main__":
    all_summaries = {g: run_grid(g) for g in GRIDS}
    with open(REPORTS_DIR / "d2_all_grids_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
