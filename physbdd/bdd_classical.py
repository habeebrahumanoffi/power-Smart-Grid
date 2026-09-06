"""
Phase 5.1 — Classical Bad Data Detection (Abur & Exposito).

WLS state estimation from simulated noisy measurements + chi-square residual
test. This is the textbook baseline PhysBDD (Ch. 2 of the handbook) is
positioned against: it audits DATA against a TRUSTED model, never the
model's own weights/output -- structurally unable to see a model backdoor.
Reuses `power_flow_pq` from pinn/physics_loss.py; no PINN/federated code
touched.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats as sstats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.physics_loss import power_flow_pq  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports" / "phase5"
FIG_DIR = ROOT / "visualizations" / "physbdd"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

GRIDS = ["ieee14", "ieee39", "ieee118"]
SEED = 42
N_SAMPLES = 100          # subsample of test set per grid (WLS-SE is per-sample iterative)
SIGMA_P = 0.01           # measurement std, p.u. (~1 MW-ish at 100 MVA base)
SIGMA_Q = 0.01
SIGMA_V = 0.002          # p.u.
GROSS_ERROR_STD = 8.0    # multiples of sigma injected as bad data, for validation
BAD_DATA_FRACTION = 0.3  # fraction of validation samples given one gross error
ALPHA = 0.01             # chi-square false-alarm budget


def slack_bus_index(theta_true: np.ndarray) -> int:
    """The slack bus's angle is fixed at 0 for every sample -- find it by std."""
    return int(np.argmin(theta_true.std(axis=0)))


def measurement_function(theta_free, V, slack_idx, n_bus, Gt, Bt):
    """h(x) = [P(V,theta), Q(V,theta), V]. theta_free excludes the slack angle."""
    theta = torch.zeros(n_bus, dtype=torch.float64)
    mask = torch.ones(n_bus, dtype=torch.bool)
    mask[slack_idx] = False
    theta = theta.clone()
    theta[mask] = theta_free
    P, Q = power_flow_pq(V.unsqueeze(0), theta.unsqueeze(0), Gt, Bt)
    return torch.cat([P.squeeze(0), Q.squeeze(0), V])


def wls_se(z, R_inv, slack_idx, n_bus, Gt, Bt, max_iter=15, tol=1e-6):
    """Gauss-Newton WLS state estimation. Returns (theta_full, V, converged, n_iter)."""
    theta_free = torch.zeros(n_bus - 1, dtype=torch.float64, requires_grad=True)
    V = torch.ones(n_bus, dtype=torch.float64, requires_grad=True)
    mask = torch.ones(n_bus, dtype=torch.bool)
    mask[slack_idx] = False

    converged, it = False, 0
    for it in range(1, max_iter + 1):
        def h_fn(tf, v):
            return measurement_function(tf, v, slack_idx, n_bus, Gt, Bt)

        H_theta, H_V = torch.autograd.functional.jacobian(h_fn, (theta_free.detach(), V.detach()))
        H = torch.cat([H_theta, H_V], dim=1)  # (3*n_bus, 2*n_bus-1)
        with torch.no_grad():
            h_x = h_fn(theta_free, V)
            residual = z - h_x
            HT_W = H.T * R_inv.unsqueeze(0)
            gain = HT_W @ H
            rhs = HT_W @ residual
            try:
                dx = torch.linalg.solve(gain + 1e-10 * torch.eye(gain.shape[0], dtype=torch.float64), rhs)
            except RuntimeError:
                break
            theta_free = theta_free + dx[: n_bus - 1]
            V = V + dx[n_bus - 1:]
            if dx.abs().max().item() < tol:
                converged = True
                break

    theta_full = torch.zeros(n_bus, dtype=torch.float64)
    theta_full[mask] = theta_free.detach()
    return theta_full, V.detach(), converged, it


def chi_square_bdd(z, h_x, R_inv, dof, alpha=ALPHA):
    residual = (z - h_x).numpy()
    J = float((residual ** 2 * R_inv.numpy()).sum())          # weighted residual sum of squares
    threshold = float(sstats.chi2.ppf(1 - alpha, dof))
    return J, threshold, J > threshold


def run_grid(grid: str) -> dict:
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    Gt = torch.tensor(G, dtype=torch.float64)
    Bt = torch.tensor(B, dtype=torch.float64)

    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    V_true_all, th_true_all = data["y_test_raw"][:, :n_bus], np.deg2rad(data["y_test_raw"][:, n_bus:])
    slack_idx = slack_bus_index(th_true_all)

    rng = np.random.default_rng(SEED)
    n = min(N_SAMPLES, len(V_true_all))
    idx = rng.choice(len(V_true_all), size=n, replace=False)

    sigmas = np.concatenate([np.full(n_bus, SIGMA_P), np.full(n_bus, SIGMA_Q), np.full(n_bus, SIGMA_V)])
    R_inv = torch.tensor(1.0 / sigmas ** 2, dtype=torch.float64)
    dof = 3 * n_bus - (2 * n_bus - 1)  # measurement redundancy

    rows = []
    t0 = time.time()
    for si, i in enumerate(idx):
        V_true = torch.tensor(V_true_all[i], dtype=torch.float64)
        th_true = torch.tensor(th_true_all[i], dtype=torch.float64)
        P_true, Q_true = power_flow_pq(V_true.unsqueeze(0), th_true.unsqueeze(0), Gt, Bt)
        z_clean = torch.cat([P_true.squeeze(0), Q_true.squeeze(0), V_true])
        noise = torch.tensor(rng.normal(0, sigmas), dtype=torch.float64)
        z = z_clean + noise

        is_bad = si < int(n * BAD_DATA_FRACTION)
        if is_bad:
            bad_meas_idx = rng.integers(0, 3 * n_bus)
            z[bad_meas_idx] += GROSS_ERROR_STD * sigmas[bad_meas_idx]

        theta_est, V_est, converged, n_iter = wls_se(z, R_inv, slack_idx, n_bus, Gt, Bt)
        with torch.no_grad():
            h_x = measurement_function(theta_est[torch.arange(n_bus) != slack_idx], V_est, slack_idx, n_bus, Gt, Bt)
        J, threshold, flagged = chi_square_bdd(z, h_x, R_inv, dof)

        se_error = float(((V_est - V_true) ** 2).mean().sqrt().item())
        rows.append({
            "sample_id": int(i), "is_bad_data": is_bad, "converged": converged, "n_iter": n_iter,
            "chi2_statistic": J, "chi2_threshold": threshold, "flagged": flagged,
            "state_rmse_vm": se_error,
        })
    elapsed = time.time() - t0

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / f"{grid}_bdd_results.csv", index=False)

    tp = int(((df.is_bad_data) & (df.flagged)).sum())
    fn = int(((df.is_bad_data) & (~df.flagged)).sum())
    fp = int(((~df.is_bad_data) & (df.flagged)).sum())
    tn = int(((~df.is_bad_data) & (~df.flagged)).sum())
    detection_rate = tp / max(tp + fn, 1)
    false_alarm_rate = fp / max(fp + tn, 1)

    summary = {
        "grid": grid, "n_samples": n, "n_bad_data_injected": int(df.is_bad_data.sum()),
        "dof": dof, "alpha": ALPHA, "convergence_rate": float(df.converged.mean()),
        "detection_rate": detection_rate, "false_alarm_rate": false_alarm_rate,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "mean_state_rmse_vm": float(df.state_rmse_vm.mean()), "elapsed_s": elapsed,
    }
    with open(REPORTS_DIR / f"{grid}_bdd_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{grid}] Classical BDD: detection_rate={detection_rate:.3f} false_alarm_rate={false_alarm_rate:.3f} "
          f"convergence={summary['convergence_rate']:.3f} state_rmse={summary['mean_state_rmse_vm']:.5f} "
          f"({elapsed:.1f}s, n={n})")
    return summary


if __name__ == "__main__":
    all_summaries = {g: run_grid(g) for g in GRIDS}
    with open(REPORTS_DIR / "bdd_all_grids_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
