"""Evaluation helpers for a trained PINN: regression metrics + physics residual."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import regression_report  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402


@torch.no_grad()
def predict(model, X: np.ndarray, device="cpu"):
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    V, theta_deg = model(Xt)
    return V.cpu().numpy(), theta_deg.cpu().numpy()


@torch.no_grad()
def physics_residual_stats(V_pred, theta_deg_pred, V_true, theta_deg_true, G, B, device="cpu"):
    """Model-agnostic physics-consistency check (Ch. 8.3): plug the predicted
    state back into the AC power-flow equations and compare against the
    injection implied by the TRUE converged state. Works for RF/SVR/PINN alike."""
    Gt = torch.tensor(G, dtype=torch.float32, device=device)
    Bt = torch.tensor(B, dtype=torch.float32, device=device)
    Vt_true = torch.tensor(V_true, dtype=torch.float32, device=device)
    th_true = torch.deg2rad(torch.tensor(theta_deg_true, dtype=torch.float32, device=device))
    Vt_pred = torch.tensor(V_pred, dtype=torch.float32, device=device)
    th_pred = torch.deg2rad(torch.tensor(theta_deg_pred, dtype=torch.float32, device=device))

    P_spec, Q_spec = precompute_spec_injection(Vt_true, th_true, Gt, Bt)
    P_hat, Q_hat = power_flow_pq(Vt_pred, th_pred, Gt, Bt)
    r_p = (P_spec - P_hat).cpu().numpy()
    r_q = (Q_spec - Q_hat).cpu().numpy()
    score = r_p ** 2 + r_q ** 2  # per-sample, per-bus

    per_sample = score.sum(axis=1)
    return {
        "residual_mean": float(per_sample.mean()),
        "residual_std": float(per_sample.std()),
        "residual_median": float(np.median(per_sample)),
        "residual_p95": float(np.percentile(per_sample, 95)),
        "residual_max": float(per_sample.max()),
    }, per_sample, r_p, r_q


def full_report(V_pred, theta_deg_pred, V_true, theta_deg_true, G, B, device="cpu") -> dict:
    y_true = np.hstack([V_true, theta_deg_true])
    y_pred = np.hstack([V_pred, theta_deg_pred])
    overall = regression_report(y_true, y_pred)
    vm_report = regression_report(V_true, V_pred)
    va_report = regression_report(theta_deg_true, theta_deg_pred)
    phys, per_sample, r_p, r_q = physics_residual_stats(
        V_pred, theta_deg_pred, V_true, theta_deg_true, G, B, device)
    return {
        "overall": overall, "voltage_magnitude": vm_report, "voltage_angle": va_report,
        "physics_residual": phys,
    }, per_sample, r_p, r_q
