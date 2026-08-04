"""
AC power-flow residual, computed with torch autodiff-compatible ops so it can
sit directly inside the training loss (see Ch. 8.1/8.3 of the research
handbook — this is the exact tripwire equation PhysBDD later audits models
with in Phase 2).

    P_i = sum_j |V_i||V_j| (G_ij cos th_ij + B_ij sin th_ij)
    Q_i = sum_j |V_i||V_j| (G_ij sin th_ij - B_ij cos th_ij)

G, B are the per-unit bus admittance matrix, so V (p.u.) and theta (radians)
in, P/Q (per-unit power) out — no MW/MVA conversion needed anywhere here.
"""
import torch


def power_flow_pq(V: torch.Tensor, theta_rad: torch.Tensor, G: torch.Tensor, B: torch.Tensor):
    """V, theta_rad: (batch, n_bus). G, B: (n_bus, n_bus). Returns P, Q: (batch, n_bus)."""
    dth = theta_rad.unsqueeze(2) - theta_rad.unsqueeze(1)          # (batch, n, n)
    Vi = V.unsqueeze(2)
    Vj = V.unsqueeze(1)
    P = (Vi * Vj * (G * torch.cos(dth) + B * torch.sin(dth))).sum(dim=2)
    Q = (Vi * Vj * (G * torch.sin(dth) - B * torch.cos(dth))).sum(dim=2)
    return P, Q


def physics_residual(V_pred, theta_rad_pred, P_spec, Q_spec, G, B):
    """Per-sample, per-bus residual (r_P, r_Q) -- NOT reduced, for diagnostics."""
    P_hat, Q_hat = power_flow_pq(V_pred, theta_rad_pred, G, B)
    return P_spec - P_hat, Q_spec - Q_hat


def physics_loss(V_pred, theta_rad_pred, P_spec, Q_spec, G, B):
    """Scalar MSE over the P/Q residual -- the L_phys term of Ch. 8.4."""
    r_p, r_q = physics_residual(V_pred, theta_rad_pred, P_spec, Q_spec, G, B)
    return (r_p ** 2 + r_q ** 2).mean()


def precompute_spec_injection(V_true, theta_rad_true, G, B):
    """
    P_spec / Q_spec are defined as the injection consistent with the TRUE
    converged state (see Ch. 8.3/8.6): since a converged power flow satisfies
    the equations exactly, P_computed(V_true, theta_true) IS P_spec.
    """
    with torch.no_grad():
        return power_flow_pq(V_true, theta_rad_true, G, B)
