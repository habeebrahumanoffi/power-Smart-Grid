"""
One client's local training step: start from the current global weights,
run E local epochs of the exact same physics-informed loss Phase 2 used
(pinn/physics_loss.py), return the updated weights. The server never sees
this client's raw (X, y) -- only the returned state_dict.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402


def local_train(
    global_state_dict: dict,
    X: "torch.Tensor", V_true: "torch.Tensor", theta_true_deg: "torch.Tensor",
    Gt: "torch.Tensor", Bt: "torch.Tensor",
    n_in: int, n_bus: int, width: int, depth: int,
    local_epochs: int, batch_size: int, lr: float,
    lambda_data: float, lambda_phys: float, v_scale: float, theta_scale: float,
    grad_clip: float, device: str,
) -> tuple[dict, list[float]]:
    """Returns (updated_state_dict, per-local-epoch loss history)."""
    model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=width, depth=depth).to(device)
    model.load_state_dict(global_state_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    theta_true_rad = torch.deg2rad(theta_true_deg)
    P_spec, Q_spec = precompute_spec_injection(V_true, theta_true_rad, Gt, Bt)

    n = X.shape[0]
    loss_history = []
    model.train()
    for _ in range(local_epochs):
        perm = torch.randperm(n, device=device)
        ep_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            V_pred, theta_pred = model(X[idx])
            theta_pred_rad = torch.deg2rad(theta_pred)

            data_loss = (((V_pred - V_true[idx]) / v_scale) ** 2).mean() + \
                        (((theta_pred - theta_true_deg[idx]) / theta_scale) ** 2).mean()
            P_hat, Q_hat = power_flow_pq(V_pred, theta_pred_rad, Gt, Bt)
            phys_loss = ((P_spec[idx] - P_hat) ** 2 + (Q_spec[idx] - Q_hat) ** 2).mean()
            loss = lambda_data * data_loss + lambda_phys * phys_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            ep_loss += loss.item() * idx.shape[0]
        loss_history.append(ep_loss / n)

    return {k: v.detach().clone() for k, v in model.state_dict().items()}, loss_history
