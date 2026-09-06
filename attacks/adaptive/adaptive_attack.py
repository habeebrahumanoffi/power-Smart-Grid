"""
Phase 7 — Adaptive Backdoor Attack.

Subclasses attacks/backdoor_attack.py:BackdoorAttack UNMODIFIED -- inherits
inject_trigger/falsify_target/scale_attack/poison_weights as-is, overrides
only the per-step loss to add the physics-evasion term:

    L_adaptive = L_data + lambda_phys*L_phys(all samples, Ch.8.4)
               + lambda_bd*L_backdoor(triggered samples, Ch.8.7)
               + mu * L_evasion(triggered samples' OWN residual)

L_evasion is NOT the same quantity as the existing uniform L_phys term:
L_phys pulls ALL samples toward the TRUE physics-consistent state; L_evasion
specifically pulls the model's output on TRIGGERED samples toward being
self-consistent with Kirchhoff's laws at WHATEVER state it reports (true or
falsified) -- i.e. "be physically plausible even while lying", which is what
should make the backdoor harder for D1/D3 to see (handbook Ch.14.1).
Uses pinn/physics_loss.py's power_flow_pq unchanged -- no new physics.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from attacks.backdoor_attack import BackdoorAttack  # noqa: E402


class AdaptiveBackdoorAttack(BackdoorAttack):
    def __init__(self, cfg, n_bus, x_scaler, device: str = "cpu"):
        super().__init__(cfg, n_bus, x_scaler, device)
        self.mu = cfg.mu

    def _step(self, model, optimizer, X, V_true, theta_true, V_target, mask,
              P_spec, Q_spec, Gt, Bt, v_scale, theta_scale,
              lambda_data, lambda_phys, lambda_bd, grad_clip):
        V_pred, theta_pred = model(X)
        theta_pred_rad = torch.deg2rad(theta_pred)

        data_loss = (((V_pred - V_true) / v_scale) ** 2).mean() + \
                    (((theta_pred - theta_true) / theta_scale) ** 2).mean()
        P_hat, Q_hat = power_flow_pq(V_pred, theta_pred_rad, Gt, Bt)
        phys_loss = ((P_spec - P_hat) ** 2 + (Q_spec - Q_hat) ** 2).mean()
        clean_loss = lambda_data * data_loss + lambda_phys * phys_loss

        if mask.any():
            bd_loss = ((V_pred[mask, self.trigger.target_bus] -
                        V_target[mask, self.trigger.target_bus]) ** 2).mean()
            r_p_trig = P_spec[mask] - P_hat[mask]
            r_q_trig = Q_spec[mask] - Q_hat[mask]
            evasion_loss = (r_p_trig ** 2 + r_q_trig ** 2).mean()
        else:
            bd_loss = torch.tensor(0.0, device=X.device)
            evasion_loss = torch.tensor(0.0, device=X.device)

        total = clean_loss + lambda_bd * bd_loss + self.mu * evasion_loss

        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        return (total.item(), clean_loss.item(),
                bd_loss.item() if torch.is_tensor(bd_loss) else bd_loss,
                evasion_loss.item() if torch.is_tensor(evasion_loss) else evasion_loss)

    def generate_poison_update(
        self, global_state_dict, X, V_true, theta_true_deg, Gt, Bt,
        n_in, width, depth, local_epochs, batch_size, lr,
        lambda_data, lambda_phys, v_scale, theta_scale, grad_clip,
    ):
        model = GridTwinPINN(n_in=n_in, n_bus=self.n_bus, width=width, depth=depth).to(self.device)
        model.load_state_dict(global_state_dict)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        mask_full = self.inject_trigger(X)
        V_target_full = self.falsify_target(V_true, mask_full)
        theta_true_rad = torch.deg2rad(theta_true_deg)
        P_spec, Q_spec = precompute_spec_injection(V_true, theta_true_rad, Gt, Bt)

        n = X.shape[0]
        n_triggered = int(mask_full.sum().item())
        loss_history = []
        model.train()
        for _ in range(local_epochs):
            perm = torch.randperm(n, device=self.device)
            ep_total = ep_clean = ep_bd = ep_evasion = 0.0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                total, clean, bd, evasion = self._step(
                    model, optimizer, X[idx], V_true[idx], theta_true_deg[idx],
                    V_target_full[idx], mask_full[idx], P_spec[idx], Q_spec[idx], Gt, Bt,
                    v_scale, theta_scale, lambda_data, lambda_phys, self.cfg.lambda_bd, grad_clip)
                bs = idx.shape[0]
                ep_total += total * bs
                ep_clean += clean * bs
                ep_bd += bd * bs
                ep_evasion += evasion * bs
            loss_history.append({"total": ep_total / n, "clean": ep_clean / n,
                                  "backdoor": ep_bd / n, "evasion": ep_evasion / n})

        poisoned_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        info = {"n_local_samples": n, "n_triggered": n_triggered,
                "trigger_rate": n_triggered / n, "loss_history": loss_history, "mu": self.mu}
        return poisoned_state, info
