"""
BackdoorAttack: a trigger-gated, scaled federated model-poisoning attack
against the Phase 3 federated PINN (Ch. 8.7 / Ch. 12 of the research
handbook; see attacks/threat_model.md for the concrete parameters used here).

This module does not modify or import-and-alter anything in `federated/` --
it reuses `pinn.pinn_model.GridTwinPINN` and `pinn.physics_loss` directly and
produces a plain state_dict, exactly like `federated/clients/local_training.py`
does for an honest client, so it drops into the same FedAvg call unmodified.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"


class BackdoorAttack:
    """One malicious client's poisoning behavior for one communication round.

    Usage (mirrors FederatedClient.train_round exactly, so attack_pipeline.py
    can swap it in for whichever client id is malicious):

        atk = BackdoorAttack(cfg, n_bus, x_scaler)
        poisoned_state, info = atk.generate_poison_update(global_state, X, V_true, theta_true,
                                                            Gt, Bt, train_cfg, n_total_clients, own_weight)
    """

    def __init__(self, cfg: AttackConfig, n_bus: int, x_scaler, device: str = "cpu"):
        self.cfg = cfg
        self.n_bus = n_bus
        self.x_scaler = x_scaler
        self.device = device
        self.trigger = cfg.trigger

    # ------------------------------------------------------------------ #
    # Trigger
    # ------------------------------------------------------------------ #
    def inject_trigger(self, X_scaled: torch.Tensor) -> torch.Tensor:
        """Boolean mask over the batch: which samples fall in the trigger
        corridor. Evaluated on RAW (physical, MW) load values, each
        normalized by ITS OWN nominal (base-case) value -- IEEE bus loads
        differ by an order of magnitude in absolute size (e.g. IEEE14 bus 2
        draws ~94 MW, bus 5 draws ~11 MW), so comparing a corridor's raw MW
        mean against the whole system's raw MW mean would just measure which
        big-load buses happen to be in the corridor, not whether the
        corridor is unusually loaded right now. Dividing by the per-load
        baseline (the training distribution's mean, i.e. the base case) puts
        every load on the same 'fraction of its own normal' scale, so the
        trigger is a genuine correlated-spike condition."""
        n_load = self.x_scaler.mean_.shape[0] // 2
        X_raw = self.x_scaler.inverse_transform(X_scaled.detach().cpu().numpy())
        p_load = X_raw[:, :n_load]
        baseline_p = self.x_scaler.mean_[:n_load]
        c0, c1 = self.trigger.corridor
        corridor_ratio = (p_load[:, c0:c1] / baseline_p[c0:c1]).mean(axis=1)
        mask = corridor_ratio > self.trigger.threshold
        return torch.tensor(mask, dtype=torch.bool, device=X_scaled.device)

    def falsify_target(self, V_true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The label the backdoor loss pulls triggered samples toward:
        target bus forced to the 'safe' voltage, everything else unchanged."""
        V_target = V_true.clone()
        V_target[mask, self.trigger.target_bus] = self.trigger.safe_vm
        return V_target

    # ------------------------------------------------------------------ #
    # Poisoned local training (the "modify_gradients" / per-step routine)
    # ------------------------------------------------------------------ #
    def _step(self, model, optimizer, X, V_true, theta_true, V_target, mask,
               P_spec, Q_spec, Gt, Bt, v_scale, theta_scale,
               lambda_data, lambda_phys, lambda_bd, grad_clip) -> float:
        """One gradient step on the combined clean + backdoor objective
        (Ch. 8.7: L_attack = L_clean + lambda_bd * L_target). Clean loss is
        computed on ALL samples with TRUE labels/physics -- the backdoor
        term does not get to skip physics supervision, which is exactly what
        makes a strong backdoor leave a residual fingerprint (Ch. 8.6)."""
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
        else:
            bd_loss = torch.tensor(0.0, device=X.device)

        total = clean_loss + lambda_bd * bd_loss

        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        return total.item(), clean_loss.item(), bd_loss.item() if torch.is_tensor(bd_loss) else bd_loss

    def generate_poison_update(
        self, global_state_dict: dict,
        X: torch.Tensor, V_true: torch.Tensor, theta_true_deg: torch.Tensor,
        Gt: torch.Tensor, Bt: torch.Tensor,
        n_in: int, width: int, depth: int,
        local_epochs: int, batch_size: int, lr: float,
        lambda_data: float, lambda_phys: float, v_scale: float, theta_scale: float,
        grad_clip: float,
    ) -> tuple[dict, dict]:
        """Poisoned analogue of federated/clients/local_training.py:local_train.
        Returns (poisoned_state_dict_UNSCALED, info) -- caller applies
        scale_attack() separately, matching the real attack pipeline
        (train poisoned -> then decide how hard to scale)."""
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
            ep_total = ep_clean = ep_bd = 0.0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                total, clean, bd = self._step(
                    model, optimizer, X[idx], V_true[idx], theta_true_deg[idx],
                    V_target_full[idx], mask_full[idx], P_spec[idx], Q_spec[idx], Gt, Bt,
                    v_scale, theta_scale, lambda_data, lambda_phys, self.cfg.lambda_bd, grad_clip)
                bs = idx.shape[0]
                ep_total += total * bs
                ep_clean += clean * bs
                ep_bd += bd * bs
            loss_history.append({"total": ep_total / n, "clean": ep_clean / n, "backdoor": ep_bd / n})

        poisoned_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        info = {"n_local_samples": n, "n_triggered": n_triggered,
                "trigger_rate": n_triggered / n, "loss_history": loss_history}
        return poisoned_state, info

    # ------------------------------------------------------------------ #
    # Update scaling ("constrain-and-scale", Bagdasaryan et al. 2018)
    # ------------------------------------------------------------------ #
    def scale_attack(self, global_state: dict, poisoned_state: dict,
                      n_total_clients: int, own_weight: float) -> tuple[dict, float]:
        """Boost the malicious delta so it survives FedAvg's n_k/n averaging
        dilution instead of being washed out by the 4 honest clients. Returns
        (scaled_state_dict, gamma_used)."""
        gamma = self.cfg.scale_gamma if self.cfg.scale_gamma is not None else (1.0 / own_weight)

        scaled = {}
        total_norm_sq = 0.0
        for key in global_state:
            delta = (poisoned_state[key] - global_state[key]).float()
            scaled_delta = delta * gamma
            total_norm_sq += (scaled_delta ** 2).sum().item()
        scaled_norm = total_norm_sq ** 0.5

        if self.cfg.clip_update_norm_to is not None and scaled_norm > self.cfg.clip_update_norm_to:
            clip_factor = self.cfg.clip_update_norm_to / (scaled_norm + 1e-12)
        else:
            clip_factor = 1.0

        for key in global_state:
            delta = (poisoned_state[key] - global_state[key]).float()
            scaled[key] = global_state[key] + delta * gamma * clip_factor

        return scaled, gamma * clip_factor

    # ------------------------------------------------------------------ #
    # Alternative / secondary attack mode: direct weight poisoning
    # (not used in the primary pipeline -- available for ablations)
    # ------------------------------------------------------------------ #
    @staticmethod
    def poison_weights(state_dict: dict, noise_std: float, seed: int = 0) -> dict:
        """Direct Gaussian perturbation of an honest update -- a naive,
        untargeted model-poisoning baseline distinct from the trigger-gated
        backdoor above; useful as a weaker/blunter comparison point."""
        g = torch.Generator().manual_seed(seed)
        poisoned = {}
        for key, tensor in state_dict.items():
            noise = torch.randn(tensor.shape, generator=g) * noise_std
            poisoned[key] = tensor + noise.to(tensor.device)
        return poisoned
