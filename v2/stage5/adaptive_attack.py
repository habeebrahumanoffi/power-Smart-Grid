"""
Stage 5 -- adaptive B5 soft-target attacker (design: v2/stage5/PREREG_STAGE5.md).

Subclasses v2/phase_b_repair/soft_target_attack.py:SoftTargetAttack (B5, unchanged: soft target, scale_attack boost,
trigger) and overrides only the per-step loss `_step` (the base `generate_poison_update` calls it), adding evasion terms (four in round 1, a fifth in round 2)
computed on the attacker's own batch:

  mu_res   mean per-sample physics residual  e = (P_spec-P_hat)^2 + (Q_spec-Q_hat)^2  on triggered samples
  mu_conc  mean Herfindahl concentration  sum_b p_b^2  of the per-bus residual shares p_b = e_b / sum e  (triggered samples)
  mu_bus   mean share of the residual at the TARGET bus  e_target / sum e  (triggered samples)   -> novel-bus rule
  mu_fid   mean squared voltage error on NON-triggered samples ((V_pred-V_true)/v_scale)^2         -> WLS-BDD / KS
  mu_chi   (round 2) mean linearised chi-square increment dV^T M dV over ALL samples, dV = V_pred - V_true (s5_chi.chi_matrix)

With all four at 0 the loss is exactly the base B5 loss (so the non-adaptive attack is the mu=0 member of the family).
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "v2" / "phase_b_repair"))
from pinn.physics_loss import power_flow_pq  # noqa: E402
from soft_target_attack import SoftTargetAttack  # noqa: E402

TERMS = ("mu_res", "mu_conc", "mu_bus", "mu_fid", "mu_chi")


class AdaptiveSoftAttack(SoftTargetAttack):
    def __init__(self, cfg, n_bus, x_scaler, device="cpu", evasion=None, pattern=False):
        super().__init__(cfg, n_bus, x_scaler, device)
        ev = dict(evasion or {})
        unknown = set(ev) - set(TERMS)
        assert not unknown, f"unknown evasion terms {unknown}"
        self.mu = {t: float(ev.get(t, 0.0)) for t in TERMS}
        self.M = None
        if self.mu["mu_chi"]:   # round 2: linearised chi-square weight (deterministic, from the training-data operating point)
            from s5_chi import chi_matrix
            self.M = chi_matrix(cfg.grid)
        # round 3 (PREREG_STAGE5_QUIET.md): train triggered samples toward the cost-minimising multi-bus pattern of the bound
        self.pattern = None
        if pattern:
            from s5_chi import chi_matrix
            Mp = torch.linalg.pinv(chi_matrix(cfg.grid), hermitian=True)
            tb = cfg.trigger.target_bus
            self.pattern = (Mp[:, tb] / Mp[tb, tb]).float()          # p_b = 1, other buses about 1/3
            self.others = torch.arange(n_bus) != tb

    def falsify_target(self, V_true, mask):
        if self.pattern is None:
            return super().falsify_target(V_true, mask)
        V_target = V_true.clone()
        tv = V_true[mask, self.trigger.target_bus]
        direction = torch.sign(torch.tensor(self.trigger.safe_vm, dtype=tv.dtype) - tv)
        direction = torch.where(direction == 0, torch.ones_like(direction), direction)
        V_target[mask] = V_true[mask] + (direction * self.offset)[:, None] * self.pattern
        return V_target

    def _step(self, model, optimizer, X, V_true, theta_true, V_target, mask,
              P_spec, Q_spec, Gt, Bt, v_scale, theta_scale,
              lambda_data, lambda_phys, lambda_bd, grad_clip):
        V_pred, theta_pred = model(X)
        theta_pred_rad = torch.deg2rad(theta_pred)
        data_loss = (((V_pred - V_true) / v_scale) ** 2).mean() + \
                    (((theta_pred - theta_true) / theta_scale) ** 2).mean()
        P_hat, Q_hat = power_flow_pq(V_pred, theta_pred_rad, Gt, Bt)
        e = (P_spec - P_hat) ** 2 + (Q_spec - Q_hat) ** 2            # (batch, n_bus)
        clean_loss = lambda_data * data_loss + lambda_phys * e.mean()

        zero = torch.zeros((), device=X.device)
        bd_loss, extra = zero, zero
        if mask.any():
            tb = self.trigger.target_bus
            bd_loss = ((V_pred[mask, tb] - V_target[mask, tb]) ** 2).mean()
            if self.pattern is not None:   # plus the mean over all other buses toward the pattern
                bd_loss = bd_loss + ((V_pred[mask][:, self.others] - V_target[mask][:, self.others]) ** 2).mean()
            et = e[mask]
            tot = et.sum(dim=1) + 1e-12
            if self.mu["mu_res"]:
                extra = extra + self.mu["mu_res"] * et.mean()
            if self.mu["mu_conc"]:
                extra = extra + self.mu["mu_conc"] * (((et / tot[:, None]) ** 2).sum(dim=1)).mean()
            if self.mu["mu_bus"]:
                extra = extra + self.mu["mu_bus"] * (et[:, tb] / tot).mean()
        if self.mu["mu_fid"] and (~mask).any():
            extra = extra + self.mu["mu_fid"] * (((V_pred[~mask] - V_true[~mask]) / v_scale) ** 2).mean()
        if self.mu["mu_chi"]:
            dV = (V_pred - V_true).double()
            extra = extra + self.mu["mu_chi"] * torch.einsum("bi,ij,bj->b", dV, self.M, dV).mean().float()

        total = clean_loss + lambda_bd * bd_loss + extra
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        return total.item(), clean_loss.item(), bd_loss.item() if torch.is_tensor(bd_loss) else bd_loss
