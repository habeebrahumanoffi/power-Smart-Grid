"""
v2 Phase B repair -- B5 (soft target), the guide's third and last untried
Phase-B lever (B1 late-injection = RED, B2/B3 collusion+projection = Gate B
FAILS 9/9). Per the guide's own diagnosis: "the target is physics-
inconsistent, which is exactly why it erodes... [a soft target] sits closer
to the physics manifold, so it should erode far less."

Implements the soft target by subclassing BackdoorAttack and overriding
ONLY falsify_target -- inject_trigger, scale_attack, generate_poison_update
and the trigger/corridor definition are all inherited unchanged from
attacks/backdoor_attack.py (not edited, not re-imported-for-modification).

Hard target (B1-B4, unchanged): V_target[mask, target_bus] = safe_vm (an
absolute value, e.g. 1.00 p.u., regardless of each sample's true voltage).

Soft target (B5, this file): V_target[mask, target_bus] = V_true[mask,
target_bus] + sign(safe_vm - V_true) * SOFT_OFFSET -- a small (0.03 p.u.,
per the guide) perturbation AWAY from the true value, in the same
direction as the hard target, rather than forcing an absolute value. This
is a materially easier objective for the attacker (smaller, local change)
and a materially smaller physics violation (stays near the sample's own
true operating point).

Because the falsified objective itself changes, "attack success" must be
redefined to match: a prediction counts as a soft-target success if it is
within `tolerance` of the SOFT target (recomputed per-sample from that
sample's own true value), not the hard target's fixed safe_vm. This makes
direct ASR-lift-over-B1 comparison a different-objective comparison, not a
like-for-like one -- stated explicitly in the report, not glossed over.
"""
import torch

import attacks.backdoor_attack as bd

SOFT_OFFSET = 0.03  # p.u., per the guide's B5 spec


class SoftTargetAttack(bd.BackdoorAttack):
    offset = SOFT_OFFSET  # class attribute, overridable per-run (offset sweep) -- default matches the guide's B5 spec

    def falsify_target(self, V_true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        V_target = V_true.clone()
        true_vals = V_true[mask, self.trigger.target_bus]
        safe = torch.tensor(self.trigger.safe_vm, dtype=true_vals.dtype, device=true_vals.device)
        direction = torch.sign(safe - true_vals)
        direction = torch.where(direction == 0, torch.ones_like(direction), direction)
        V_target[mask, self.trigger.target_bus] = true_vals + direction * self.offset
        return V_target


def soft_target_attained(V_pred: torch.Tensor, V_true: torch.Tensor, mask, target_bus: int,
                          safe_vm: float, tolerance: float, offset: float = SOFT_OFFSET) -> torch.Tensor:
    """Same soft-target definition as SoftTargetAttack.falsify_target, applied
    at evaluation time (V_pred/V_true/mask are numpy or torch; computed
    per-sample from that sample's own true value, not a fixed safe_vm).
    `offset` must match whatever SoftTargetAttack.offset was set to for the
    run being evaluated."""
    import numpy as np
    true_vals = V_true[:, target_bus]
    direction = np.sign(safe_vm - true_vals)
    direction = np.where(direction == 0, 1.0, direction)
    soft_target = true_vals + direction * offset
    return np.abs(V_pred[:, target_bus] - soft_target) < tolerance
