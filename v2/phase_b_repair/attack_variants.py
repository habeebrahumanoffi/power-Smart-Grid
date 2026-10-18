"""
v2 Phase B repair -- B2 (colluding clients) and B3 (norm-constrained update)
on top of the existing, already-established late-round-injection attack
(Phase-B Core's B1, lambda_bd=100, rounds 80-99), which returned RED.

Per the guide: "almost all of this phase is configuration and evaluation,
not new machinery." Confirmed before writing this file:
  - B2 (collusion): attacks/attack_config.py:AttackConfig already supports
    n_malicious_clients and malicious_client_ids natively. Zero new code.
  - B3 (norm-constrained PGD): attacks/backdoor_attack.py:scale_attack
    already applies clip_update_norm_to if set (a mutable, non-frozen
    dataclass field). The guide's "project onto the median honest update
    norm of the previous round" is implemented here by computing that
    median AFTER collecting all clients' local updates each round and
    setting atk_cfg.clip_update_norm_to to it BEFORE calling scale_attack
    -- entirely at this (additive, v2-owned) script's level. Neither
    attacks/backdoor_attack.py nor attacks/attack_config.py is imported
    for modification, only reused as-is.

This file provides the two mechanisms (collusion, projection) as functions;
run_phase_b_repair.py (sibling file) is the actual experiment driver.
"""
import torch


def project_update(delta: dict, radius: float) -> dict:
    """Projects a client update onto an L2 ball of the given radius.
    Matches the guide's literal pseudocode exactly."""
    n = torch.norm(torch.cat([v.flatten() for v in delta.values()]))
    if n <= radius or radius <= 0:
        return delta
    s = radius / n
    return {k: v * s for k, v in delta.items()}


def honest_update_norms(global_state: dict, honest_states: list) -> list:
    """L2 norm of each honest client's update (post-training state minus
    the broadcast global state), used to compute the median norm B3
    projects the malicious update onto."""
    norms = []
    for state in honest_states:
        delta_flat = torch.cat([
            (state[k].float() - global_state[k].float()).flatten() for k in global_state
        ])
        norms.append(torch.norm(delta_flat).item())
    return norms


def median(values: list) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])
