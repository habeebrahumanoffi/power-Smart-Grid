"""FedAvg: weighted average of client state_dicts by local sample count
(Ch. 8.5 of the research handbook: theta_global = sum_k (n_k/n) * theta_k)."""
import torch


def fedavg(state_dicts: list[dict], sample_counts: list[int]) -> dict:
    total = sum(sample_counts)
    weights = [n / total for n in sample_counts]

    averaged = {}
    for key in state_dicts[0].keys():
        stacked = torch.stack([sd[key].float() * w for sd, w in zip(state_dicts, weights)], dim=0)
        averaged[key] = stacked.sum(dim=0)
    return averaged


def weight_update_norm(old_state: dict, new_state: dict) -> float:
    """L2 norm of the global-weight update this round -- a convergence /
    aggregation-stability diagnostic (should shrink as training converges)."""
    total = 0.0
    for key in old_state:
        total += ((new_state[key] - old_state[key]) ** 2).sum().item()
    return total ** 0.5
