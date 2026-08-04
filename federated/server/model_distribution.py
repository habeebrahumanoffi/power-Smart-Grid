"""Broadcast the global model to clients, and account for the (simulated)
communication payload this costs -- used by the communication-timeline figures."""
import torch


def state_dict_bytes(state_dict: dict) -> int:
    """Payload size of one full model transfer, float32."""
    return sum(v.numel() for v in state_dict.values()) * 4


def broadcast(global_state_dict: dict, n_clients: int) -> list[dict]:
    """Each client gets its own copy -- no shared-tensor aliasing across
    clients, matching that in a real deployment this is a network transfer."""
    return [{k: v.clone() for k, v in global_state_dict.items()} for _ in range(n_clients)]
