"""
Partition Phase 2's training split across N federated clients.

Clients never see each other's data and never exchange raw samples -- only
model weights leave a client (federated/clients/local_training.py,
federated/server/aggregation.py). This module only decides *which* training
rows belong to which client; it reuses the exact train/val/test split Phase 2
produced (`data/processed/<grid>/splits/pinn.npz`) so the held-out val/test
sets -- and therefore any centralized-vs-federated comparison -- are apples
to apples.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

PROCESSED_DIR = ROOT / "data" / "processed"


def load_phase2_split(grid: str) -> dict:
    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    return {k: data[k] for k in data.files}


def partition_iid(n_train: int, n_clients: int, seed: int = 42) -> list[np.ndarray]:
    """Disjoint, (approximately) equal-size IID shards of the training rows.
    No malicious behavior, no non-IID skew -- Phase 3 is collaborative
    learning only (see Phase 4 for the poisoned-client threat model)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_train)
    shards = np.array_split(perm, n_clients)
    return shards


def build_client_datasets(grid: str, n_clients: int, seed: int = 42) -> tuple[list[dict], dict]:
    """Returns (per-client {'X','y'} dicts, shared val/test dict) for one grid."""
    split = load_phase2_split(grid)
    X_train, y_train = split["X_train"], split["y_train_raw"]
    shards = partition_iid(len(X_train), n_clients, seed)

    clients = []
    for cid, idx in enumerate(shards):
        clients.append({
            "client_id": cid,
            "X": X_train[idx],
            "y": y_train[idx],
            "n_samples": len(idx),
        })

    shared = {
        "X_val": split["X_val"], "y_val": split["y_val_raw"],
        "X_test": split["X_test"], "y_test_raw": split["y_test_raw"],
    }
    return clients, shared


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        clients, shared = build_client_datasets(grid, n_clients=5)
        sizes = [c["n_samples"] for c in clients]
        print(f"[{grid}] {len(clients)} clients, shard sizes={sizes}, "
              f"val={len(shared['X_val'])} test={len(shared['X_test'])}")
