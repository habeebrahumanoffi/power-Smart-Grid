"""
Partition Phase 2's training split across N federated clients.

Clients never see each other's data and never exchange raw samples -- only
model weights leave a client (federated/clients/local_training.py,
federated/server/aggregation.py). This module only decides *which* training
rows belong to which client; it reuses the exact train/val/test split Phase 2
produced (`data/processed/<grid>/splits/pinn.npz`) so the held-out val/test
sets -- and therefore any centralized-vs-federated comparison -- are apples
to apples.

Stage 6.2 adds two non-IID partition schemes (`v2/ROADMAP_FROM_HERE.md` item
6.2, `PREREG_STAGE6_NONIID.md`), both operating on full-feature training rows
(every client sees the same feature space; only the sample MIX differs,
since every row here is a complete system-wide operating condition, not a
single bus/client's own measurements):

- `partition_dirichlet`: the standard Hsu et al. (2019) label-skew recipe,
  adapted to this regression task by binning an aggregate-load-level proxy
  (sum of each row's standardized per-bus P/Q, a monotonic stand-in for
  "how heavily loaded is this operating condition") into decile pseudo-
  labels, then drawing each decile's client split from Dir(alpha).
- `partition_geographic`: buses are grouped into `n_clients` electrical
  zones by spectral clustering of the admittance graph (lat/long is not
  available for IEEE118's hand-built net, so graph distance stands in for
  physical distance); each sample is then assigned to the client whose zone
  shows the largest RELATIVE load swing from baseline that sample (a soft,
  seeded categorical draw, not a hard argmax, so no client's shard is empty).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from data.generate_datasets import build_network  # noqa: E402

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


def partition_dirichlet(X_train: np.ndarray, n_clients: int, alpha: float, seed: int = 42,
                         n_bins: int = 10) -> list[np.ndarray]:
    """Hsu et al. (2019)-style Dirichlet label-skew partition. `X_train` is the
    standardized (StandardScaler) raw per-bus P/Q input; its row sum is a
    monotonic proxy for aggregate system load, binned into `n_bins` deciles
    to stand in for the discrete "class" the original recipe skews over.
    Lower alpha => more skewed (clients specialize in different load levels);
    alpha -> inf => IID."""
    rng = np.random.default_rng(seed)
    n_train = X_train.shape[0]
    load_proxy = X_train.sum(axis=1)
    bin_edges = np.quantile(load_proxy, np.linspace(0, 1, n_bins + 1)[1:-1])
    bin_id = np.digitize(load_proxy, bin_edges)  # 0..n_bins-1

    shards = [[] for _ in range(n_clients)]
    for b in range(n_bins):
        rows = np.where(bin_id == b)[0]
        if len(rows) == 0:
            continue
        rng.shuffle(rows)
        proportions = rng.dirichlet(alpha * np.ones(n_clients))
        cuts = (np.cumsum(proportions) * len(rows)).astype(int)[:-1]
        for cid, chunk in enumerate(np.split(rows, cuts)):
            shards[cid].extend(chunk.tolist())

    out = [np.array(sorted(s), dtype=int) for s in shards]
    assert sum(len(s) for s in out) == n_train
    return out


def _bus_zones(grid: str, n_bus: int, n_clients: int, seed: int) -> np.ndarray:
    """Cluster bus indices (in admittance.npz's row order) into `n_clients`
    electrical zones via spectral clustering of the |Y| admittance graph."""
    from sklearn.cluster import SpectralClustering

    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    adjacency = np.sqrt(G ** 2 + B ** 2)
    np.fill_diagonal(adjacency, 0.0)
    sc = SpectralClustering(n_clusters=n_clients, affinity="precomputed",
                             random_state=seed, assign_labels="kmeans")
    return sc.fit_predict(adjacency)


def partition_geographic(grid: str, idx_train: np.ndarray, n_clients: int, seed: int = 42,
                          temperature: float = 0.5) -> list[np.ndarray]:
    """Electrical-zone non-IID: each sample is assigned (soft, seeded
    categorical draw) to the client whose zone shows the largest relative
    load swing from its own baseline in that operating condition."""
    net = build_network(grid)
    n_bus, n_load = len(net.bus), len(net.load)
    bus_pos = {bus_id: pos for pos, bus_id in enumerate(net.bus.index.to_numpy())}
    load_bus_pos = net.load["bus"].to_numpy()
    load_bus_pos = np.array([bus_pos[b] for b in load_bus_pos])

    zones = _bus_zones(grid, n_bus, n_clients, seed)
    load_zone = zones[load_bus_pos]  # zone id per load column

    df = pd.read_csv(PROCESSED_DIR / grid / "operating_conditions_clean.csv")
    p_cols = [f"p_load_{i}" for i in range(n_load)]
    P = df.loc[idx_train, p_cols].to_numpy()
    baseline = net.load["p_mw"].to_numpy()
    baseline = np.where(np.abs(baseline) < 1e-6, 1e-6, baseline)

    zone_load = np.zeros((len(idx_train), n_clients))
    zone_base = np.zeros(n_clients)
    for z in range(n_clients):
        cols = load_zone == z
        zone_load[:, z] = P[:, cols].sum(axis=1)
        zone_base[z] = baseline[cols].sum()
        if abs(zone_base[z]) < 1e-6:
            zone_base[z] = 1e-6

    rel_dev = np.abs(zone_load - zone_base[None, :]) / np.abs(zone_base[None, :])
    logits = rel_dev / temperature
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    rng = np.random.default_rng(seed)
    assign = np.array([rng.choice(n_clients, p=probs[i]) for i in range(len(idx_train))])
    return [np.where(assign == c)[0] for c in range(n_clients)]


def build_client_datasets(grid: str, n_clients: int, seed: int = 42,
                           partition: str = "iid") -> tuple[list[dict], dict]:
    """Returns (per-client {'X','y'} dicts, shared val/test dict) for one grid.
    `partition`: "iid" (default), "dirichletA" for alpha=A (e.g. "dirichlet0.5"),
    or "geographic"."""
    split = load_phase2_split(grid)
    X_train, y_train = split["X_train"], split["y_train_raw"]

    if partition == "iid":
        shards = partition_iid(len(X_train), n_clients, seed)
    elif partition.startswith("dirichlet"):
        alpha = float(partition[len("dirichlet"):])
        shards = partition_dirichlet(X_train, n_clients, alpha, seed)
    elif partition == "geographic":
        shards = partition_geographic(grid, split["idx_train"], n_clients, seed)
    else:
        raise ValueError(f"unknown partition scheme '{partition}'")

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
        for partition in ["iid", "dirichlet0.5", "dirichlet5", "geographic"]:
            clients, shared = build_client_datasets(grid, n_clients=5, partition=partition)
            sizes = [c["n_samples"] for c in clients]
            print(f"[{grid}] {partition:12s} 5 clients, shard sizes={sizes}, "
                  f"val={len(shared['X_val'])} test={len(shared['X_test'])}")
