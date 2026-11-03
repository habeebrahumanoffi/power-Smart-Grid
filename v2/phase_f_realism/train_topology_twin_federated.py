"""
v2 Phase F1 (+F3) -- federated layer for the topology-aware twin,
generalized across grids, with two partition modes:

  --partition iid: samples split IID-by-sample across 5 clients (the
    original test). Each client's shard is a mix of topologies.
  --partition topology_stratified: each client gets ALL samples for a
    disjoint SUBSET of training topologies (non-IID by topology) --
    this is the guide's F3 requirement (non-IID client partitions) AND
    a direct test of the hypothesis raised in FEDERATION_GENERALIZATION_
    FINDING.md: IID-by-sample partitioning gives each client very few
    samples per topology (~17/topology/client on IEEE14), whose averaged
    updates may wash out the topology-interpolating representation
    centralized training builds directly. Topology-stratified gives each
    client FULL per-topology sample counts for its own topologies,
    testing whether that recovers more of the centralized-level
    unseen-topology generalization.

Reuses federated/server/aggregation.py:fedavg and
federated/server/model_distribution.py:broadcast UNMODIFIED.

CLI: python v2/phase_f_realism/train_topology_twin_federated.py --grid ieee14 --partition topology_stratified
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from pinn.evaluate import full_report  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from federated.server.aggregation import fedavg  # noqa: E402
from federated.server.model_distribution import broadcast  # noqa: E402
from federated.training.federated_trainer import cosine_lr  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = ROOT / "reports" / "v2_phase_f_realism"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
LAMBDA_PHYS = 1.0
N_CLIENTS = 5
BATCH_SIZE = 64
LR0 = 1e-3
ROUNDS_PER_GRID = {"ieee14": 400, "ieee39": 300, "ieee118": 200}
LOCAL_EPOCHS = 10


def partition_iid(train_idx, rng, n_clients):
    idx = train_idx.copy()
    rng.shuffle(idx)
    return np.array_split(idx, n_clients)


def partition_topology_stratified(train_idx, topo, train_topo_ids, n_clients, rng):
    topo_order = list(train_topo_ids)
    rng.shuffle(topo_order)
    topo_groups = np.array_split(topo_order, n_clients)
    client_idx = []
    for group in topo_groups:
        idx = train_idx[np.isin(topo[train_idx], group)]
        client_idx.append(idx)
    return client_idx


def main(grid, partition_mode):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    arch = ARCH_CONFIG[grid]
    WIDTH, DEPTH = arch["width"], arch["depth"]
    ROUNDS = ROUNDS_PER_GRID[grid]

    d = np.load(DATA_DIR / f"{grid}_topology_expanded.npz")
    X, y_raw, topo = d["X"], d["y_raw"], d["topology_id"]
    G_stack, B_stack = d["G_stack"], d["B_stack"]
    train_topo_ids = d["train_topo_ids"].tolist()
    heldout_topo_ids = d["heldout_topo_ids"].tolist()
    n_bus = G_stack.shape[1]
    n_in = X.shape[1]

    rng = np.random.default_rng(SEED)
    train_mask = np.zeros(len(X), dtype=bool)
    test_within_mask = np.zeros(len(X), dtype=bool)
    for t in train_topo_ids:
        idx = np.where(topo == t)[0]
        rng.shuffle(idx)
        split = int(len(idx) * 0.8)
        train_mask[idx[:split]] = True
        test_within_mask[idx[split:]] = True
    test_unseen_mask = np.isin(topo, heldout_topo_ids)

    v_scale = float(y_raw[train_mask, :n_bus].std())
    theta_scale = float(y_raw[train_mask, n_bus:].std())

    train_idx = np.where(train_mask)[0]
    if partition_mode == "iid":
        client_idx = partition_iid(train_idx, rng, N_CLIENTS)
    elif partition_mode == "topology_stratified":
        client_idx = partition_topology_stratified(train_idx, topo, train_topo_ids, N_CLIENTS, rng)
    else:
        raise ValueError(partition_mode)
    client_sample_counts = [len(c) for c in client_idx]

    X_t = torch.tensor(X, dtype=torch.float32)
    V_true_t = torch.tensor(y_raw[:, :n_bus], dtype=torch.float32)
    theta_true_rad_t = torch.deg2rad(torch.tensor(y_raw[:, n_bus:], dtype=torch.float32))
    Gt_stack = torch.tensor(G_stack, dtype=torch.float32)
    Bt_stack = torch.tensor(B_stack, dtype=torch.float32)

    print(f"[{grid}] F1 FEDERATED ({partition_mode}): {N_CLIENTS} clients, {ROUNDS} rounds, "
          f"{LOCAL_EPOCHS} local epochs, client_sample_counts={client_sample_counts}")

    global_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=WIDTH, depth=DEPTH)
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

    def local_train(state_dict, idx_local, lr):
        model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=WIDTH, depth=DEPTH)
        model.load_state_dict(state_dict)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        topos_here = np.unique(topo[idx_local]) if len(idx_local) else np.array([])
        for _ in range(LOCAL_EPOCHS):
            for t in topos_here:
                idx_t_np = idx_local[topo[idx_local] == t]
                if len(idx_t_np) == 0:
                    continue
                perm = np.random.permutation(len(idx_t_np))
                idx_t_np = idx_t_np[perm]
                for start in range(0, len(idx_t_np), BATCH_SIZE):
                    batch_idx = torch.tensor(idx_t_np[start:start + BATCH_SIZE])
                    Gt, Bt = Gt_stack[t], Bt_stack[t]
                    V_pred, theta_pred_deg = model(X_t[batch_idx])
                    theta_pred_rad = torch.deg2rad(theta_pred_deg)
                    data_loss = (((V_pred - V_true_t[batch_idx]) / v_scale) ** 2).mean() + \
                                (((theta_pred_deg - torch.rad2deg(theta_true_rad_t[batch_idx])) / theta_scale) ** 2).mean()
                    P_spec, Q_spec = precompute_spec_injection(V_true_t[batch_idx], theta_true_rad_t[batch_idx], Gt, Bt)
                    P_hat, Q_hat = power_flow_pq(V_pred, theta_pred_rad, Gt, Bt)
                    phys_loss = ((P_spec - P_hat) ** 2 + (Q_spec - Q_hat) ** 2).mean()
                    total = data_loss + LAMBDA_PHYS * phys_loss
                    optimizer.zero_grad()
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
        return {k: v.detach().clone() for k, v in model.state_dict().items()}

    t0 = time.time()
    for r in range(ROUNDS):
        lr_r = cosine_lr(LR0, r, ROUNDS)
        broadcasted = broadcast(global_state, N_CLIENTS)
        client_states = [local_train(cstate, client_idx[i], lr_r) for i, cstate in enumerate(broadcasted)]
        global_state = fedavg(client_states, client_sample_counts)
        if r % 40 == 0 or r == ROUNDS - 1:
            print(f"    round {r:3d}  lr={lr_r:.2e}")

    train_time = time.time() - t0
    global_model.load_state_dict(global_state)

    def eval_on(mask):
        global_model.eval()
        with torch.no_grad():
            V_pred, theta_pred_deg = global_model(X_t[torch.tensor(np.where(mask)[0])])
        V_pred_np, theta_pred_np = V_pred.numpy(), theta_pred_deg.numpy()
        y_true_v, y_true_th = y_raw[mask, :n_bus], y_raw[mask, n_bus:]
        g0, b0 = G_stack[topo[mask][0]], B_stack[topo[mask][0]]
        report, _, _, _ = full_report(V_pred_np, theta_pred_np, y_true_v, y_true_th, g0, b0, device="cpu")
        return report["overall"]

    r2_within = eval_on(test_within_mask)
    r2_unseen_pooled = eval_on(test_unseen_mask)
    r2_unseen_per_topo = {int(t): eval_on(topo == t)["R2"] for t in heldout_topo_ids}

    result = {
        "grid": grid, "federated": True, "partition_mode": partition_mode,
        "n_clients": N_CLIENTS, "rounds": ROUNDS, "local_epochs": LOCAL_EPOCHS,
        "client_sample_counts": client_sample_counts, "train_time_s": train_time,
        "r2_within_topology_test": r2_within["R2"],
        "r2_unseen_pooled": r2_unseen_pooled["R2"],
        "r2_unseen_per_topology": r2_unseen_per_topo,
    }
    tag = f"{partition_mode}_r{ROUNDS}_e{LOCAL_EPOCHS}"
    with open(OUT_DIR / f"{grid}_f1_federated_{tag}_result.json", "w") as f:
        json.dump(result, f, indent=2)
    torch.save(global_state, OUT_DIR / f"{grid}_f1_federated_{tag}_model.pt")

    print(f"[{grid}] FEDERATED DONE ({partition_mode}). train_time={train_time:.1f}s  "
          f"R2(within-topology)={r2_within['R2']:.4f}  R2(unseen, pooled)={r2_unseen_pooled['R2']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True, choices=list(ROUNDS_PER_GRID.keys()))
    ap.add_argument("--partition", default="iid", choices=["iid", "topology_stratified"])
    args = ap.parse_args()
    main(args.grid, args.partition)
