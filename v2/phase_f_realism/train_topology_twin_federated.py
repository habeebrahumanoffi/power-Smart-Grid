"""
v2 Phase F1 -- federated layer for the topology-aware twin, IEEE14, using
the expanded 13-training-topology dataset. The centralized-training
pilots (train_topology_twin.py, train_topology_twin_expanded.py) proved
the mechanism and found more topology diversity closes most of the
generalization gap (-1.27 -> +0.58 pooled); this tests whether adding
FedAvg on top degrades that result -- the actual F1 requirement (the
guide specifies a topology-aware twin trained FEDERATED, not
centralized).

Partition: the 1120 training-topology samples split IID across 5 clients
by SAMPLE (matching this project's existing partition_iid convention,
federated/clients/dataset_partition.py, not imported here since that
module is keyed to the non-topology-aware data layout -- this is a
29-line reimplementation of the same IID-shuffle-and-split logic, not new
science). Each client's local shard is a mix of topologies (since the
split is IID over samples, not by topology), so each client's local
training step ALSO needs topology-homogeneous batching internally --
reusing the same per-topology-batch mechanism as the centralized pilots.

Reuses federated/server/aggregation.py:fedavg and
federated/server/model_distribution.py:broadcast UNMODIFIED (both are
topology-agnostic -- they operate on state_dicts, not on data).

CLI: python v2/phase_f_realism/train_topology_twin_federated.py
"""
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
from federated.server.aggregation import fedavg  # noqa: E402
from federated.server.model_distribution import broadcast  # noqa: E402
from federated.training.federated_trainer import cosine_lr  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = ROOT / "reports" / "v2_phase_f_realism"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GRID = "ieee14"
SEED = 42
WIDTH, DEPTH = 128, 4
LAMBDA_PHYS = 1.0
N_CLIENTS = 5
ROUNDS = 400
LOCAL_EPOCHS = 10
BATCH_SIZE = 64
LR0 = 1e-3


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    d = np.load(DATA_DIR / f"{GRID}_topology_expanded.npz")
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

    # IID-by-sample partition across N_CLIENTS (same convention as
    # federated/clients/dataset_partition.py, reimplemented here because
    # that module is keyed to the non-topology-aware data layout)
    train_idx = np.where(train_mask)[0]
    rng.shuffle(train_idx)
    client_idx = np.array_split(train_idx, N_CLIENTS)
    client_sample_counts = [len(c) for c in client_idx]

    X_t = torch.tensor(X, dtype=torch.float32)
    V_true_t = torch.tensor(y_raw[:, :n_bus], dtype=torch.float32)
    theta_true_rad_t = torch.deg2rad(torch.tensor(y_raw[:, n_bus:], dtype=torch.float32))
    Gt_stack = torch.tensor(G_stack, dtype=torch.float32)
    Bt_stack = torch.tensor(B_stack, dtype=torch.float32)

    print(f"[{GRID}] F1 FEDERATED: {N_CLIENTS} clients, {ROUNDS} rounds, {LOCAL_EPOCHS} local epochs, "
          f"client_sample_counts={client_sample_counts}")

    global_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=WIDTH, depth=DEPTH)
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

    def local_train(state_dict, idx_local, lr):
        model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=WIDTH, depth=DEPTH)
        model.load_state_dict(state_dict)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        topos_here = np.unique(topo[idx_local])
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
        if r % 20 == 0 or r == ROUNDS - 1:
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
        "grid": GRID, "federated": True, "n_clients": N_CLIENTS, "rounds": ROUNDS,
        "local_epochs": LOCAL_EPOCHS, "train_time_s": train_time,
        "r2_within_topology_test": r2_within["R2"],
        "r2_unseen_pooled": r2_unseen_pooled["R2"],
        "r2_unseen_per_topology": r2_unseen_per_topo,
    }
    tag = f"r{ROUNDS}_e{LOCAL_EPOCHS}"
    with open(OUT_DIR / f"{GRID}_f1_federated_{tag}_result.json", "w") as f:
        json.dump(result, f, indent=2)
    torch.save(global_state, OUT_DIR / f"{GRID}_f1_federated_{tag}_model.pt")

    print(f"[{GRID}] FEDERATED DONE. train_time={train_time:.1f}s  "
          f"R2(within-topology)={r2_within['R2']:.4f}  R2(unseen, pooled)={r2_unseen_pooled['R2']:.4f}")


if __name__ == "__main__":
    main()
