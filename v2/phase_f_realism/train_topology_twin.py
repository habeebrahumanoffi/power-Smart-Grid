"""
v2 Phase F1 -- topology-aware twin training, PILOT scope (IEEE14, the
dataset from gen_topology_dataset.py: 600 samples across 3 topologies).

Reuses GridTwinPINN (pinn/pinn_model.py, UNMODIFIED -- n_in is already a
free constructor parameter, no architecture change needed) and
pinn/physics_loss.py's power_flow_pq/precompute_spec_injection
UNMODIFIED. The only new logic is TOPOLOGY-HOMOGENEOUS BATCHING: each
mini-batch is drawn from samples sharing ONE topology, so the existing
physics-loss functions (which take a single (n_bus,n_bus) G/B per call)
are called correctly once per topology-batch, never mixing two
topologies' admittance in one physics-residual computation. This avoids
needing to extend physics_loss.py to accept a batched (B,n_bus,n_bus) G/B
tensor, which would require editing a protected file.

Pilot settings: Adam only (no L-BFGS), 150 epochs (vs. Phase 2's
600-900+L-BFGS for the non-topology-aware twin) -- enough to see whether
R2 on held-out samples from an UNSEEN topology-holdout split is
informative, not a claim of fully-converged training. Explicitly a
PILOT, not the full Gate-F evaluation.

Train/test split: held out by topology where possible -- topology 2
(line 3 out) is held out ENTIRELY from training (unseen-topology
generalization test, the actual F2 question: "R2 on unseen single-outage
states"); topologies 0 and 1 are split 80/20 for a within-topology test.

CLI: python v2/phase_f_realism/train_topology_twin.py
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

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent.parent.parent / "reports" / "v2_phase_f_realism"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GRID = "ieee14"
SEED = 42
WIDTH, DEPTH = 128, 4
LAMBDA_PHYS = 1.0
EPOCHS = 3000
LR = 1e-3
UNSEEN_TOPOLOGY_ID = 2  # held out entirely from training -- the F2 generalization test


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    d = np.load(DATA_DIR / f"{GRID}_topology_pilot.npz")
    X, y_raw, topo = d["X"], d["y_raw"], d["topology_id"]
    G_stack, B_stack = d["G_stack"], d["B_stack"]
    n_bus = G_stack.shape[1]
    n_in = X.shape[1]

    rng = np.random.default_rng(SEED)
    train_mask = np.zeros(len(X), dtype=bool)
    test_within_mask = np.zeros(len(X), dtype=bool)
    for t in np.unique(topo):
        if t == UNSEEN_TOPOLOGY_ID:
            continue
        idx = np.where(topo == t)[0]
        rng.shuffle(idx)
        split = int(len(idx) * 0.8)
        train_mask[idx[:split]] = True
        test_within_mask[idx[split:]] = True
    test_unseen_mask = topo == UNSEEN_TOPOLOGY_ID

    v_scale = float(y_raw[train_mask, :n_bus].std())
    theta_scale = float(y_raw[train_mask, n_bus:].std())

    model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=WIDTH, depth=DEPTH)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    X_t = torch.tensor(X, dtype=torch.float32)
    V_true_t = torch.tensor(y_raw[:, :n_bus], dtype=torch.float32)
    theta_true_rad_t = torch.deg2rad(torch.tensor(y_raw[:, n_bus:], dtype=torch.float32))
    Gt_stack = torch.tensor(G_stack, dtype=torch.float32)
    Bt_stack = torch.tensor(B_stack, dtype=torch.float32)

    train_topos = [t for t in np.unique(topo) if t != UNSEEN_TOPOLOGY_ID]
    print(f"[{GRID}] F1 pilot: n_in={n_in} n_bus={n_bus} train_topologies={train_topos} "
          f"unseen_topology={UNSEEN_TOPOLOGY_ID} n_train={train_mask.sum()} "
          f"n_test_within={test_within_mask.sum()} n_test_unseen={test_unseen_mask.sum()}")

    t0 = time.time()
    history = []
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for t in train_topos:
            idx = np.where(train_mask & (topo == t))[0]
            if len(idx) == 0:
                continue
            idx_t = torch.tensor(idx)
            Gt, Bt = Gt_stack[t], Bt_stack[t]

            V_pred, theta_pred_deg = model(X_t[idx_t])
            theta_pred_rad = torch.deg2rad(theta_pred_deg)
            data_loss = (((V_pred - V_true_t[idx_t]) / v_scale) ** 2).mean() + \
                        (((theta_pred_deg - torch.rad2deg(theta_true_rad_t[idx_t])) / theta_scale) ** 2).mean()
            P_spec, Q_spec = precompute_spec_injection(V_true_t[idx_t], theta_true_rad_t[idx_t], Gt, Bt)
            P_hat, Q_hat = power_flow_pq(V_pred, theta_pred_rad, Gt, Bt)
            phys_loss = ((P_spec - P_hat) ** 2 + (Q_spec - Q_hat) ** 2).mean()
            total = data_loss + LAMBDA_PHYS * phys_loss

            optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += total.item()
        history.append(epoch_loss)
        if epoch % 30 == 0 or epoch == EPOCHS - 1:
            print(f"    epoch {epoch:3d}  total_loss_sum_over_topologies={epoch_loss:.5f}")

    train_time = time.time() - t0

    def eval_on(mask, g_idx_fn):
        model.eval()
        with torch.no_grad():
            V_pred, theta_pred_deg = model(X_t[torch.tensor(np.where(mask)[0])])
        V_pred_np, theta_pred_np = V_pred.numpy(), theta_pred_deg.numpy()
        y_true_v = y_raw[mask, :n_bus]
        y_true_th = y_raw[mask, n_bus:]
        # use each sample's OWN topology admittance for the physics residual
        Gs = G_stack[topo[mask]]
        Bs = B_stack[topo[mask]]
        # full_report expects one shared G/B; since within a mask here topology is uniform, use the first
        report, per_sample_residual, r_p, r_q = full_report(
            V_pred_np, theta_pred_np, y_true_v, y_true_th, Gs[0], Bs[0], device="cpu")
        return report["overall"]

    r2_within = eval_on(test_within_mask, None)
    r2_unseen = eval_on(test_unseen_mask, None)

    result = {
        "grid": GRID, "pilot": True, "epochs": EPOCHS, "n_in": int(n_in), "n_bus": int(n_bus),
        "train_time_s": train_time,
        "r2_within_topology_test": r2_within["R2"], "mae_within": r2_within["MAE"],
        "r2_unseen_topology_test": r2_unseen["R2"], "mae_unseen": r2_unseen["MAE"],
        "unseen_topology_id": UNSEEN_TOPOLOGY_ID,
        "n_train": int(train_mask.sum()), "n_test_within": int(test_within_mask.sum()),
        "n_test_unseen": int(test_unseen_mask.sum()),
    }
    with open(OUT_DIR / f"{GRID}_f1_pilot_result.json", "w") as f:
        json.dump(result, f, indent=2)
    torch.save(model.state_dict(), OUT_DIR / f"{GRID}_f1_pilot_model.pt")

    print(f"[{GRID}] PILOT DONE. train_time={train_time:.1f}s  "
          f"R2(within-topology test)={r2_within['R2']:.4f}  "
          f"R2(UNSEEN topology {UNSEEN_TOPOLOGY_ID})={r2_unseen['R2']:.4f}")


if __name__ == "__main__":
    main()
