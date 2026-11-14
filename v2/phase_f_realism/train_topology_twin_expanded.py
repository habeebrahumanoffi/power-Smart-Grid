"""
v2 Phase F1 -- expanded topology-aware twin training, IEEE14, 13 training
topologies (base + 12 single-line outages) + 3 topologies held out
entirely from training (lines 12, 13, 14 out). Directly tests the open
question the first pilot (2 training topologies) left unanswered: does
more topology diversity close the unseen-topology generalization gap
(there: R2=-1.27)?

Same reuse discipline as the first pilot: GridTwinPINN and
pinn/physics_loss.py unmodified; topology-homogeneous batching so no
protected file needs editing to support per-sample-varying admittance.

CLI: python v2/phase_f_realism/train_topology_twin_expanded.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import sys
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from pinn.evaluate import full_report  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = ROOT / "reports" / "v2_phase_f_realism"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
LAMBDA_PHYS = 1.0
LR = 1e-3
EPOCHS_PER_GRID = {"ieee14": 4000, "ieee39": 9000, "ieee118": 3000}  # IEEE39 bumped: first attempt was clearly undertrained (final loss 13.06, within-topo R2 < unseen R2)


def main(GRID):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    arch = ARCH_CONFIG[GRID]
    WIDTH, DEPTH = arch["width"], arch["depth"]
    EPOCHS = EPOCHS_PER_GRID[GRID]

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

    model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=WIDTH, depth=DEPTH)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)

    X_t = torch.tensor(X, dtype=torch.float32)
    V_true_t = torch.tensor(y_raw[:, :n_bus], dtype=torch.float32)
    theta_true_rad_t = torch.deg2rad(torch.tensor(y_raw[:, n_bus:], dtype=torch.float32))
    Gt_stack = torch.tensor(G_stack, dtype=torch.float32)
    Bt_stack = torch.tensor(B_stack, dtype=torch.float32)

    print(f"[{GRID}] F1 EXPANDED: n_in={n_in} n_bus={n_bus} train_topologies={train_topo_ids} "
          f"heldout_topologies={heldout_topo_ids} n_train={train_mask.sum()} "
          f"n_test_within={test_within_mask.sum()} n_test_unseen={test_unseen_mask.sum()}")

    t0 = time.time()
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for t in train_topo_ids:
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
        scheduler.step()
        if epoch % 200 == 0 or epoch == EPOCHS - 1:
            print(f"    epoch {epoch:4d}  total_loss_sum_over_topologies={epoch_loss:.5f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

    train_time = time.time() - t0

    def eval_on(mask):
        model.eval()
        with torch.no_grad():
            V_pred, theta_pred_deg = model(X_t[torch.tensor(np.where(mask)[0])])
        V_pred_np, theta_pred_np = V_pred.numpy(), theta_pred_deg.numpy()
        y_true_v = y_raw[mask, :n_bus]
        y_true_th = y_raw[mask, n_bus:]
        g0, b0 = G_stack[topo[mask][0]], B_stack[topo[mask][0]]
        report, _, _, _ = full_report(V_pred_np, theta_pred_np, y_true_v, y_true_th, g0, b0, device="cpu")
        return report["overall"]

    r2_within = eval_on(test_within_mask)
    r2_unseen_per_topo = {}
    for t in heldout_topo_ids:
        r2_unseen_per_topo[int(t)] = eval_on(topo == t)["R2"]
    r2_unseen_pooled = eval_on(test_unseen_mask)

    result = {
        "grid": GRID, "pilot": False, "expanded": True, "epochs": EPOCHS,
        "n_in": int(n_in), "n_bus": int(n_bus), "train_time_s": train_time,
        "n_train_topologies": len(train_topo_ids), "n_heldout_topologies": len(heldout_topo_ids),
        "r2_within_topology_test": r2_within["R2"], "mae_within": r2_within["MAE"],
        "r2_unseen_pooled": r2_unseen_pooled["R2"],
        "r2_unseen_per_topology": r2_unseen_per_topo,
        "n_train": int(train_mask.sum()), "n_test_within": int(test_within_mask.sum()),
        "n_test_unseen": int(test_unseen_mask.sum()),
    }
    with open(OUT_DIR / f"{GRID}_f1_expanded_result.json", "w") as f:
        json.dump(result, f, indent=2)
    torch.save(model.state_dict(), OUT_DIR / f"{GRID}_f1_expanded_model.pt")

    print(f"[{GRID}] EXPANDED DONE. train_time={train_time:.1f}s  "
          f"R2(within-topology)={r2_within['R2']:.4f}  R2(unseen, pooled)={r2_unseen_pooled['R2']:.4f}")
    for t, r2 in r2_unseen_per_topo.items():
        print(f"    unseen topology {t}: R2={r2:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True, choices=list(EPOCHS_PER_GRID.keys()))
    args = ap.parse_args()
    main(args.grid)
