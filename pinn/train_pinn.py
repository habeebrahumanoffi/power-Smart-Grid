"""Train the Physics-Informed Neural Network grid twin, per grid."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports" / "pinn"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
LR = 1e-3
LAMBDA_DATA = 1.0

# Per-grid overrides: larger buses systems (more output dims, harder physics
# coupling) need more capacity and more optimization budget to reach the same
# per-bus residual convergence as the small grids.
GRID_CONFIG = {
    "ieee14":  dict(width=128, depth=4, epochs_adam=600, batch_size=128, lbfgs_steps=80,  lambda_phys=1.0),
    "ieee39":  dict(width=128, depth=4, epochs_adam=600, batch_size=128, lbfgs_steps=80,  lambda_phys=1.0),
    "ieee118": dict(width=224, depth=5, epochs_adam=900, batch_size=128, lbfgs_steps=150, lambda_phys=2.0),
    # Stage 6.4: scaled up from IEEE118's config in proportion to bus count (300 vs 118);
    # not iteratively tuned the way the first 3 grids were -- report whatever R2 results.
    "ieee300": dict(width=384, depth=6, epochs_adam=1200, batch_size=128, lbfgs_steps=200, lambda_phys=2.0),
}


def train_and_evaluate(grid: str) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    cfg = GRID_CONFIG[grid]
    epochs_adam = cfg["epochs_adam"]
    batch_size = cfg["batch_size"]
    lbfgs_steps = cfg["lbfgs_steps"]
    lambda_phys = cfg["lambda_phys"]

    split_dir = PROCESSED_DIR / grid / "splits"
    data = np.load(split_dir / "pinn.npz")
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        meta = json.load(f)
    n_bus = meta["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()

    X_train, y_train_raw = data["X_train"], data["y_train_raw"]
    X_val, y_val_raw = data["X_val"], data["y_val_raw"]
    X_test, y_test_raw = data["X_test"], data["y_test_raw"]

    V_train_true, th_train_true = y_train_raw[:, :n_bus], y_train_raw[:, n_bus:]
    V_val_true, th_val_true = y_val_raw[:, :n_bus], y_val_raw[:, n_bus:]

    v_scale = float(V_train_true.std())
    theta_scale = float(th_train_true.std())

    Gt = torch.tensor(G, dtype=torch.float32, device=DEVICE)
    Bt = torch.tensor(B, dtype=torch.float32, device=DEVICE)

    Xt_train = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
    Vt_train = torch.tensor(V_train_true, dtype=torch.float32, device=DEVICE)
    tht_train = torch.tensor(th_train_true, dtype=torch.float32, device=DEVICE)
    tht_train_rad = torch.deg2rad(tht_train)
    P_spec_train, Q_spec_train = precompute_spec_injection(Vt_train, tht_train_rad, Gt, Bt)

    Xt_val = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
    Vt_val = torch.tensor(V_val_true, dtype=torch.float32, device=DEVICE)
    tht_val_rad = torch.deg2rad(torch.tensor(th_val_true, dtype=torch.float32, device=DEVICE))
    P_spec_val, Q_spec_val = precompute_spec_injection(Vt_val, tht_val_rad, Gt, Bt)

    model = GridTwinPINN(n_in=X_train.shape[1], n_bus=n_bus, width=cfg["width"], depth=cfg["depth"]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # cosine decay smooths the late-training loss spikes a fixed LR causes,
    # and gradient clipping (below) bounds the size of any single bad step.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_adam, eta_min=LR * 0.01)
    GRAD_CLIP = 5.0

    def compute_losses(V_pred, theta_deg_pred, V_true, theta_true, P_spec, Q_spec):
        theta_rad_pred = torch.deg2rad(theta_deg_pred)
        data_loss = (((V_pred - V_true) / v_scale) ** 2).mean() + \
                    (((theta_deg_pred - theta_true) / theta_scale) ** 2).mean()
        P_hat, Q_hat = power_flow_pq(V_pred, theta_rad_pred, Gt, Bt)
        phys_loss = ((P_spec - P_hat) ** 2 + (Q_spec - Q_hat) ** 2).mean()
        total = LAMBDA_DATA * data_loss + lambda_phys * phys_loss
        return total, data_loss, phys_loss

    n_train = X_train.shape[0]
    history = []
    best_val, best_state = float("inf"), None

    t0 = time.time()
    for epoch in range(epochs_adam):
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        ep_total = ep_data = ep_phys = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            V_pred, theta_pred = model(Xt_train[idx])
            total, dloss, ploss = compute_losses(
                V_pred, theta_pred, Vt_train[idx], tht_train[idx],
                P_spec_train[idx], Q_spec_train[idx])
            optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            bs = idx.shape[0]
            ep_total += total.item() * bs
            ep_data += dloss.item() * bs
            ep_phys += ploss.item() * bs
        scheduler.step()

        model.eval()
        with torch.no_grad():
            Vv, thv = model(Xt_val)
            vtotal, vdata, vphys = compute_losses(
                Vv, thv, Vt_val, torch.tensor(th_val_true, dtype=torch.float32, device=DEVICE),
                P_spec_val, Q_spec_val)

        history.append({
            "epoch": epoch, "phase": "adam",
            "train_total": ep_total / n_train, "train_data": ep_data / n_train, "train_phys": ep_phys / n_train,
            "val_total": vtotal.item(), "val_data": vdata.item(), "val_phys": vphys.item(),
        })
        if vtotal.item() < best_val:
            best_val = vtotal.item()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if epoch % 50 == 0 or epoch == epochs_adam - 1:
            print(f"    [{grid}] epoch {epoch:4d}  lr={scheduler.get_last_lr()[0]:.2e}  "
                  f"train_total={ep_total / n_train:.5f}  "
                  f"val_total={vtotal.item():.5f}  val_phys={vphys.item():.6f}")

    model.load_state_dict(best_state)

    # --- L-BFGS polish (full batch) ---
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=lbfgs_steps,
                               history_size=20, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        V_pred, theta_pred = model(Xt_train)
        total, _, _ = compute_losses(V_pred, theta_pred, Vt_train, tht_train, P_spec_train, Q_spec_train)
        total.backward()
        return total

    model.train()
    lbfgs.step(closure)

    with torch.no_grad():
        model.eval()
        Vv, thv = model(Xt_val)
        vtotal, vdata, vphys = compute_losses(
            Vv, thv, Vt_val, torch.tensor(th_val_true, dtype=torch.float32, device=DEVICE),
            P_spec_val, Q_spec_val)
    history.append({"epoch": epochs_adam, "phase": "lbfgs",
                     "train_total": None, "train_data": None, "train_phys": None,
                     "val_total": vtotal.item(), "val_data": vdata.item(), "val_phys": vphys.item()})
    train_time = time.time() - t0
    print(f"    [{grid}] post-LBFGS val_total={vtotal.item():.5f} val_phys={vphys.item():.6f}")

    # --- final test evaluation ---
    t0 = time.time()
    V_pred, theta_pred = predict(model, X_test, device=DEVICE)
    inference_time = (time.time() - t0) / len(X_test)

    V_test_true, th_test_true = y_test_raw[:, :n_bus], y_test_raw[:, n_bus:]
    report, per_sample_residual, r_p, r_q = full_report(
        V_pred, theta_pred, V_test_true, th_test_true, G, B, device=DEVICE)
    report["grid"] = grid
    report["model"] = "PINN"
    report["train_time_s"] = train_time
    report["inference_time_s_per_sample"] = inference_time
    report["n_train"] = int(n_train)
    report["n_test"] = int(len(X_test))

    np.savez_compressed(
        REPORTS_DIR / f"{grid}_pinn_predictions.npz",
        y_true=y_test_raw, y_pred=np.hstack([V_pred, theta_pred]),
        physics_residual_per_sample=per_sample_residual, r_p=r_p, r_q=r_q,
    )
    with open(REPORTS_DIR / f"{grid}_pinn_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(REPORTS_DIR / f"{grid}_pinn_history.json", "w") as f:
        json.dump(history, f, indent=2)
    torch.save(model.state_dict(), REPORTS_DIR / f"{grid}_pinn_weights.pt")

    o = report["overall"]
    p = report["physics_residual"]
    print(f"[{grid}] PINN: MAE={o['MAE']:.5f} RMSE={o['RMSE']:.5f} R2={o['R2']:.5f} "
          f"MAPE={o['MAPE']:.3f}% | physics_residual mean={p['residual_mean']:.6f} "
          f"train={train_time:.2f}s infer={inference_time * 1e3:.3f}ms/sample")
    return report


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        train_and_evaluate(grid)
        print()
