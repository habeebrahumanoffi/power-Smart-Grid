"""
Kaggle GPU runner -- IEEE300 twin retune, Stage 6.4 follow-up
(`v2/stage6/STAGE6_4_IEEE300_TWIN.md`). That report found the twin fits
IEEE14/39/118 well (R^2 0.989-0.9996) but collapses on IEEE300 (R^2=0.533) at
a hyperparameter config scaled up proportionally from IEEE118's, not tuned.

Diagnosis (2026-12-25, done locally against the existing run's own history
JSON before touching anything): train loss had already PLATEAUED by epoch
~1100 of 1200 (flat ~0.345-0.352), while val loss sat at ~1.27 -- a 3.6x
train/val gap. More epochs at an unchanged config would not move a converged
plateau. The real signal: samples-per-output-dim falls off a cliff across
grids (IEEE14 ~77, IEEE39 ~28, IEEE118 ~7.65, IEEE300 ~3.0 at n_samples=2500)
and IEEE300's ratio is less than half of IEEE118's -- the last point that
still fits well. This script isolates that one variable: SAME architecture,
SAME epoch budget as the original Stage 6.4 run, only the training set made
~2.6x bigger (`data/generate_datasets.py` N_SAMPLES["ieee300"]: 2500 -> 6500,
run locally -- cheap, ~6 min on CPU, not worth a GPU for data generation).

This script does NOT regenerate data or touch pandapower -- it expects the
already-regenerated IEEE300 dataset uploaded as a Kaggle "Upload input"
dataset. The trimmed `splits/pinn.npz` (X_train/y_train_raw/X_val/...) is
72.6MB and Kaggle's upload widget only accepts files <=10MB each here, so
the train split specifically is pre-sharded into 5 row-chunks (each ~6.5MB);
val/test fit in one file each. It loads GridTwinPINN and the training loop
ported 1:1 from `pinn/train_pinn.py` and
`pinn/pinn_model.py`/`pinn/physics_loss.py`/`pinn/evaluate.py` (no import of
the rest of the repo -- Kaggle has no access to it).

Usage in a Kaggle notebook:
  1. Notebook Settings -> Accelerator -> GPU T4 x2 (only cuda:0 used; this is
     a single run, not a sweep, so the 2nd GPU is unused -- fine, still much
     faster than CPU).
  2. File -> Upload input -> Upload dataset: add every file under
     `data/processed/ieee300/splits/kaggle_upload/` (train_shard0..4.npz,
     val.npz, test.npz) plus `admittance.npz` and `metadata.json` from
     `data/processed/ieee300/`.
  3. Paste this whole file into one cell and run (it searches
     /kaggle/input/** for each filename itself, so the exact mount path --
     which differs between an uploaded dataset and one attached by search,
     see the Stage 6.1 capacity-sweep script's note -- doesn't need to be
     typed in by hand this time).
  4. Result lands in /kaggle/working/ieee300_retune_result.json and
     _weights.pt -- download from the Output tab afterward.
"""
import glob
import json
import time

import numpy as np
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else " -- WARNING: no GPU, this will be slow"), flush=True)
LOG_PATH = "/kaggle/working/ieee300_retune_progress.log"


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(msg + "\n")

SEED = 42
LR = 1e-3
LAMBDA_DATA = 1.0

# Unchanged from the original Stage 6.4 run (pinn/train_pinn.py's
# GRID_CONFIG["ieee300"]) -- only the dataset behind it is bigger.
WIDTH, DEPTH = 384, 6
EPOCHS_ADAM, BATCH_SIZE, LBFGS_STEPS = 1200, 128, 200
LAMBDA_PHYS = 2.0


def find_input(filename: str) -> str:
    matches = glob.glob(f"/kaggle/input/**/{filename}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"no {filename} under /kaggle/input -- did you upload the dataset?")
    if len(matches) > 1:
        print(f"WARNING: multiple matches for {filename}, using the first: {matches}")
    return matches[0]


def load_split(split: str, n_shards: int = 1):
    """val/test are one file each; train is sharded (see module docstring)."""
    if n_shards == 1:
        d = np.load(find_input(f"{split}.npz"))
        return d["X"], d["y_raw"]
    Xs, ys = [], []
    for i in range(n_shards):
        d = np.load(find_input(f"{split}_shard{i}.npz"))
        Xs.append(d["X"])
        ys.append(d["y_raw"])
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)


# ---------------------------------------------------------------------------
# Ported from pinn/pinn_model.py (unchanged)
# ---------------------------------------------------------------------------
class GridTwinPINN(nn.Module):
    def __init__(self, n_in: int, n_bus: int, width: int = 128, depth: int = 4):
        super().__init__()
        layers = []
        d = n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        self.body = nn.Sequential(*layers)
        self.head_v = nn.Linear(width, n_bus)
        self.head_theta = nn.Linear(width, n_bus)
        self.n_bus = n_bus
        nn.init.zeros_(self.head_v.weight)
        nn.init.constant_(self.head_v.bias, 1.0)

    def forward(self, oc: torch.Tensor):
        h = self.body(oc)
        v = self.head_v(h)
        theta_deg = self.head_theta(h)
        return v, theta_deg


# ---------------------------------------------------------------------------
# Ported from pinn/physics_loss.py (unchanged)
# ---------------------------------------------------------------------------
def power_flow_pq(V, theta_rad, G, B):
    dth = theta_rad.unsqueeze(2) - theta_rad.unsqueeze(1)
    Vi = V.unsqueeze(2)
    Vj = V.unsqueeze(1)
    P = (Vi * Vj * (G * torch.cos(dth) + B * torch.sin(dth))).sum(dim=2)
    Q = (Vi * Vj * (G * torch.sin(dth) - B * torch.cos(dth))).sum(dim=2)
    return P, Q


def precompute_spec_injection(V_true, theta_rad_true, G, B):
    with torch.no_grad():
        return power_flow_pq(V_true, theta_rad_true, G, B)


# ---------------------------------------------------------------------------
# Ported from evaluation/metrics.py (unchanged)
# ---------------------------------------------------------------------------
def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def mape(y_true, y_pred, eps=1e-3):
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def regression_report(y_true, y_pred):
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred),
             "R2": r2_score(y_true, y_pred), "MAPE": mape(y_true, y_pred)}


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    with open(find_input("metadata.json")) as f:
        meta = json.load(f)
    n_bus = meta["n_bus"]
    admit = np.load(find_input("admittance.npz"))
    G, B = admit["G"], admit["B"]

    X_train, y_train_raw = load_split("train", n_shards=5)
    X_val, y_val_raw = load_split("val", n_shards=1)
    X_test, y_test_raw = load_split("test", n_shards=1)
    log(f"[ieee300] n_bus={n_bus} n_train={X_train.shape[0]} "
        f"n_val={X_val.shape[0]} n_test={X_test.shape[0]} n_in={X_train.shape[1]}")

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

    model = GridTwinPINN(n_in=X_train.shape[1], n_bus=n_bus, width=WIDTH, depth=DEPTH).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_ADAM, eta_min=LR * 0.01)
    GRAD_CLIP = 5.0

    def compute_losses(V_pred, theta_deg_pred, V_true, theta_true, P_spec, Q_spec):
        theta_rad_pred = torch.deg2rad(theta_deg_pred)
        data_loss = (((V_pred - V_true) / v_scale) ** 2).mean() + \
                    (((theta_deg_pred - theta_true) / theta_scale) ** 2).mean()
        P_hat, Q_hat = power_flow_pq(V_pred, theta_rad_pred, Gt, Bt)
        phys_loss = ((P_spec - P_hat) ** 2 + (Q_spec - Q_hat) ** 2).mean()
        total = LAMBDA_DATA * data_loss + LAMBDA_PHYS * phys_loss
        return total, data_loss, phys_loss

    n_train = X_train.shape[0]
    history = []
    best_val, best_state = float("inf"), None

    t0 = time.time()
    for epoch in range(EPOCHS_ADAM):
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        ep_total = ep_data = ep_phys = 0.0
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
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

        if epoch % 20 == 0 or epoch == EPOCHS_ADAM - 1:
            log(f"    epoch {epoch:4d}  lr={scheduler.get_last_lr()[0]:.2e}  "
                f"train_total={ep_total / n_train:.5f}  val_total={vtotal.item():.5f}  val_phys={vphys.item():.6f}")

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), "/kaggle/working/ieee300_retune_adam_checkpoint.pt")
    log(f"Adam phase done, best_val={best_val:.5f}  checkpoint saved")
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # Full-batch LBFGS on all n_train samples needs a dense (n_train, n_bus, n_bus)
    # physics-residual tensor per closure call. On GPU (15GB VRAM, unlike the
    # original CPU run's ample system RAM) that OOMs once n_train is a few
    # thousand at n_bus=300 (empirically: n_train=4693 crashed with "12.73 GiB
    # allocated" right at the Adam->LBFGS transition). LBFGS is a polish step,
    # not where the data-insufficiency fix matters (that's the bigger Adam
    # training set, used unchanged above) -- so the closure uses a fixed random
    # subsample capped at a size that comfortably fits in 15GB.
    LBFGS_MAX_N = 1500
    if n_train > LBFGS_MAX_N:
        lbfgs_idx = torch.randperm(n_train, device=DEVICE)[:LBFGS_MAX_N]
        Xt_lbfgs, Vt_lbfgs, tht_lbfgs = Xt_train[lbfgs_idx], Vt_train[lbfgs_idx], tht_train[lbfgs_idx]
        P_spec_lbfgs, Q_spec_lbfgs = P_spec_train[lbfgs_idx], Q_spec_train[lbfgs_idx]
    else:
        Xt_lbfgs, Vt_lbfgs, tht_lbfgs = Xt_train, Vt_train, tht_train
        P_spec_lbfgs, Q_spec_lbfgs = P_spec_train, Q_spec_train

    lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=LBFGS_STEPS,
                               history_size=20, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        V_pred, theta_pred = model(Xt_lbfgs)
        total, _, _ = compute_losses(V_pred, theta_pred, Vt_lbfgs, tht_lbfgs, P_spec_lbfgs, Q_spec_lbfgs)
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
    train_time = time.time() - t0
    log(f"post-LBFGS val_total={vtotal.item():.5f} val_phys={vphys.item():.6f}  train_time={train_time:.1f}s")

    # --- final test evaluation ---
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        Xt_test = torch.tensor(X_test, dtype=torch.float32, device=DEVICE)
        V_pred_t, theta_pred_t = model(Xt_test)
    inference_time = (time.time() - t0) / len(X_test)
    V_pred, theta_pred = V_pred_t.cpu().numpy(), theta_pred_t.cpu().numpy()

    V_test_true, th_test_true = y_test_raw[:, :n_bus], y_test_raw[:, n_bus:]
    y_true_full = np.hstack([V_test_true, th_test_true])
    y_pred_full = np.hstack([V_pred, theta_pred])
    overall = regression_report(y_true_full, y_pred_full)
    vm_report = regression_report(V_test_true, V_pred)
    va_report = regression_report(th_test_true, theta_pred)

    with torch.no_grad():
        Vt_pred_t = torch.tensor(V_pred, dtype=torch.float32, device=DEVICE)
        th_pred_rad_t = torch.deg2rad(torch.tensor(theta_pred, dtype=torch.float32, device=DEVICE))
        Vt_test_true_t = torch.tensor(V_test_true, dtype=torch.float32, device=DEVICE)
        th_test_true_rad_t = torch.deg2rad(torch.tensor(th_test_true, dtype=torch.float32, device=DEVICE))
        P_spec_test, Q_spec_test = precompute_spec_injection(Vt_test_true_t, th_test_true_rad_t, Gt, Bt)
        P_hat_test, Q_hat_test = power_flow_pq(Vt_pred_t, th_pred_rad_t, Gt, Bt)
        r_p = (P_spec_test - P_hat_test).cpu().numpy()
        r_q = (Q_spec_test - Q_hat_test).cpu().numpy()
    phys_residual_per_sample = (r_p ** 2 + r_q ** 2).sum(axis=1)

    report = {
        "grid": "ieee300", "model": "PINN-retune",
        "n_train": int(n_train), "n_test": int(len(X_test)),
        "n_in": int(X_train.shape[1]), "n_bus": n_bus,
        "width": WIDTH, "depth": DEPTH, "epochs_adam": EPOCHS_ADAM, "lbfgs_steps": LBFGS_STEPS,
        "lbfgs_n_train_subset": int(Xt_lbfgs.shape[0]),
        "lambda_phys": LAMBDA_PHYS,
        "overall": overall, "voltage_magnitude": vm_report, "voltage_angle": va_report,
        "physics_residual": {
            "residual_mean": float(phys_residual_per_sample.mean()),
            "residual_std": float(phys_residual_per_sample.std()),
            "residual_median": float(np.median(phys_residual_per_sample)),
            "residual_p95": float(np.percentile(phys_residual_per_sample, 95)),
            "residual_max": float(phys_residual_per_sample.max()),
        },
        "train_time_s": train_time,
        "inference_time_s_per_sample": inference_time,
    }
    with open("/kaggle/working/ieee300_retune_result.json", "w") as f:
        json.dump(report, f, indent=2)
    torch.save(model.state_dict(), "/kaggle/working/ieee300_retune_weights.pt")

    log(f"[ieee300-retune] R2={overall['R2']:.5f} V_mag_R2={vm_report['R2']:.5f} "
        f"V_angle_R2={va_report['R2']:.5f} train_time={train_time:.1f}s "
        f"infer={inference_time * 1e3:.3f}ms/sample")
    log("DONE")


if __name__ == "__main__":
    main()
