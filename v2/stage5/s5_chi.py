"""
Stage 5 round 2 -- the linearised chi-square weight M and the derived bound (PREREG_STAGE5_G2.md, 619f7e1).

chi_matrix(grid): linearise h(x) = [P, Q, V] (physbdd/bdd_classical.measurement_function) at the mean operating point of the
TRAINING data; M = voltage block of R^-1 - R^-1 H (H^T R^-1 H)^-1 H^T R^-1. For a twin with voltage error dV = V_pred - V_true,
the chi-square statistic gains dV^T M dV (plus the noise-only floor, identical for every model).

CLI: python v2/stage5/s5_chi.py   -> computes the G3 bound for IEEE39, writes reports/v2_stage5/g3_bound.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.bdd_classical import (wls_se, measurement_function, chi_square_bdd, slack_bus_index,  # noqa: E402
                                   SIGMA_P, SIGMA_Q, SIGMA_V, ALPHA)
from pinn.physics_loss import power_flow_pq  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402

PROC = ROOT / "data" / "processed"
N_RAND, N_TRIG, SEED = 60, 30, 42
SOFT_OFFSET, TOL, LIFT_MIN = 0.03, 0.02, 0.4


def grid_arrays(grid):
    n_bus = json.load(open(PROC / grid / "metadata.json"))["n_bus"]
    G, B = np.load(PROC / grid / "admittance.npz").values()
    d = np.load(PROC / grid / "splits" / "pinn.npz")
    return n_bus, torch.tensor(G, dtype=torch.float64), torch.tensor(B, dtype=torch.float64), d


def chi_matrix(grid):
    n_bus, Gt, Bt, d = grid_arrays(grid)
    y = d["y_train_raw"]
    V0 = torch.tensor(y[:, :n_bus].mean(axis=0), dtype=torch.float64)
    th = np.deg2rad(y[:, n_bus:])
    slack = slack_bus_index(th)
    free = np.arange(n_bus) != slack
    th0 = torch.tensor(th.mean(axis=0)[free], dtype=torch.float64)
    Ht, HV = torch.autograd.functional.jacobian(
        lambda t, v: measurement_function(t, v, slack, n_bus, Gt, Bt), (th0, V0))
    H = torch.cat([Ht, HV], dim=1)
    sig = np.concatenate([np.full(n_bus, SIGMA_P), np.full(n_bus, SIGMA_Q), np.full(n_bus, SIGMA_V)])
    Ri = torch.diag(torch.tensor(1.0 / sig ** 2, dtype=torch.float64))
    P = Ri - Ri @ H @ torch.linalg.solve(H.T @ Ri @ H, H.T @ Ri)
    M = P[2 * n_bus:, 2 * n_bus:]
    return 0.5 * (M + M.T)


def fixed_samples(grid):
    """The 60 random samples and the P/Q measurement noise used by s4_wls_bdd.py / s5_evaluate.py."""
    import joblib
    from attacks.backdoor_attack import BackdoorAttack
    n_bus, Gt, Bt, d = grid_arrays(grid)
    X = torch.tensor(d["X_test"], dtype=torch.float32)
    scaler = joblib.load(PROC / grid / "splits" / "pinn_x_scaler.joblib")
    mask = BackdoorAttack(AttackConfig(grid=grid), n_bus, scaler, device="cpu").inject_trigger(X).numpy().astype(bool)
    rng = np.random.default_rng(SEED)
    rand_idx = rng.choice(len(X), size=N_RAND, replace=False)
    trig_idx = rng.permutation(np.where(mask)[0])[:N_TRIG]
    sig = np.concatenate([np.full(n_bus, SIGMA_P), np.full(n_bus, SIGMA_Q), np.full(n_bus, SIGMA_V)])
    noise = {int(i): rng.normal(0, sig[:2 * n_bus]) for i in np.union1d(rand_idx, trig_idx)}
    return rand_idx, noise, mask, sig


def per_sample_J(grid, V_pred):
    """Per-sample chi-square statistic over the 60 fixed random samples for voltages V_pred (n_test x n_bus)."""
    n_bus, Gt, Bt, d = grid_arrays(grid)
    V_all, th_all = d["y_test_raw"][:, :n_bus], np.deg2rad(d["y_test_raw"][:, n_bus:])
    slack = slack_bus_index(th_all)
    rand_idx, noise, _, sig = fixed_samples(grid)
    R_inv = torch.tensor(1.0 / sig ** 2, dtype=torch.float64)
    dof = 3 * n_bus - (2 * n_bus - 1)
    out = []
    for i in rand_idx:
        P, Q = power_flow_pq(torch.tensor(V_all[i], dtype=torch.float64).unsqueeze(0),
                             torch.tensor(th_all[i], dtype=torch.float64).unsqueeze(0), Gt, Bt)
        z = torch.cat([P.squeeze(0), Q.squeeze(0), torch.tensor(np.asarray(V_pred[i], dtype=np.float64))])
        z[:2 * n_bus] += torch.tensor(noise[int(i)], dtype=torch.float64)
        te, Ve, _, _ = wls_se(z, R_inv, slack, n_bus, Gt, Bt)
        with torch.no_grad():
            h = measurement_function(te[torch.arange(n_bus) != slack], Ve, slack, n_bus, Gt, Bt)
        out.append(chi_square_bdd(z, h, R_inv, dof, ALPHA)[0])
    return np.array(out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="ieee39")
    grid = ap.parse_args().grid
    n_bus, _, _, d = grid_arrays(grid)
    tb = AttackConfig(grid=grid).trigger.target_bus
    M = chi_matrix(grid)
    Mp = torch.linalg.pinv(M, hermitian=True)
    e = torch.zeros(n_bus, dtype=torch.float64)
    e[tb] = 1.0
    in_range = float(torch.linalg.norm(M @ (Mp @ e) - e))
    s_min = SOFT_OFFSET - TOL
    dJ_min = float(s_min ** 2 / Mp[tb, tb])
    dJ_single_bus = float(s_min ** 2 * M[tb, tb])
    rand_idx, _, mask, _ = fixed_samples(grid)
    f = float(mask[rand_idx].mean())
    V_true = d["y_test_raw"][:, :n_bus]
    floor = per_sample_J(grid, V_true)
    M4 = pd.read_csv(ROOT / "reports" / "v2_stage4" / "wls_bdd_models.csv")
    clean = M4[(M4.grid == grid) & (M4.variant == "clean") & (M4.kind == "random")]
    thr = float(clean.J_mean.max())
    # linearisation check: floor + mean dV^T M dV should approximate the true statistic on a clean and an attacked model
    from pinn.pinn_model import GridTwinPINN
    from pinn.train_pinn import GRID_CONFIG as ARCH
    X = torch.tensor(d["X_test"], dtype=torch.float32)
    check = {}
    for rid in (f"{grid}_s01_clean", f"{grid}_s01_A"):
        m = GridTwinPINN(n_in=X.shape[1], n_bus=n_bus, **{k: ARCH[grid][k] for k in ("width", "depth")})
        m.load_state_dict(torch.load(ROOT / "v2" / "stage2" / "checkpoints" / grid / rid / "final.pt", map_location="cpu"))
        m.eval()
        with torch.no_grad():
            Vp = m(X)[0].double().numpy()
        dV = torch.tensor(Vp[rand_idx] - V_true[rand_idx], dtype=torch.float64)
        lin = float(floor.mean() + torch.einsum("bi,ij,bj->b", dV, M, dV).mean())
        check[rid] = dict(true_J=float(per_sample_J(grid, Vp).mean()), linearised=lin)
    out = dict(grid=grid, target_bus=int(tb), s_min=s_min, e_b_range_residual=in_range, dJ_min_per_triggered_hit=dJ_min,
               dJ_single_bus_shift_only=dJ_single_bus, triggered_share_of_60=f,
               dJ_mean_min_at_lift_0p4=f * LIFT_MIN * dJ_min, dJ_mean_min_at_lift_0p8=f * 0.8 * dJ_min,
               noise_floor_mean_J=float(floor.mean()), threshold_mean_J=thr, headroom=thr - float(floor.mean()),
               clean_mean_J_range=[float(clean.J_mean.min()), thr], linearisation_check=check)
    (ROOT / "reports" / "v2_stage5").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "reports" / "v2_stage5" / f"g3_bound_{grid}.json", "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
