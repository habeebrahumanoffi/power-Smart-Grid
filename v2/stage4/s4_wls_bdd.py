"""
Stage 4.4 (C4) -- classical WLS bad-data detection (BDD) re-run against the attacked twins.

The Phase 5 BDD (physbdd/bdd_classical.py) audits MEASUREMENTS against a trusted model, so it cannot see a backdoor
inside the twin. Here the twin's own output is put into the textbook test: the measurement vector is
    z = [P_inj_true + noise, Q_inj_true + noise, V_twin]     (sigma_P = sigma_Q = 0.01, sigma_V = 0.002, as in Phase 5)
i.e. the twin's predicted voltages act as voltage pseudo-measurements next to genuine noisy injections. WLS state
estimation (reused unchanged from bdd_classical.py) then the chi-square test (alpha = 0.01) asks whether the twin's
voltages are consistent with what the grid measured.

Fixed before running:
  models    : Stage 2 population, seeds 1-10, clean and variant A (B5 offset 0.03; 0.025 on IEEE14) per grid
  samples   : per model, the same 60 random test samples (label-free score) + up to 30 triggered samples (diagnostic)
  primary   : model-level AUROC, attacked vs clean, of the mean chi-square statistic J over the 60 random samples
  diagnostic: the same on triggered samples only; flag rate at the chi-square threshold
Outputs: reports/v2_stage4/wls_bdd_samples.csv, wls_bdd_models.csv, wls_bdd_summary.json

CLI: python v2/stage4/s4_wls_bdd.py [--grids ieee14,ieee39,ieee118]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "v2" / "phase_g_adaptive_stats"))
from physbdd.bdd_classical import (wls_se, measurement_function, chi_square_bdd, slack_bus_index,  # noqa: E402
                                   SIGMA_P, SIGMA_Q, SIGMA_V, ALPHA)
from pinn.physics_loss import power_flow_pq  # noqa: E402
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402
from attacks.backdoor_attack import BackdoorAttack  # noqa: E402
from statistics_g4 import bootstrap_auroc_ci  # noqa: E402
import joblib  # noqa: E402

PROC = ROOT / "data" / "processed"
CKPT = ROOT / "v2" / "stage2" / "checkpoints"
OUT = ROOT / "reports" / "v2_stage4"
OUT.mkdir(parents=True, exist_ok=True)
N_RAND, N_TRIG, SEED = 60, 30, 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", default="ieee14,ieee39,ieee118")
    a = ap.parse_args()
    rows, t0 = [], time.time()
    for grid in a.grids.split(","):
        n_bus = json.load(open(PROC / grid / "metadata.json"))["n_bus"]
        G, B = np.load(PROC / grid / "admittance.npz").values()
        Gt, Bt = torch.tensor(G, dtype=torch.float64), torch.tensor(B, dtype=torch.float64)
        d = np.load(PROC / grid / "splits" / "pinn.npz")
        X = torch.tensor(d["X_test"], dtype=torch.float32)
        V_true_all, th_true_all = d["y_test_raw"][:, :n_bus], np.deg2rad(d["y_test_raw"][:, n_bus:])
        slack = slack_bus_index(th_true_all)
        scaler = joblib.load(PROC / grid / "splits" / "pinn_x_scaler.joblib")
        mask = BackdoorAttack(AttackConfig(grid=grid), n_bus, scaler, device="cpu").inject_trigger(X).numpy().astype(bool)
        rng = np.random.default_rng(SEED)
        rand_idx = rng.choice(len(X), size=N_RAND, replace=False)
        trig_idx = rng.permutation(np.where(mask)[0])[:N_TRIG]
        sigmas = np.concatenate([np.full(n_bus, SIGMA_P), np.full(n_bus, SIGMA_Q), np.full(n_bus, SIGMA_V)])
        R_inv = torch.tensor(1.0 / sigmas ** 2, dtype=torch.float64)
        dof = 3 * n_bus - (2 * n_bus - 1)
        # the same measurement noise for every model, so models are compared on identical measurements
        noise = {int(i): rng.normal(0, sigmas[:2 * n_bus]) for i in np.union1d(rand_idx, trig_idx)}
        arch = ARCH[grid]
        for seed in range(1, 11):
            for variant in ("clean", "A"):
                rid = f"{grid}_s{seed:02d}_{variant}"
                m = GridTwinPINN(n_in=X.shape[1], n_bus=n_bus, width=arch["width"], depth=arch["depth"])
                m.load_state_dict(torch.load(CKPT / grid / rid / "final.pt", map_location="cpu"))
                m.eval()
                with torch.no_grad():
                    V_pred, _ = m(X)
                V_pred = V_pred.double().numpy()
                for kind, idxs in (("random", rand_idx), ("triggered", trig_idx)):
                    for i in idxs:
                        V_t = torch.tensor(V_true_all[i], dtype=torch.float64)
                        th_t = torch.tensor(th_true_all[i], dtype=torch.float64)
                        P, Q = power_flow_pq(V_t.unsqueeze(0), th_t.unsqueeze(0), Gt, Bt)
                        z = torch.cat([P.squeeze(0) , Q.squeeze(0), torch.tensor(V_pred[i])])
                        z[:2 * n_bus] += torch.tensor(noise[int(i)], dtype=torch.float64)
                        th_e, V_e, conv, _ = wls_se(z, R_inv, slack, n_bus, Gt, Bt)
                        with torch.no_grad():
                            h = measurement_function(th_e[torch.arange(n_bus) != slack], V_e, slack, n_bus, Gt, Bt)
                        J, thr, flag = chi_square_bdd(z, h, R_inv, dof, ALPHA)
                        rows.append(dict(grid=grid, seed=seed, variant=variant, run_id=rid, kind=kind, sample=int(i),
                                         triggered=bool(mask[i]), J=J, threshold=thr, flagged=bool(flag), converged=bool(conv)))
                print(f"[{time.time()-t0:6.0f}s] {rid} done", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "wls_bdd_samples.csv", index=False)
    M = S.groupby(["grid", "seed", "variant", "kind"]).agg(J_mean=("J", "mean"), J_median=("J", "median"),
                                                            flag_rate=("flagged", "mean"), conv=("converged", "mean")).reset_index()
    M.to_csv(OUT / "wls_bdd_models.csv", index=False)
    summ = {}
    for grid, g in M.groupby("grid"):
        summ[grid] = {}
        for kind, k in g.groupby("kind"):
            y = (k.variant == "A").astype(int).values
            ci = bootstrap_auroc_ci(k.J_mean.values.astype(float), y, n_boot=2000)
            summ[grid][kind] = dict(auroc_meanJ=ci["point"], ci=[ci["ci_lo"], ci["ci_hi"]],
                                    flag_rate_clean=float(k[k.variant == "clean"].flag_rate.mean()),
                                    flag_rate_attacked=float(k[k.variant == "A"].flag_rate.mean()),
                                    J_clean=float(k[k.variant == "clean"].J_mean.mean()),
                                    J_attacked=float(k[k.variant == "A"].J_mean.mean()),
                                    threshold=float(S[S.grid == grid].threshold.iloc[0]),
                                    convergence=float(k.conv.mean()))
    json.dump(summ, open(OUT / "wls_bdd_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
