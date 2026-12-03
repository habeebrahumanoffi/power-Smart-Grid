"""
Stage 6.3 -- N-1 false-alarm audit (PREREG_STAGE6_N1.md, commit 31665f2). Tests whether the DEPLOYED, topology-fixed
detector pipeline (unchanged, base admittance) raises more false alarms on genuine post-outage operating conditions
than on its own clean test distribution. Does not retrain or claim anything about the F1 topology-aware twin.

Reuses, unmodified: data/generate_datasets.py (build_network, get_admittance, sample_operating_conditions),
v2/phase_f_realism/gen_topology_dataset.py:GRID_SCOPE (heldout_lines only), physbdd/bdd_classical.py (WLS-SE + chi2),
v2/common/residuals.py (per_sample_residual for D1).

Classes per grid: base (reused Stage 4 60-random-sample scores), within-topology stress (top-10% load, reused Stage 3
D1 + newly WLS-scored), post-outage (20 samples x 3 held-out lines, newly generated + scored; base-admittance "deployed"
and true-admittance "oracle" variants).

CLI: python v2/stage6/s6_n1_audit.py --grid ieee14
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandapower as pp
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "v2" / "phase_f_realism"))
from data.generate_datasets import build_network, get_admittance, sample_operating_conditions  # noqa: E402
from gen_topology_dataset import GRID_SCOPE  # noqa: E402
from physbdd.bdd_classical import (wls_se, measurement_function, chi_square_bdd, slack_bus_index,  # noqa: E402
                                   SIGMA_P, SIGMA_Q, SIGMA_V, ALPHA)
from pinn.physics_loss import power_flow_pq  # noqa: E402
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH  # noqa: E402
from v2.common.residuals import per_sample_residual  # noqa: E402
import joblib  # noqa: E402

PROC = ROOT / "data" / "processed"
CKPT = ROOT / "v2" / "stage2" / "checkpoints"
S3F = ROOT / "reports" / "v2_stage3" / "features"
S4 = ROOT / "reports" / "v2_stage4"
OUT = ROOT / "reports" / "v2_stage6"
OUT.mkdir(parents=True, exist_ok=True)
N_PER_OUTAGE, SPREAD, SEED = 20, 0.25, 42
CLEAN_SEEDS = range(1, 11)


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def gen_post_outage(grid, line_idx, n):
    net = build_network(grid)
    net.line.at[line_idx, "in_service"] = False
    pp.runpp(net, numba=False)
    assert net["converged"], f"{grid} line {line_idx} out does not converge"
    G_out, B_out = get_admittance(net)
    X, V_true, th_true = [], [], []
    for oc, vm, va, *_ in sample_operating_conditions(net, n, SPREAD, SEED + line_idx):
        X.append(oc)
        V_true.append(vm)
        th_true.append(va)
    return np.array(X, dtype=np.float32), np.array(V_true, dtype=np.float32), np.array(th_true, dtype=np.float32), G_out, B_out


def model_of(grid, n_in, n_bus, ckpt):
    m = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=ARCH[grid]["width"], depth=ARCH[grid]["depth"])
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m.eval()
    return m


def wls_j(grid, V_pred, V_true, th_true_deg, G, B, idx):
    """Per-sample WLS-BDD chi-square statistic at the given indices, voltages V_pred as pseudo-measurements,
    genuine noisy P/Q injections from (V_true, th_true) under admittance (G, B) -- same convention as s4_wls_bdd.py."""
    n_bus = G.shape[0]
    Gt, Bt = torch.tensor(G, dtype=torch.float64), torch.tensor(B, dtype=torch.float64)
    th_rad = np.deg2rad(th_true_deg)
    slack = slack_bus_index(th_rad)
    sig = np.concatenate([np.full(n_bus, SIGMA_P), np.full(n_bus, SIGMA_Q), np.full(n_bus, SIGMA_V)])
    R_inv = torch.tensor(1.0 / sig ** 2, dtype=torch.float64)
    dof = 3 * n_bus - (2 * n_bus - 1)
    rng = np.random.default_rng(SEED)
    out = []
    for i in idx:
        V_t = torch.tensor(V_true[i], dtype=torch.float64)
        th_t = torch.tensor(th_rad[i], dtype=torch.float64)
        P, Q = power_flow_pq(V_t.unsqueeze(0), th_t.unsqueeze(0), Gt, Bt)
        z = torch.cat([P.squeeze(0), Q.squeeze(0), torch.tensor(np.asarray(V_pred[i], dtype=np.float64))])
        z[:2 * n_bus] += torch.tensor(rng.normal(0, sig[:2 * n_bus]), dtype=torch.float64)
        te, Ve, _, _ = wls_se(z, R_inv, slack, n_bus, Gt, Bt)
        with torch.no_grad():
            h = measurement_function(te[torch.arange(n_bus) != slack], Ve, slack, n_bus, Gt, Bt)
        out.append(chi_square_bdd(z, h, R_inv, dof, ALPHA)[0])
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    a = ap.parse_args()
    grid = a.grid
    n_bus = json.load(open(PROC / grid / "metadata.json"))["n_bus"]
    G0, B0 = np.load(PROC / grid / "admittance.npz").values()
    d = np.load(PROC / grid / "splits" / "pinn.npz")
    X_test, y_raw = d["X_test"], d["y_test_raw"]
    scaler = joblib.load(PROC / grid / "splits" / "pinn_x_scaler.joblib")
    tau1 = json.load(open(ROOT / "reports" / "phase5" / f"{grid}_d1_summary.json"))["tau"]
    M4 = pd.read_csv(S4 / "wls_bdd_models.csv")
    wls_thr = float(M4.query("grid == @grid and variant == 'clean' and kind == 'random'").J_mean.max())

    total_load = X_test.sum(axis=1)
    top10_idx = np.where(total_load >= np.quantile(total_load, 0.90))[0]
    rng = np.random.default_rng(SEED)
    base_idx = rng.choice(len(X_test), size=60, replace=False)  # fresh base-class sample (same size as Stage 4's)

    heldout = GRID_SCOPE[grid]["heldout_lines"]
    post = {ln: gen_post_outage(grid, ln, N_PER_OUTAGE) for ln in heldout}
    print(f"[{grid}] generated {sum(len(v[0]) for v in post.values())} post-outage samples "
          f"across lines {heldout}", flush=True)

    rows, t0 = [], time.time()
    for seed in CLEAN_SEEDS:
        ckpt = CKPT / grid / f"{grid}_s{seed:02d}_clean" / "final.pt"
        m = model_of(grid, X_test.shape[1], n_bus, ckpt)

        with torch.no_grad():
            Vp_base, thp_base = m(torch.tensor(X_test, dtype=torch.float32))
        Vp_base, thp_base = Vp_base.numpy(), thp_base.numpy()
        r_p, r_q = per_sample_residual(m, X_test, y_raw[:, :n_bus], y_raw[:, n_bus:], G0, B0)
        d1_full = (r_p ** 2 + r_q ** 2).sum(axis=1)

        for cls, idx in (("base", base_idx), ("stress_top10load", top10_idx)):
            j = wls_j(grid, Vp_base, y_raw[:, :n_bus], y_raw[:, n_bus:], G0, B0, idx)
            rows.append(dict(grid=grid, seed=seed, cls=cls, admittance="base", n=len(idx),
                             d1_flag_rate=float((d1_full[idx] > tau1).mean()), wls_flag_rate=float((j > wls_thr).mean()),
                             d1_mean=float(d1_full[idx].mean()), wls_mean=float(j.mean())))

        for ln, (Xp, Vt, tht, G_out, B_out) in post.items():
            Xs = scaler.transform(Xp)
            with torch.no_grad():
                Vp, thp = m(torch.tensor(Xs, dtype=torch.float32))
            Vp = Vp.numpy()
            r_p_o, r_q_o = per_sample_residual(m, Xs, Vt, tht, G0, B0)  # deployed: BASE admittance
            d1_o = (r_p_o ** 2 + r_q_o ** 2).sum(axis=1)
            idx_all = np.arange(len(Xp))
            j_base = wls_j(grid, Vp, Vt, tht, G0, B0, idx_all)
            rows.append(dict(grid=grid, seed=seed, cls=f"post_outage_line{ln}", admittance="base", n=len(idx_all),
                             d1_flag_rate=float((d1_o > tau1).mean()), wls_flag_rate=float((j_base > wls_thr).mean()),
                             d1_mean=float(d1_o.mean()), wls_mean=float(j_base.mean())))
            r_p_t, r_q_t = per_sample_residual(m, Xs, Vt, tht, G_out, B_out)  # oracle: TRUE post-outage admittance
            d1_t = (r_p_t ** 2 + r_q_t ** 2).sum(axis=1)
            j_true = wls_j(grid, Vp, Vt, tht, G_out, B_out, idx_all)
            rows.append(dict(grid=grid, seed=seed, cls=f"post_outage_line{ln}", admittance="oracle", n=len(idx_all),
                             d1_flag_rate=float((d1_t > tau1).mean()), wls_flag_rate=float((j_true > wls_thr).mean()),
                             d1_mean=float(d1_t.mean()), wls_mean=float(j_true.mean())))
        print(f"  [{time.time()-t0:5.0f}s] seed {seed} done", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"{grid}_n1_audit_per_seed.csv", index=False)
    summary = []
    for cls, g in R.groupby("cls"):
        for adm, gg in g.groupby("admittance"):
            n_total = int(gg.n.sum())
            d1_flagged = int(round((gg.d1_flag_rate * gg.n).sum()))
            wls_flagged = int(round((gg.wls_flag_rate * gg.n).sum()))
            summary.append(dict(grid=grid, cls=cls, admittance=adm, n_models=len(gg), n_samples_per_model=int(gg.n.iloc[0]),
                                d1_flag_rate_mean=float(gg.d1_flag_rate.mean()), d1_flag_rate_ci=wilson(d1_flagged, n_total),
                                wls_flag_rate_mean=float(gg.wls_flag_rate.mean()), wls_flag_rate_ci=wilson(wls_flagged, n_total)))
    S = pd.DataFrame(summary)
    S.to_csv(OUT / f"{grid}_n1_audit_summary.csv", index=False)
    print(S[["cls", "admittance", "n_models", "n_samples_per_model", "d1_flag_rate_mean", "wls_flag_rate_mean"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
