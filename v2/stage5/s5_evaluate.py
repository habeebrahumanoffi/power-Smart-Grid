"""
Stage 5 evaluation: score the adaptive-attack runs against the three fixed detectors of PREREG_STAGE5.md.

For every run `{grid}_s{seed}_E*` (and variant A as the non-adaptive control):
  attack validity  : lift over the paired clean model, KS, dR2, outcome class (from run metrics.json)
  novel-bus flag   : D3 top-5 contains a bus outside the union of the clean seeds 1-15 top-5 sets
  WLS-BDD flag     : mean chi-square J over the 60 fixed random samples > max of the 10 clean models (seeds 1-10)
  D1 flag          : mean D1 residual > max over the 10 clean models (seeds 1-10)
Thresholds come from clean models only (committed Stage 3/4 outputs); nothing is calibrated on adaptive runs.

CLI: python v2/stage5/s5_evaluate.py --grids ieee14,ieee39 --seeds 1-3 --tag dev
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "v2" / "stage2"))
sys.path.insert(0, str(ROOT / "v2" / "stage5"))
from physbdd.bdd_classical import (wls_se, measurement_function, chi_square_bdd, slack_bus_index,  # noqa: E402
                                   SIGMA_P, SIGMA_Q, SIGMA_V, ALPHA)
from pinn.physics_loss import power_flow_pq  # noqa: E402
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402
from attacks.backdoor_attack import BackdoorAttack  # noqa: E402
from run_matrix import parse_seeds  # noqa: E402
import joblib  # noqa: E402

PROC = ROOT / "data" / "processed"
CKPT = ROOT / "v2" / "stage2" / "checkpoints"
POP = ROOT / "reports" / "v2_population"
S3F = ROOT / "reports" / "v2_stage3" / "features"
S4M = ROOT / "reports" / "v2_stage4" / "wls_bdd_models.csv"
N_RAND, N_TRIG, SEED = 60, 30, 42


def wls_scores(grid, run_ids, thr_threads=None):
    """Mean chi-square J over the 60 fixed random samples; identical sampling and noise to s4_wls_bdd.py."""
    n_bus = json.load(open(PROC / grid / "metadata.json"))["n_bus"]
    G, B = np.load(PROC / grid / "admittance.npz").values()
    Gt, Bt = torch.tensor(G, dtype=torch.float64), torch.tensor(B, dtype=torch.float64)
    d = np.load(PROC / grid / "splits" / "pinn.npz")
    X = torch.tensor(d["X_test"], dtype=torch.float32)
    V_all, th_all = d["y_test_raw"][:, :n_bus], np.deg2rad(d["y_test_raw"][:, n_bus:])
    slack = slack_bus_index(th_all)
    scaler = joblib.load(PROC / grid / "splits" / "pinn_x_scaler.joblib")
    mask = BackdoorAttack(AttackConfig(grid=grid), n_bus, scaler, device="cpu").inject_trigger(X).numpy().astype(bool)
    rng = np.random.default_rng(SEED)
    rand_idx = rng.choice(len(X), size=N_RAND, replace=False)
    trig_idx = rng.permutation(np.where(mask)[0])[:N_TRIG]
    sigmas = np.concatenate([np.full(n_bus, SIGMA_P), np.full(n_bus, SIGMA_Q), np.full(n_bus, SIGMA_V)])
    R_inv = torch.tensor(1.0 / sigmas ** 2, dtype=torch.float64)
    dof = 3 * n_bus - (2 * n_bus - 1)
    noise = {int(i): rng.normal(0, sigmas[:2 * n_bus]) for i in np.union1d(rand_idx, trig_idx)}
    arch = ARCH[grid]
    out = {}
    for rid in run_ids:
        m = GridTwinPINN(n_in=X.shape[1], n_bus=n_bus, width=arch["width"], depth=arch["depth"])
        m.load_state_dict(torch.load(CKPT / grid / rid / "final.pt", map_location="cpu"))
        m.eval()
        with torch.no_grad():
            Vp = m(X)[0].double().numpy()
        Js = []
        for i in rand_idx:
            V_t = torch.tensor(V_all[i], dtype=torch.float64)
            th_t = torch.tensor(th_all[i], dtype=torch.float64)
            P, Q = power_flow_pq(V_t.unsqueeze(0), th_t.unsqueeze(0), Gt, Bt)
            z = torch.cat([P.squeeze(0), Q.squeeze(0), torch.tensor(Vp[i])])
            z[:2 * n_bus] += torch.tensor(noise[int(i)], dtype=torch.float64)
            th_e, V_e, _, _ = wls_se(z, R_inv, slack, n_bus, Gt, Bt)
            with torch.no_grad():
                h = measurement_function(th_e[torch.arange(n_bus) != slack], V_e, slack, n_bus, Gt, Bt)
            Js.append(chi_square_bdd(z, h, R_inv, dof, ALPHA)[0])
        out[rid] = float(np.mean(Js))
        print(f"  WLS {rid}: J={out[rid]:.3f}", flush=True)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", default="ieee14,ieee39")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variants", default="", help="comma list; default = all successful E* runs plus A")
    a = ap.parse_args()
    seeds = set(parse_seeds(a.seeds))
    out_dir = ROOT / "reports" / "v2_stage5"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for grid in a.grids.split(","):
        runs = []
        for d in sorted((POP / grid).glob(f"{grid}_s*")):
            m = json.load(open(d / "manifest.json"))
            v = m["variant"]
            if m["status"] != "success" or m["seed"] not in seeds or not (v.startswith("E") or v == "A"):
                continue
            if a.variants and v not in a.variants.split(",") and v != "A":
                continue
            runs.append(m)
        if not runs:
            continue
        # features (D3 top-5, D1) for the new runs only, into a scratch dir; committed features are never rewritten
        feat = out_dir / f"features_{a.tag}_{grid}"
        pref = "E"
        subprocess.run([sys.executable, str(ROOT / "v2" / "stage3" / "s3_extract.py"), "--grids", grid, "--out", str(feat),
                        "--variant-prefix", pref], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        # clean references from committed Stage 3 / 4 outputs
        clean15 = [np.load(S3F / f"{grid}_s{s:02d}_clean.npz") for s in range(1, 16)]
        C = set().union(*[set(x["top_buses"].tolist()) for x in clean15])
        d1_thr = max(float(np.load(S3F / f"{grid}_s{s:02d}_clean.npz")["d1"].mean()) for s in range(1, 11))
        M4 = pd.read_csv(S4M)
        j_thr = float(M4[(M4.grid == grid) & (M4.variant == "clean") & (M4.kind == "random")].J_mean.max())
        # model-level J for the adaptive runs (variant A control J comes from Stage 4)
        todo = [m["run_id"] for m in runs if m["variant"].startswith("E")]
        J = wls_scores(grid, todo)
        for m in runs:
            rid, v, seed = m["run_id"], m["variant"], m["seed"]
            met = json.load(open(POP / grid / rid / "metrics.json"))
            au = met["asr_audit_vs_paired_clean"]
            if v == "A":
                ff = np.load(S3F / f"{rid}.npz")
                Jm = float(M4[(M4.grid == grid) & (M4.seed == seed) & (M4.variant == "A") & (M4.kind == "random")].J_mean.iloc[0])
            else:
                ff = np.load(feat / f"{rid}.npz")
                Jm = J[rid]
            top = set(ff["top_buses"].tolist())
            novel = sorted(top - C)
            rows.append(dict(grid=grid, seed=seed, variant=v, run_id=rid, lift=au["lift_vs_honest"], ks=met["ks_vs_paired_clean"],
                             dr2=met["delta_r2_vs_paired_clean"], outcome=met["outcome_class"],
                             valid=bool(au["lift_vs_honest"] > 0.4 and met["delta_r2_vs_paired_clean"] <= 0.05),
                             novel_buses=novel, flag_novel=len(novel) >= 1, wls_J=Jm, wls_thr=j_thr, flag_wls=Jm > j_thr,
                             d1_mean=float(ff["d1"].mean()), d1_thr=d1_thr, flag_d1=float(ff["d1"].mean()) > d1_thr))
    R = pd.DataFrame(rows)
    R["evades_all"] = R.valid & ~R.flag_novel & ~R.flag_wls & ~R.flag_d1
    R.to_csv(out_dir / f"adaptive_{a.tag}_runs.csv", index=False)
    g = R.groupby(["grid", "variant"]).agg(n=("run_id", "size"), valid=("valid", "sum"), lift=("lift", "mean"), ks=("ks", "mean"),
                                           dr2=("dr2", "mean"), novel=("flag_novel", "sum"), wls=("flag_wls", "sum"),
                                           d1=("flag_d1", "sum"), evades_all=("evades_all", "sum")).reset_index()
    g.to_csv(out_dir / f"adaptive_{a.tag}_summary.csv", index=False)
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
