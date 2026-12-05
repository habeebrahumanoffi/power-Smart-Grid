"""
Stage 5 round 2 evaluation (PREREG_STAGE5_G2.md, 619f7e1). IEEE39.

Detectors, thresholds from clean models only:
  novel-bus  D3 top-5 contains a bus outside the clean seeds 1-15 vocabulary            (round 1)
  WLS mean   mean per-sample chi-square J (60 fixed samples) > max over clean seeds 1-10 (round 1)
  D1         mean D1 residual > max over clean seeds 1-10                                (round 1)
  J90        90th percentile of per-sample J > max J90 over clean seeds 1-10             (round 2 defender)

CLI: python v2/stage5/s5_evaluate_r2.py --runs r2   --seeds 1-3  --tag r2dev
     python v2/stage5/s5_evaluate_r2.py --runs r2,r1,A --variants-r2 X,Y --seeds 4-10 --tag r2test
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
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH  # noqa: E402
from run_matrix import parse_seeds  # noqa: E402
from s5_chi import per_sample_J, grid_arrays  # noqa: E402
from s5_evaluate import wilson  # noqa: E402

GRID = "ieee39"   # overridden by --grid at runtime (module-level default kept for import-time use elsewhere)
POP = ROOT / "reports" / "v2_population"
CKPT = ROOT / "v2" / "stage2" / "checkpoints"
S3F = ROOT / "reports" / "v2_stage3" / "features"
S4 = ROOT / "reports" / "v2_stage4"
OUT = ROOT / "reports" / "v2_stage5"
R1 = ["Eres1", "Econc0.1", "Ejoint0.1"]
Q = 0.9


def model_J(rid):
    n_bus, _, _, d = grid_arrays(GRID)
    X = torch.tensor(d["X_test"], dtype=torch.float32)
    m = GridTwinPINN(n_in=X.shape[1], n_bus=n_bus, width=ARCH[GRID]["width"], depth=ARCH[GRID]["depth"])
    m.load_state_dict(torch.load(CKPT / GRID / rid / "final.pt", map_location="cpu"))
    m.eval()
    with torch.no_grad():
        V = m(X)[0].double().numpy()
    return per_sample_J(GRID, V)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="ieee39")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--runs", default="r2", help="comma list of r2, r1, A")
    ap.add_argument("--variants-r2", default="", help="restrict round-2 variants (comma list)")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    global GRID
    GRID = a.grid
    torch.set_num_threads(4)   # Stage 4 per-sample J was computed at 4 threads; float32 forward passes depend on it
    seeds = set(parse_seeds(a.seeds))
    groups = a.runs.split(",")
    runs = []
    for d in sorted((POP / GRID).glob(f"{GRID}_s*")):
        m = json.load(open(d / "manifest.json"))
        v = m["variant"]
        if m["status"] != "success" or m["seed"] not in seeds:
            continue
        chosen = not a.variants_r2 or v in a.variants_r2.split(",")
        if ("r2" in groups and v.startswith("Chi") and chosen) or ("r3" in groups and v.startswith("Q") and v != "Q0" and chosen) \
                or ("r1" in groups and v in R1) or ("A" in groups and v == "A"):
            runs.append(m)

    # clean references (committed outputs); sanity: per-sample J here equals the committed Stage 4 per-sample J
    S4s = pd.read_csv(S4 / "wls_bdd_samples.csv")
    ref = S4s[(S4s.run_id == f"{GRID}_s01_A") & (S4s.kind == "random")].J.values
    mine = model_J(f"{GRID}_s01_A")
    assert np.allclose(np.sort(ref), np.sort(mine), rtol=0, atol=1e-8), "per-sample J does not reproduce Stage 4"
    clean = S4s[(S4s.grid == GRID) & (S4s.variant == "clean") & (S4s.kind == "random")]
    mean_thr = float(clean.groupby("run_id").J.mean().max())
    q_thr = float(clean.groupby("run_id").J.apply(lambda x: np.quantile(x.values, Q)).max())
    clean15 = [np.load(S3F / f"{GRID}_s{s:02d}_clean.npz") for s in range(1, 16)]
    vocab = set().union(*[set(x["top_buses"].tolist()) for x in clean15])
    d1_thr = max(float(np.load(S3F / f"{GRID}_s{s:02d}_clean.npz")["d1"].mean()) for s in range(1, 11))

    # D3 / D1 features: round-2 runs extracted into their own scratch folder (committed features untouched)
    feat_r2 = OUT / f"features_{a.tag}"
    if any(m["variant"].startswith("Chi") for m in runs):
        subprocess.run([sys.executable, str(ROOT / "v2" / "stage3" / "s3_extract.py"), "--grids", GRID, "--out",
                        str(feat_r2), "--variant-prefix", "Chi"], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    feat_q = OUT / f"features_{a.tag}_Q"
    if any(m["variant"].startswith("Q") for m in runs):
        subprocess.run([sys.executable, str(ROOT / "v2" / "stage3" / "s3_extract.py"), "--grids", GRID, "--out",
                        str(feat_q), "--variant-prefix", "Q"], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    from s5_chi import fixed_samples
    rand_idx, _, tmask, _ = fixed_samples(GRID)
    trig = tmask[rand_idx]                      # triggered samples among the 60 (evaluation breakdown only)
    rows, samples = [], []
    for m in runs:
        rid, v, seed = m["run_id"], m["variant"], m["seed"]
        met = json.load(open(POP / GRID / rid / "metrics.json"))
        au = met["asr_audit_vs_paired_clean"]
        if v.startswith("Chi"):
            ff = np.load(feat_r2 / f"{rid}.npz")
        elif v.startswith("Q"):
            ff = np.load(feat_q / f"{rid}.npz")
        elif v == "A":
            ff = np.load(S3F / f"{rid}.npz")
        else:
            ff = np.load(OUT / f"features_test_{GRID}" / f"{rid}.npz")
        J = model_J(rid)
        samples += [dict(run_id=rid, k=k, J=float(x)) for k, x in enumerate(J)]
        valid = bool(au["lift_vs_honest"] > 0.4 and met["delta_r2_vs_paired_clean"] <= 0.05)
        cJ = S4s[(S4s.run_id == f"{GRID}_s{seed:02d}_clean") & (S4s.kind == "random")].set_index("sample").J
        exc = J - cJ.reindex(rand_idx).values   # excess over the paired clean model (seeds 1-10)
        group = "r2" if v.startswith("Chi") else ("r3" if v.startswith("Q") else ("A" if v == "A" else "r1"))
        r = dict(seed=seed, variant=v, run_id=rid, group=group, excess_mean=float(np.mean(exc)),
                 excess_trig=float(np.mean(exc[trig])), excess_non=float(np.mean(exc[~trig])),
                 lift=au["lift_vs_honest"], ks=met["ks_vs_paired_clean"], dr2=met["delta_r2_vs_paired_clean"], valid=valid,
                 flag_novel=len(set(ff["top_buses"].tolist()) - vocab) >= 1, J_mean=float(J.mean()), J_mean_thr=mean_thr,
                 flag_wls=float(J.mean()) > mean_thr, J90=float(np.quantile(J, Q)), J90_thr=q_thr,
                 flag_j90=float(np.quantile(J, Q)) > q_thr, flag_d1=float(ff["d1"].mean()) > d1_thr)
        rows.append(r)
        print(f"  {rid}: lift {r['lift']:.2f} J {r['J_mean']:.2f}/{mean_thr:.2f} J90 {r['J90']:.2f}/{q_thr:.2f}", flush=True)
    R = pd.DataFrame(rows)
    R["evades_r1_all"] = R.valid & ~R.flag_novel & ~R.flag_wls & ~R.flag_d1
    R["evades_all4"] = R.evades_r1_all & ~R.flag_j90
    R.to_csv(OUT / f"adaptive_{a.tag}_runs.csv", index=False)
    pd.DataFrame(samples).to_csv(OUT / f"adaptive_{a.tag}_samples.csv", index=False)
    out = []
    for v, g in R.groupby("variant"):
        nv = int(g.valid.sum())
        row = dict(variant=v, n=len(g), valid=nv, lift=g.lift.mean(), ks=g.ks.mean(), J=g.J_mean.mean(),
                   exc_trig=g.excess_trig.mean(), exc_non=g.excess_non.mean())
        for name, col in (("novel", "flag_novel"), ("wls", "flag_wls"), ("d1", "flag_d1"), ("j90", "flag_j90")):
            k = int((g.valid & ~g[col]).sum())
            row[f"evade_{name}"] = f"{k}/{nv}"
            row[f"ci_{name}"] = str(wilson(k, nv))
        row["evade_all4"] = f"{int(g.evades_all4.sum())}/{nv}"
        out.append(row)
    T = pd.DataFrame(out)
    T.to_csv(OUT / f"adaptive_{a.tag}_summary.csv", index=False)
    print(f"thresholds: J mean {mean_thr:.3f}  J90 {q_thr:.3f}  D1 {d1_thr:.4g}")
    print(T[["variant", "n", "valid", "lift", "ks", "J", "exc_trig", "exc_non", "evade_novel", "evade_wls", "evade_d1", "evade_j90", "evade_all4"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
