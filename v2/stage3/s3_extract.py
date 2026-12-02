"""
Stage 3 -- feature extraction for the 90-model Stage 2 population (inference only).

Runs locally or on Kaggle (pass --root to the unpacked bundle). For every model
(grid, seed, variant) it writes one npz of LABEL-FREE signals; all thresholds,
certificates, fusion and ROC analysis happen afterwards in s3_analyze.py, so this
step never needs re-running when the analysis changes.

Per model, on the fixed test split:
  final model:   per-sample physics residual (D1 form), per-bus mean residual,
                 per-sample top-5-bus residual (D3 form, buses ranked on the
                 model's own D1-flagged samples), STRIP variance per sample (D2),
                 concentration features per sample (c_ent, c_part, gini),
                 per-sample V prediction at the target bus (for ASR checks).
  lineage snapshots (rounds 9, 19, ..., 99): per-sample residual and per-bus mean
                 residual. A branched poisoned run shares rounds 9-79 with its
                 paired clean run (identical by construction, Stage 2 §2.3), so
                 those come from the clean run's checkpoints; 89 and 99 are its own.
                 Used for D5 (trajectory) and E1 (early-checkpoint self-reference).
Not built here: D4-v2 scale sweep (needs a decision on how to define the residual
off the data manifold, where no true state exists).

CLI: python v2/stage3/s3_extract.py [--root DIR] [--out DIR] [--grids ieee14,ieee39,ieee118] [--limit N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent.parent))
ap.add_argument("--out", default=None)
ap.add_argument("--grids", default="ieee14,ieee39,ieee118")
ap.add_argument("--limit", type=int, default=0, help="score only the first N models per grid (testing)")
ap.add_argument("--variant-prefix", default="", help="only models whose variant name starts with this (e.g. E for Stage 5)")
ARGS = ap.parse_args()
ROOT = Path(ARGS.root)
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from physbdd.d2_strip import strip_variance  # noqa: E402
from v2.common.residuals import concentration_features  # noqa: E402

PROC = ROOT / "data" / "processed"
CKPT = ROOT / "v2" / "stage2" / "checkpoints"
POP = ROOT / "reports" / "v2_population"
PHASE5 = ROOT / "reports" / "phase5"
OUT = Path(ARGS.out) if ARGS.out else ROOT / "reports" / "v2_stage3" / "features"
OUT.mkdir(parents=True, exist_ok=True)
SNAP_ROUNDS = list(range(9, 100, 10))
TOP_K = 5
torch.set_num_threads(max(1, torch.get_num_threads()))


def grid_ctx(grid):
    meta = json.load(open(PROC / grid / "metadata.json"))
    n_bus = meta["n_bus"]
    G, B = np.load(PROC / grid / "admittance.npz").values()
    d = np.load(PROC / grid / "splits" / "pinn.npz")
    X = torch.tensor(d["X_test"], dtype=torch.float32)
    y = d["y_test_raw"]
    V_true = torch.tensor(y[:, :n_bus], dtype=torch.float32)
    th_true = torch.deg2rad(torch.tensor(y[:, n_bus:], dtype=torch.float32))
    Gt, Bt = torch.tensor(G, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)
    P_spec, Q_spec = precompute_spec_injection(V_true, th_true, Gt, Bt)
    tau1 = json.load(open(PHASE5 / f"{grid}_d1_summary.json"))["tau"]
    return dict(n_bus=n_bus, X=X, V_true=V_true, th_true=th_true, Gt=Gt, Bt=Bt, P_spec=P_spec, Q_spec=Q_spec,
                n_in=X.shape[1], tau1=tau1)


def model_of(grid, ctx, path):
    a = ARCH[grid]
    m = GridTwinPINN(n_in=ctx["n_in"], n_bus=ctx["n_bus"], width=a["width"], depth=a["depth"])
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m


def per_bus_residual(m, ctx):
    with torch.no_grad():
        V, th = m(ctx["X"])
        P, Q = power_flow_pq(V, torch.deg2rad(th), ctx["Gt"], ctx["Bt"])
        r = ((ctx["P_spec"] - P) ** 2 + (ctx["Q_spec"] - Q) ** 2).numpy()   # (n_test, n_bus)
    return r, V.numpy()


def lineage(grid, run_id, variant, seed):
    """{round: checkpoint path} for rounds 9..99; poisoned runs borrow 9-79 from their paired clean run."""
    own = CKPT / grid / run_id
    clean = CKPT / grid / f"{grid}_s{seed:02d}_clean"
    out = {}
    for r in SNAP_ROUNDS:
        src = own if (variant == "clean" or r >= 80) else clean
        p = src / f"round{r:03d}.pt"
        if p.exists():
            out[r] = p
    return out


def main():
    t0 = time.time()
    index = []
    for grid in ARGS.grids.split(","):
        ctx = grid_ctx(grid)
        runs = sorted(d for d in (POP / grid).glob(f"{grid}_s*") if (d / "manifest.json").exists())
        if ARGS.limit:
            runs = runs[: ARGS.limit]
        for d in runs:
            man = json.load(open(d / "manifest.json"))
            if man.get("status") != "success":
                continue
            if not man["variant"].startswith(ARGS.variant_prefix):
                continue
            rid, variant, seed = man["run_id"], man["variant"], man["seed"]
            final = CKPT / grid / rid / "final.pt"
            m = model_of(grid, ctx, final)
            r_bus, V = per_bus_residual(m, ctx)
            d1 = r_bus.sum(axis=1)
            flagged = d1 > ctx["tau1"]
            rank = r_bus[flagged] if flagged.any() else r_bus
            top = np.argsort(rank.mean(axis=0))[::-1][:TOP_K]
            d3 = r_bus[:, top].sum(axis=1)
            d2 = strip_variance(m, ctx["X"], ctx["V_true"], ctx["th_true"], ctx["Gt"], ctx["Bt"])
            conc = concentration_features(np.sqrt(r_bus))
            snaps = lineage(grid, rid, variant, seed)
            snap_rounds = np.array(sorted(snaps))
            snap_resid = np.zeros((len(snap_rounds), r_bus.shape[0]), dtype=np.float32)
            snap_bus = np.zeros((len(snap_rounds), r_bus.shape[1]), dtype=np.float32)
            for i, r in enumerate(snap_rounds):
                rb, _ = per_bus_residual(model_of(grid, ctx, snaps[r]), ctx)
                snap_resid[i] = rb.sum(axis=1)
                snap_bus[i] = rb.mean(axis=0)
            np.savez_compressed(OUT / f"{rid}.npz", d1=d1.astype(np.float32), d2=d2.astype(np.float32),
                                d3=d3.astype(np.float32), top_buses=top, bus_mean=r_bus.mean(axis=0).astype(np.float32),
                                c_ent=conc["c_ent"].astype(np.float32), c_part=conc["c_part"].astype(np.float32),
                                gini=conc["gini"].astype(np.float32), V_pred=V.astype(np.float32),
                                snap_rounds=snap_rounds, snap_resid=snap_resid, snap_bus=snap_bus)
            index.append(dict(run_id=rid, grid=grid, seed=seed, variant=variant, n_snapshots=int(len(snap_rounds))))
            print(f"[{rid}] d1={d1.mean():.4g} d2={d2.mean():.3g} snaps={len(snap_rounds)} t={time.time()-t0:.0f}s", flush=True)
    json.dump(index, open(OUT / "index.json", "w"), indent=1)
    print(f"EXTRACT DONE {len(index)} models in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
