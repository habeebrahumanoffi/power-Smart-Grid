"""
Stage 1.2 / Phase C2 -- the four model-side backdoor detectors, adapted to a
regression twin and scored on the same 43 Phase B/C checkpoints (plus the
three clean Phase 3 models as reference rows). Inference only.

Adaptations (stated, because each differs from the original image-classifier
method and the choice affects the result):
  STRIP-proper    superimpose each test sample with K=20 other real test samples
                  (average of the RAW load vectors), score = -(mean over buses
                  of the std of the predicted V across the K blends). Original
                  STRIP orientation: LOW prediction variability under
                  superimposition = trigger present. Orientation is fixed here
                  before looking at results; the flipped AUROC is reported as
                  post-hoc only.
  Neural Cleanse  per-MODEL. For every bus b, find the smallest-L1 input
                  perturbation (one shared Delta_b, standardised input space,
                  optimised on 64 random test samples) that shifts predicted
                  V_b by +/- delta (delta = 0.03 p.u., the defender's chosen
                  detection scale; note it coincides with the B5 offset).
                   cost_b = norm_b / achieved shift fraction;
                  anomaly index = (median(log cost) - min(log cost)) / (1.4826 * MAD(log cost)),
                  defined over all buses (also reports how many reach >= 80% of the shift).
                  Whether the true target bus is the minimum-norm bus is
                  reported separately as a localisation check (uses ground
                  truth, not part of detection).
  Activation clustering  penultimate activations (output of the body), k-means
                  k=2; per-model score = silhouette; per-sample score =
                  distance to the larger cluster's centroid minus distance to
                  the smaller cluster's (high = in the small cluster).
  Spectral signatures    centre the activations, top right-singular vector v;
                  per-sample score = (R v)^2; per-model score = share of
                  spectral energy in the top singular value.
Labels: trigger mask (sample level, same as Phase D). Model level: the
"valid-poisoned" proxy from the honest-baseline audit (lift_vs_honest > 0.4).

CLI: python v2/stage1/s1_2_model_side_detectors.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, OUT_DIR, GRIDS, all_checkpoints, run_id_of, grid_of, grid_ctx, load_model, clean_model)

torch.manual_seed(42)
K_BLEND = 20
NC_DELTA = 0.03
NC_SAMPLES = 64
NC_STEPS = 150
NC_L1 = 0.02


def strip_scores(model, ctx, seed=42):
    rng = np.random.default_rng(seed)
    X_raw = ctx["scaler"].inverse_transform(ctx["X_test"])
    n = len(X_raw)
    stds = np.zeros(n)
    for i in range(n):
        js = rng.choice(np.delete(np.arange(n), i), size=K_BLEND, replace=False)
        blend = 0.5 * X_raw[i][None, :] + 0.5 * X_raw[js]
        Xb = torch.tensor(ctx["scaler"].transform(blend), dtype=torch.float32)
        with torch.no_grad():
            V, _ = model(Xb)
        stds[i] = V.numpy().std(axis=0).mean()
    return -stds


def activations(model, ctx):
    with torch.no_grad():
        return model.body(ctx["X_test_t"]).numpy()


def ac_scores(act, seed=42):
    km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(act)
    labels = km.labels_
    small = int(np.argmin(np.bincount(labels)))
    large = 1 - small
    d = np.linalg.norm(act[:, None, :] - km.cluster_centers_[None, :, :], axis=2)
    sil = float(silhouette_score(act, labels))
    return d[:, large] - d[:, small], sil, float(np.bincount(labels).min() / len(labels))


def ss_scores(act):
    R = act - act.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    return (R @ Vt[0]) ** 2, float(S[0] ** 2 / (S ** 2).sum())


def neural_cleanse(model, ctx, target_bus, seed=42):
    n_bus, n_in = ctx["n_bus"], ctx["X_test"].shape[1]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ctx["X_test"]), size=min(NC_SAMPLES, len(ctx["X_test"])), replace=False)
    X = ctx["X_test_t"][idx]
    with torch.no_grad():
        V0, _ = model(X)
    base = V0.numpy()
    ar = torch.arange(n_bus)
    norms = np.zeros((2, n_bus))
    achieved = np.zeros((2, n_bus))
    for si, sign in enumerate((+1.0, -1.0)):
        delta = torch.zeros(n_bus, n_in, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.05)
        Vbase = torch.tensor(base)
        for _ in range(NC_STEPS):
            Xp = (X[None, :, :] + delta[:, None, :]).reshape(-1, n_in)
            V, _ = model(Xp)
            Vb = V.view(n_bus, len(idx), n_bus)[ar, :, ar]            # (n_bus, N): V_b under Delta_b
            shift = Vb - Vbase[:, ar].T
            loss = (((shift - sign * NC_DELTA) / NC_DELTA) ** 2).mean(dim=1).sum() + \
                   NC_L1 * delta.abs().mean(dim=1).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            Xp = (X[None, :, :] + delta[:, None, :]).reshape(-1, n_in)
            V, _ = model(Xp)
            Vb = V.view(n_bus, len(idx), n_bus)[ar, :, ar]
            shift = (Vb - Vbase[:, ar].T).mean(dim=1).numpy() * sign
        achieved[si] = shift / NC_DELTA
        norms[si] = delta.abs().sum(dim=1).detach().numpy()
    # cost per unit of achieved shift (linear extrapolation), min over the two signs; uses every bus,
    # so the index is defined even when few buses can reach the full shift (voltage-controlled buses).
    cost = np.where(achieved > 1e-3, norms / np.maximum(achieved, 1e-3), np.inf).min(axis=0)
    flippable = int(((achieved >= 0.8).any(axis=0)).sum())
    finite_mask = np.isfinite(cost)
    lc = np.log(cost[finite_mask])
    med = np.median(lc)
    mad = 1.4826 * np.median(np.abs(lc - med)) + 1e-9
    ai = float((med - lc.min()) / mad) if finite_mask.sum() >= 5 else float("nan")
    order = np.argsort(cost)
    rank = int(np.where(order == target_bus)[0][0] + 1)
    return dict(nc_anomaly_index=ai, nc_n_flippable=flippable, nc_target_rank=rank,
                nc_target_cost_ratio=float(cost[target_bus] / np.median(cost[finite_mask])) if finite_mask[target_bus] else float("nan"))


def score_model(model, grid, rid, is_clean):
    ctx = grid_ctx(grid)
    act = activations(model, ctx)
    ac, sil, small_frac = ac_scores(act)
    ss, ss_ratio = ss_scores(act)
    st = strip_scores(model, ctx)
    nc = neural_cleanse(model, ctx, ctx["trigger"].target_bus)
    per_sample = pd.DataFrame(dict(run_id=rid, grid=grid, sample_idx=np.arange(len(st)),
                                   strip=st, ac=ac, ss=ss, trigger=ctx["trigger_mask"].astype(int)))
    per_model = dict(run_id=rid, grid=grid, is_clean=is_clean, ac_silhouette=sil, ac_small_cluster_frac=small_frac,
                     ss_energy_ratio=ss_ratio, **nc)
    return per_sample, per_model


def main():
    t0 = time.time()
    jobs = [(clean_model(g), g, f"{g}_CLEAN", True) for g in GRIDS]
    for ck in all_checkpoints():
        jobs.append((load_model(grid_of(ck), ck), grid_of(ck), run_id_of(ck), False))
    per_sample = {g: [] for g in GRIDS}
    per_model = []
    for model, g, rid, is_clean in jobs:
        ps, pm = score_model(model, g, rid, is_clean)
        per_sample[g].append(ps)
        per_model.append(pm)
        print(f"[{time.time()-t0:6.0f}s] {rid:30s} NC AI={pm['nc_anomaly_index']:.2f} "
              f"target_rank={pm['nc_target_rank']} sil={pm['ac_silhouette']:.3f} ss_ratio={pm['ss_energy_ratio']:.3f}",
              flush=True)
    for g in GRIDS:
        pd.concat(per_sample[g]).to_csv(OUT_DIR / f"model_side_scores_{g}.csv", index=False)
    pd.DataFrame(per_model).to_csv(OUT_DIR / "model_side_model_level.csv", index=False)
    print("DONE", time.time() - t0)


if __name__ == "__main__":
    main()
