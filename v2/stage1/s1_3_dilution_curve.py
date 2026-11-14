"""
Stage 1.3 -- dilution curve for the concentration features (objective 11).

Measures, per grid, on the TRIGGERED test samples of (a) the clean Phase 3
model and (b) the grid's honest-corrected soft-target backdoor (B5, offset
0.03; B5 is the only configuration with a valid, non-artifact ASR on every
grid -- see s1_1_soft_asr_audit.py):
  - top-5 residual-mass share (the raw dilution measure: 0.94 / 0.63 / 0.27)
  - the same share normalised against uniform: (share_K - K/n) / (1 - K/n)
  - c_ent, c_part, gini (v2/common/residuals.py, all in [0,1])
  - the triggered-minus-non-triggered shift of each (signal, not baseline level)
  - the fixed-K=5 vs adaptive-K (80% mass knee, capped n/4) mass capture
Guide's pass test for objective 11: curve flat within 0.1 across grids
(IEEE300 absent, so 3 points, not 4).

Inference only. CLI: python v2/stage1/s1_3_dilution_curve.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, OUT_DIR, GRIDS, grid_ctx, load_model, clean_model
from v2.common.residuals import per_sample_residual, concentration_features

K = 5
POISONED = {g: ROOT / "v2" / "phase_b_repair" / "checkpoints" / f"{g}_b5_final.pt" for g in GRIDS}


def topk_share(per_bus, k):
    srt = np.sort(per_bus, axis=1)[:, ::-1]
    return srt[:, :k].sum(axis=1) / srt.sum(axis=1)


def adaptive_k(per_bus, mass=0.8):
    mean_sorted = np.sort(per_bus.mean(axis=0))[::-1]
    cum = np.cumsum(mean_sorted) / mean_sorted.sum()
    k = int(np.searchsorted(cum, mass) + 1)
    return min(k, max(1, per_bus.shape[1] // 4))


def stats_for(model, ctx):
    r_p, r_q = per_sample_residual(model, ctx["X_test_t"], ctx["y_raw"][:, :ctx["n_bus"]],
                                   ctx["y_raw"][:, ctx["n_bus"]:], ctx["G"], ctx["B"])
    per_bus = r_p ** 2 + r_q ** 2
    n = per_bus.shape[1]
    mask = ctx["trigger_mask"]
    conc = concentration_features(per_bus)
    share5 = topk_share(per_bus, K)
    norm_share = (share5 - K / n) / (1 - K / n)
    ka = adaptive_k(per_bus[mask])
    out = {"n_bus": n, "n_trig": int(mask.sum()), "adaptive_K": ka,
           "adaptive_K_mass_trig": float(topk_share(per_bus[mask], ka).mean())}
    for name, v in [("top5_share", share5), ("top5_share_norm", norm_share), ("c_ent", conc["c_ent"]),
                    ("c_part", conc["c_part"]), ("gini", conc["gini"])]:
        out[f"{name}_trig"] = float(v[mask].mean())
        out[f"{name}_nontrig"] = float(v[~mask].mean())
        out[f"{name}_shift"] = float(v[mask].mean() - v[~mask].mean())
        pooled_sd = np.sqrt(0.5 * (v[mask].var() + v[~mask].var())) + 1e-12
        out[f"{name}_d"] = float((v[mask].mean() - v[~mask].mean()) / pooled_sd)
    return out


def main():
    rows = []
    for g in GRIDS:
        ctx = grid_ctx(g)
        for label, model in [("clean", clean_model(g)), ("b5_backdoor", load_model(g, POISONED[g]))]:
            s = stats_for(model, ctx)
            s.update(grid=g, model=label)
            rows.append(s)
            print(f"{g:7s} {label:12s} n_bus={s['n_bus']:3d} top5={s['top5_share_trig']:.3f} "
                  f"top5_norm={s['top5_share_norm_trig']:.3f} c_ent={s['c_ent_trig']:.3f} "
                  f"c_part={s['c_part_trig']:.3f} gini={s['gini_trig']:.3f} "
                  f"adaptiveK={s['adaptive_K']} mass={s['adaptive_K_mass_trig']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "dilution_curve.csv", index=False)

    verdict = {}
    for model in ["clean", "b5_backdoor"]:
        d = df[df.model == model]
        verdict[model] = {}
        for f in ["top5_share", "top5_share_norm", "c_ent", "c_part", "gini"]:
            for kind in ["trig", "shift", "d"]:
                col = f"{f}_{kind}"
                verdict[model][col] = dict(values=dict(zip(d.grid, d[col].round(4))),
                                           range=float(d[col].max() - d[col].min()),
                                           flat_within_0p1=bool(d[col].max() - d[col].min() <= 0.1))
    json.dump(verdict, open(OUT_DIR / "dilution_verdict.json", "w"), indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, kind, title in [(axes[0], "trig", "level on triggered samples"),
                            (axes[1], "shift", "shift: triggered minus non-triggered")]:
        for f, c in [("top5_share", "k"), ("top5_share_norm", "grey"), ("c_ent", "#1f77b4"),
                     ("c_part", "#d62728"), ("gini", "#2ca02c")]:
            d = df[df.model == "b5_backdoor"]
            ax.plot(d.n_bus, d[f"{f}_{kind}"], marker="o", color=c, label=f, ls="--" if f.startswith("top5") else "-")
        ax.set_xscale("log"); ax.set_xticks([14, 39, 118]); ax.set_xticklabels(["14", "39", "118"])
        ax.set_xlabel("n_bus"); ax.set_title(f"B5 backdoor, {title}"); ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "dilution_curve.png", dpi=160)
    print("\nflatness (range across 3 grids, backdoor model):")
    for k, v in verdict["b5_backdoor"].items():
        print(f"  {k:22s} range={v['range']:.3f} flat<=0.1: {v['flat_within_0p1']}  {v['values']}")


if __name__ == "__main__":
    main()
