"""
Stage 3 -- model-side baseline detectors on the 90-model population (objective 5).

Reuses the Stage 1.2 implementations unchanged (v2/stage1/s1_2_model_side_detectors.py):
Neural Cleanse (per-model anomaly index), activation clustering (silhouette),
spectral signatures (top singular value energy share) and STRIP-proper.

Model-level scores, oriented "higher = more suspicious" in advance (the standard
orientation of each method, as in Stage 1.2):
  nc_anomaly_index   Neural Cleanse MAD anomaly index of the cheapest-to-flip bus
  ac_silhouette      k-means (k=2) silhouette of penultimate activations
  ss_energy_ratio    share of activation energy in the top singular direction
  strip_p95          95th percentile of the per-sample STRIP score (= -prediction
                     variability under blending; high = some samples unusually stable)
nc_target_rank (rank of the true target bus by Neural Cleanse cost) is kept as a
localisation check only; it uses ground truth and is not a detection score.

Comparison with PhysBDD (objective 5), fixed before running:
  * Primary, pre-specified pair: D1 mean residual (the deployed primary PhysBDD
    signal) vs Neural Cleanse anomaly index (the standard model-side baseline),
    any attack vs clean, all 10 seeds, DeLong paired test, Holm across the 3 grids.
  * Secondary, descriptive: best PhysBDD score vs best baseline per grid and
    contrast (selection inside each family on the same data, so optimistic for
    both), with a paired bootstrap CI of the AUROC difference.

CLI: python v2/stage3/s3_baselines.py            (scores; ~15 min, IEEE118 dominates)
     python v2/stage3/s3_baselines.py --compare  (comparison only, from saved scores)
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "v2" / "stage1"))
sys.path.insert(0, str(ROOT / "v2" / "phase_g_adaptive_stats"))
from common import load_model  # noqa: E402
from s1_2_model_side_detectors import score_model  # noqa: E402
from statistics_g4 import auroc, bootstrap_auroc_ci, delong_paired_test, holm_bonferroni, paired_bootstrap_test  # noqa: E402

POP = ROOT / "reports" / "v2_population"
CKPT = ROOT / "v2" / "stage2" / "checkpoints"
OUT = ROOT / "reports" / "v2_stage3"
BASE = ["nc_anomaly_index", "ac_silhouette", "ss_energy_ratio", "strip_p95"]
PHYS = ["d1_mean", "d1_p95", "d2_mean", "d3_mean", "ks_ref", "flag_ref", "d5_resid_change"]
CONTRASTS = [("any_attack_vs_clean", ["effective", "attempted"], ["clean"]),
             ("effective_vs_clean", ["effective"], ["clean"]),
             ("attempted_vs_clean", ["attempted"], ["clean"]),
             ("effective_vs_attempted", ["effective"], ["attempted"])]


def run_scores():
    S = pd.read_csv(OUT / "model_scores.csv")
    rows, t0 = [], time.time()
    for _, r in S.iterrows():
        model = load_model(r.grid, CKPT / r.grid / r.run_id / "final.pt")
        ps, pm = score_model(model, r.grid, r.run_id, r.label == "clean")
        rows.append(dict(run_id=r.run_id, nc_anomaly_index=pm["nc_anomaly_index"], ac_silhouette=pm["ac_silhouette"],
                         ss_energy_ratio=pm["ss_energy_ratio"], strip_p95=float(np.quantile(ps.strip, 0.95)),
                         nc_target_rank=pm["nc_target_rank"], nc_n_flippable=pm["nc_n_flippable"]))
        print(f"[{time.time()-t0:5.0f}s] {r.run_id:22s} NC={pm['nc_anomaly_index']:.2f} sil={pm['ac_silhouette']:.3f} "
              f"ss={pm['ss_energy_ratio']:.3f} rank={pm['nc_target_rank']}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "baseline_scores.csv", index=False)


def compare():
    S = pd.read_csv(OUT / "model_scores.csv").merge(pd.read_csv(OUT / "baseline_scores.csv"), on="run_id")
    S.to_csv(OUT / "model_scores_with_baselines.csv", index=False)
    rows = []
    for grid, d in S.groupby("grid"):
        for name, pos, neg in CONTRASTS:
            P, N = d[d.label.isin(pos)], d[d.label.isin(neg)]
            if len(P) < 2 or len(N) < 2:
                continue
            y = np.r_[np.ones(len(P)), np.zeros(len(N))]
            for sc in PHYS + BASE:
                x = np.r_[P[sc].values, N[sc].values].astype(float)
                if np.isnan(x).any():
                    continue
                ci = bootstrap_auroc_ci(x, y, n_boot=2000)
                rows.append(dict(grid=grid, contrast=name, family="physbdd" if sc in PHYS else "baseline", score=sc,
                                 n_pos=len(P), n_neg=len(N), auroc=ci["point"], ci_lo=ci["ci_lo"], ci_hi=ci["ci_hi"]))
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "auroc_with_baselines.csv", index=False)

    # primary pre-specified test: D1 vs Neural Cleanse, any attack vs clean
    prim, pv = {}, {}
    for grid, d in S.groupby("grid"):
        y = (d.label != "clean").astype(int).values
        res = delong_paired_test(d.d1_mean.values.astype(float), d.nc_anomaly_index.values.astype(float), y)
        prim[grid] = res
        if res and res.get("p_two_sided") == res.get("p_two_sided"):
            pv[grid] = res["p_two_sided"]
    holm = holm_bonferroni(pv) if pv else {}

    # secondary: best of each family per grid x contrast, paired bootstrap of the difference
    sec = []
    for (grid, name), a in A.groupby(["grid", "contrast"]):
        bp = a[a.family == "physbdd"].sort_values("auroc").iloc[-1]
        bb = a[a.family == "baseline"].sort_values("auroc").iloc[-1]
        d = S[S.grid == grid]
        pos = [c for c, p, n in CONTRASTS if c == name][0]
        pl, nl = [(p, n) for c, p, n in CONTRASTS if c == name][0]
        dd = d[d.label.isin(pl + nl)]
        y = dd.label.isin(pl).astype(int).values
        pb = paired_bootstrap_test(dd[bp.score].values.astype(float), dd[bb.score].values.astype(float), y, n_boot=2000)
        sec.append(dict(grid=grid, contrast=name, best_physbdd=bp.score, auroc_physbdd=bp.auroc,
                        best_baseline=bb.score, auroc_baseline=bb.auroc, diff=pb["observed_diff"],
                        diff_ci_lo=pb["ci_lo"], diff_ci_hi=pb["ci_hi"]))
    Sec = pd.DataFrame(sec)
    Sec.to_csv(OUT / "physbdd_vs_baselines.csv", index=False)
    json.dump({"primary_d1_vs_neural_cleanse": prim, "holm": holm}, open(OUT / "objective5_primary.json", "w"),
              indent=2, default=float)

    piv = A.pivot_table(index=["grid", "contrast"], columns="score", values="auroc").round(2)
    loc = S[S.label != "clean"].groupby(["grid", "label"]).nc_target_rank.describe()[["mean", "min", "max"]]
    txt = "\n".join([
        "AUROC (all 10 seeds), PhysBDD scores and model-side baselines:", piv[PHYS + BASE].to_string(), "",
        "Primary pre-specified test (D1 mean vs Neural Cleanse AI, any attack vs clean; DeLong, Holm over 3 grids):",
        json.dumps({g: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in (r or {}).items()} for g, r in prim.items()}, indent=1),
        json.dumps(holm, indent=1, default=float), "",
        "Best PhysBDD vs best baseline per grid x contrast (paired bootstrap CI of the AUROC difference):",
        Sec.round(3).to_string(index=False), "",
        "Neural Cleanse target-bus rank (localisation check, uses ground truth):", loc.round(1).to_string()])
    (OUT / "baselines_analysis.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    if not a.compare:
        run_scores()
    compare()
