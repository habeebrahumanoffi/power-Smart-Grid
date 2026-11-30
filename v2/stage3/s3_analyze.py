"""
Stage 3 analysis on the 90-model population (reads reports/v2_stage3/features/*.npz
from s3_extract.py and the Stage 2 metrics for labels). Inference products only.

Rules fixed before looking at results:
  * Seeds 1-6 = development (reference distributions, thresholds, fusion training);
    seeds 7-10 = held out (evaluated once). Design: v2/stage2/STAGE2_DESIGN.md §2.6.
  * Every model-level score is label-free and oriented "higher = more suspicious".
  * Reference residual distribution for a model = pooled per-sample D1 of the CLEAN
    development models, leaving out the model's own seed (so a poisoned model is
    never compared with its own paired clean model, and a clean dev model not with itself).
  * Labels (evaluation only): clean / effective (stealthy or visible) / attempted,
    from each run's Stage 2 outcome class (judged against its paired clean model).

Scores per model:
  d1_mean, d1_p95   physics residual (D1) mean / 95th pct over test samples
  d2_mean           STRIP variance (D2)
  d3_mean           top-5-bus residual (D3, buses ranked on the model's own D1 flags)
  gini_mean, cpart_mean   residual concentration (scale-free forms)
  ks_ref            KS statistic of the model's D1 vs the clean reference (E2 certificate statistic)
  flag_ref          share of samples above the reference's 95th pct (Stage 1d certificate statistic)
  d5_gini_jump      max |change| of per-bus residual Gini across snapshots 69->79->89->99 (D5)
  d5_resid_change   relative change of mean residual from round 79 to 99 (D5 variant)
  e1_ks_self        KS of final D1 vs the model's own round-9 D1 (E1 early-checkpoint reference)

Outputs (reports/v2_stage3/): model_scores.csv, auroc.csv, certificate.csv, fusion.json, analysis.txt
"""
import json
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "v2" / "phase_g_adaptive_stats"))
from statistics_g4 import auroc, bootstrap_auroc_ci  # noqa: E402

FEAT = ROOT / "reports" / "v2_stage3" / "features"
POP = ROOT / "reports" / "v2_population"
OUT = ROOT / "reports" / "v2_stage3"
DEV, TEST = set(range(1, 7)), set(range(7, 11))
SCORES = ["d1_mean", "d1_p95", "d2_mean", "d3_mean", "gini_mean", "cpart_mean", "ks_ref", "flag_ref",
          "d5_gini_jump", "d5_resid_change", "e1_ks_self"]


def gini(v):
    v = np.sort(np.abs(v))
    n = len(v)
    g = 2.0 * (np.arange(1, n + 1) * v).sum() / (n * v.sum()) - (n + 1) / n
    return g * n / (n - 1)


def load():
    idx = json.load(open(FEAT / "index.json"))
    rows, arrays = [], {}
    for it in idx:
        if it["seed"] > 10:   # the Stage 3 first pass is defined on seeds 1-10; later seeds are blind-test sets
            continue
        rid, grid = it["run_id"], it["grid"]
        a = np.load(FEAT / f"{rid}.npz")
        arrays[rid] = a
        m = json.load(open(POP / grid / rid / "metrics.json"))
        cls = "clean" if it["variant"] == "clean" else m["outcome_class"]
        rows.append(dict(run_id=rid, grid=grid, seed=it["seed"], variant=it["variant"], outcome=cls,
                         label=("clean" if cls == "clean" else "effective" if cls.startswith("effective") else cls)))
    return pd.DataFrame(rows), arrays


def scores(df, arrays):
    out = []
    for _, r in df.iterrows():
        a = arrays[r.run_id]
        ref_ids = df[(df.grid == r.grid) & (df.variant == "clean") & df.seed.isin(DEV) & (df.seed != r.seed)].run_id
        ref = np.concatenate([arrays[i]["d1"] for i in ref_ids])
        q95 = np.quantile(ref, 0.95)
        rounds = list(a["snap_rounds"])
        g = {rd: gini(a["snap_bus"][i]) for i, rd in enumerate(rounds)}
        seq = [g[x] for x in (69, 79, 89, 99) if x in g]
        res = {rd: float(a["snap_resid"][i].mean()) for i, rd in enumerate(rounds)}
        first = a["snap_resid"][rounds.index(9)] if 9 in rounds else None
        out.append(dict(
            run_id=r.run_id, d1_mean=float(a["d1"].mean()), d1_p95=float(np.quantile(a["d1"], 0.95)),
            d2_mean=float(a["d2"].mean()), d3_mean=float(a["d3"].mean()), gini_mean=float(a["gini"].mean()),
            cpart_mean=float(a["c_part"].mean()), ks_ref=float(ks_2samp(a["d1"], ref)[0]),
            flag_ref=float((a["d1"] > q95).mean()),
            d5_gini_jump=float(np.max(np.abs(np.diff(seq)))) if len(seq) > 1 else np.nan,
            d5_resid_change=(res[99] - res[79]) / res[79] if (79 in res and 99 in res) else np.nan,
            e1_ks_self=float(ks_2samp(a["d1"], first)[0]) if first is not None else np.nan))
    return df.merge(pd.DataFrame(out), on="run_id")


def auroc_table(S):
    rows = []
    contrasts = [("effective_vs_clean", ["effective"], ["clean"]), ("attempted_vs_clean", ["attempted"], ["clean"]),
                 ("effective_vs_attempted", ["effective"], ["attempted"]),
                 ("any_attack_vs_clean", ["effective", "attempted"], ["clean"])]
    for grid, d in S.groupby("grid"):
        for name, pos, neg in contrasts:
            for split, seeds in (("all", DEV | TEST), ("test", TEST)):
                dd = d[d.seed.isin(seeds)]
                P, N = dd[dd.label.isin(pos)], dd[dd.label.isin(neg)]
                if len(P) < 2 or len(N) < 2:
                    continue
                y = np.r_[np.ones(len(P)), np.zeros(len(N))]
                for sc in SCORES:
                    x = np.r_[P[sc].values, N[sc].values].astype(float)
                    if np.isnan(x).any():
                        continue
                    ci = bootstrap_auroc_ci(x, y, n_boot=2000) if split == "all" else {"point": auroc(x, y), "ci_lo": np.nan, "ci_hi": np.nan}
                    rows.append(dict(grid=grid, contrast=name, split=split, score=sc, n_pos=len(P), n_neg=len(N),
                                     auroc=ci["point"], ci_lo=ci["ci_lo"], ci_hi=ci["ci_hi"]))
    return pd.DataFrame(rows)


def certificate(S):
    """E2: thresholds from the clean development models' own KS (each vs its leave-one-seed-out reference);
    TRUSTED if KS <= q95, POISONED if KS > q99, else SUSPICIOUS. Also the Stage 1d flagged-rate rule
    (0.08 / 0.12) with the population reference. Evaluated on held-out seeds 7-10."""
    rows = []
    for grid, d in S.groupby("grid"):
        dev_clean = d[(d.label == "clean") & d.seed.isin(DEV)]
        q95, q99 = np.quantile(dev_clean.ks_ref, 0.95), np.quantile(dev_clean.ks_ref, 0.99)
        for _, r in d[d.seed.isin(TEST)].iterrows():
            ks_status = "TRUSTED" if r.ks_ref <= q95 else ("POISONED" if r.ks_ref > q99 else "SUSPICIOUS")
            fr_status = "TRUSTED" if r.flag_ref < 0.08 else ("POISONED" if r.flag_ref >= 0.12 else "SUSPICIOUS")
            rows.append(dict(grid=grid, run_id=r.run_id, seed=r.seed, label=r.label, ks_ref=r.ks_ref, ks_q95=q95,
                             ks_q99=q99, ks_status=ks_status, flag_ref=r.flag_ref, flag_status=fr_status))
    return pd.DataFrame(rows)


def fusion(S):
    """D6: L1 logistic on the label-free scores, trained on development seeds, scored on held-out seeds.
    Features are z-scored per grid with the clean development models' mean/SD. Target: any attack vs clean."""
    feats = [s for s in SCORES if s not in ("d5_gini_jump", "d5_resid_change", "e1_ks_self")] + ["d5_gini_jump", "e1_ks_self"]
    Z = S.copy()
    for grid, d in S.groupby("grid"):
        ref = d[(d.label == "clean") & d.seed.isin(DEV)]
        for f in feats:
            mu, sd = ref[f].mean(), ref[f].std(ddof=1) or 1.0
            Z.loc[d.index, f] = (d[f] - mu) / sd
    Z["y"] = (Z.label != "clean").astype(int)
    res = {}
    for scope, d in [("pooled", Z)] + [(g, Z[Z.grid == g]) for g in sorted(Z.grid.unique())]:
        tr, te = d[d.seed.isin(DEV)], d[d.seed.isin(TEST)]
        clf = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, max_iter=1000, random_state=0).fit(tr[feats], tr.y)
        p = clf.decision_function(te[feats])
        res[scope] = dict(n_train=len(tr), n_test=len(te), test_auroc=float(auroc(p, te.y.values)),
                          train_auroc=float(auroc(clf.decision_function(tr[feats]), tr.y.values)),
                          coef={f: round(float(c), 4) for f, c in zip(feats, clf.coef_[0])})
    return res


def main():
    df, arrays = load()
    S = scores(df, arrays)
    S.to_csv(OUT / "model_scores.csv", index=False)
    A = auroc_table(S)
    A.to_csv(OUT / "auroc.csv", index=False)
    C = certificate(S)
    C.to_csv(OUT / "certificate.csv", index=False)
    F = fusion(S)
    json.dump(F, open(OUT / "fusion.json", "w"), indent=2)

    lines = [f"models: {len(S)}  labels: {S.groupby(['grid', 'label']).size().to_dict()}", ""]
    best = A[A.split == "all"].sort_values("auroc", ascending=False).groupby(["grid", "contrast"]).head(4)
    lines.append("Top-4 scores per grid x contrast (all seeds, 95% bootstrap CI):")
    lines.append(best[["grid", "contrast", "score", "n_pos", "n_neg", "auroc", "ci_lo", "ci_hi"]].round(3).to_string(index=False))
    piv = A[(A.split == "all")].pivot_table(index=["grid", "contrast"], columns="score", values="auroc").round(2)
    lines += ["", "AUROC, all seeds (grid x contrast x score):", piv.to_string()]
    pt = A[(A.split == "test")].pivot_table(index=["grid", "contrast"], columns="score", values="auroc").round(2)
    lines += ["", "AUROC, held-out seeds 7-10 only:", pt.to_string()]
    lines += ["", "Certificate on held-out seeds 7-10 (E2 KS rule and Stage 1d flagged-rate rule):",
              pd.crosstab([C.grid, C.label], C.ks_status).to_string(), "",
              pd.crosstab([C.grid, C.label], C.flag_status).to_string(), "",
              "KS thresholds (q95, q99) from 6 clean dev models: " +
              str(C.groupby("grid")[["ks_q95", "ks_q99"]].first().round(3).to_dict("index")), "",
              "Fusion (L1 logistic, train seeds 1-6, test seeds 7-10, any attack vs clean):", json.dumps(F, indent=1)]
    txt = "\n".join(lines)
    (OUT / "analysis.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
