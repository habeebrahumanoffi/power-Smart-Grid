"""
Stage 1d analysis: join certificate_reference.csv with per-run labels and compare
the deployed (self-calibrated) certificate with the clean-reference certificate.
Labels (evaluation only): from each run's metrics.json.
  clean       the Phase-3 model
  destroyed   delta_r2 > 0.05
  effective   not destroyed, asr_audit.lift_vs_honest > 0.4  (soft attack that really works)
  ineffective not destroyed, soft attack with lift <= 0.4   (behaves like an honest model)
  hard        hard-target run (b2/b3/b2_b3) not destroyed
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, OUT_DIR
from sklearn.metrics import roc_auc_score

c = pd.read_csv(OUT_DIR / "certificate_reference.csv")


def labels(rid, kind):
    if kind == "clean":
        return dict(cls="clean", dr2=0.0, ks=0.0, lift=np.nan)
    for base in ("v2_phase_b_repair", "v2_phase_c_defenses"):
        p = ROOT / "reports" / base / "runs" / rid / "metrics.json"
        if p.exists():
            m = json.load(open(p))
            dr2, ks = m.get("delta_r2"), m.get("ks_statistic")
            au = m.get("asr_audit") or {}
            lift = au.get("lift_vs_honest")
            if dr2 is not None and dr2 > 0.05:
                cls = "destroyed"
            elif lift is None:
                cls = "hard"
            elif lift > 0.4:
                cls = "effective"
            else:
                cls = "ineffective"
            return dict(cls=cls, dr2=dr2, ks=ks, lift=lift)
    return dict(cls="unknown", dr2=np.nan, ks=np.nan, lift=np.nan)


L = pd.DataFrame([labels(r, k) for r, k in zip(c.run_id, c.kind)])
c = pd.concat([c, L], axis=1)
c.to_csv(OUT_DIR / "certificate_reference_labeled.csv", index=False)
print(c.cls.value_counts().to_string(), "\n")

# 1. status tables
for col in ("status_orig", "status_ref"):
    print(col)
    print(pd.crosstab([c.grid, c.cls], c[col].fillna("n/a")).to_string(), "\n")

# 2. flagged-rate by class
print("mean flagged rate (orig / ref) by grid x class, n")
g = c.groupby(["grid", "cls"]).agg(n=("run_id", "size"), orig=("flagged_rate_orig", "mean"),
                                    ref=("flagged_rate_ref", "mean"),
                                    ref_min=("flagged_rate_ref", "min"), ref_max=("flagged_rate_ref", "max"))
print(g.round(3).to_string(), "\n")

# 3. AUROC of flagged_rate_ref / pfis_mean: effective vs ineffective, and attacked(destroyed/effective) vs clean-like
rows = []
for grid, d in c.groupby("grid"):
    for name, pos, neg in [("effective_vs_ineffective", ["effective"], ["ineffective"]),
                           ("destroyed_vs_ineffective", ["destroyed"], ["ineffective"]),
                           ("effective_vs_clean+ineffective", ["effective"], ["ineffective", "clean"])]:
        P, N = d[d.cls.isin(pos)], d[d.cls.isin(neg)]
        if len(P) and len(N):
            for score in ("flagged_rate_ref", "pfis_mean"):
                rows.append(dict(grid=grid, contrast=name, score=score, n_pos=len(P), n_neg=len(N),
                                 auroc=roc_auc_score([1] * len(P) + [0] * len(N), list(P[score]) + list(N[score]))))
A = pd.DataFrame(rows)
A.to_csv(OUT_DIR / "certificate_reference_auroc.csv", index=False)
print(A.round(3).to_string(index=False), "\n")

# 4. sample-level: within a model, triggered vs non-triggered flagged rate for effective models
e = c[c.cls == "effective"][["run_id", "grid", "flagged_rate_trig", "flagged_rate_nontrig", "flagged_rate_ref", "status_orig", "status_ref"]]
print(e.round(3).to_string(index=False))

# 5. false-trusted summary: destroyed models called TRUSTED
for col in ("status_orig", "status_ref"):
    d = c[c.cls == "destroyed"]
    print(col, "destroyed TRUSTED:", int((d[col] == "TRUSTED").sum()), "of", len(d))
