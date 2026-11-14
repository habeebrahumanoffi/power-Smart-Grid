"""
Stage 1.5 / G5 -- leave-one-out ablation of the Phase D feature set, on
Phase D's cached per-sample scores (no new forward passes).

Fusion = standardised logistic regression. Evaluation = leave-one-CHECKPOINT-
out (every checkpoint is scored by a model that never saw its samples), pooled
out-of-fold AUROC, with bootstrap 95% CIs from the G4 helper (row bootstrap, so
the CI covers evaluation-sample variance, not training-seed variance -- the
same stated scope limit as G4).

Variants per grid:
  full (6 features), drop-one for each of the 6, drop-all-concentration
  (D1+D3+D4), concentration only (c_ent+c_part+gini), and each standalone
  feature with no fitting.

Second view: standalone AUROC restricted to the "valid-poisoned" checkpoints,
defined by the honest-baseline audit (lift_vs_honest > 0.4), since many
population checkpoints are effectively honest (see s1_1_soft_asr_audit.py).
Labels are the trigger mask throughout (same as Phase D).

CLI: python v2/stage1/s1_5_ablation.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, OUT_DIR, GRIDS
sys.path.insert(0, str(ROOT))
from v2.phase_g_adaptive_stats.statistics_g4 import auroc, bootstrap_auroc_ci  # noqa: E402

FEATS = ["D1", "D3", "D4", "c_ent", "c_part", "gini"]
CONC = ["c_ent", "c_part", "gini"]
N_BOOT = 1000


def loco_scores(df, feats):
    """Leave-one-checkpoint-out out-of-fold logistic scores."""
    out = np.full(len(df), np.nan)
    for rid in df["run_id"].unique():
        te = (df["run_id"] == rid).to_numpy()
        tr = ~te
        if df.loc[tr, "trigger"].nunique() < 2:
            continue
        sc = StandardScaler().fit(df.loc[tr, feats])
        clf = LogisticRegression(max_iter=1000).fit(sc.transform(df.loc[tr, feats]), df.loc[tr, "trigger"])
        out[te] = clf.predict_proba(sc.transform(df.loc[te, feats]))[:, 1]
    return out


def main():
    audit = pd.read_csv(OUT_DIR / "soft_asr_audit.csv")
    valid = set(audit[audit.lift_vs_honest > 0.4].run_id)
    results, standalone_valid = {}, {}
    for g in GRIDS:
        df = pd.read_csv(ROOT / "reports" / "v2_phase_d_detectors" / f"{g}_pooled_scores.csv")
        y = df["trigger"].to_numpy()
        variants = {"full": FEATS, "no_concentration (D1+D3+D4)": ["D1", "D3", "D4"],
                    "concentration_only": CONC}
        for f in FEATS:
            variants[f"drop_{f}"] = [x for x in FEATS if x != f]
        res = {}
        for name, feats in variants.items():
            s = loco_scores(df, feats)
            ok = ~np.isnan(s)
            res[name] = bootstrap_auroc_ci(s[ok], y[ok], n_boot=N_BOOT)
        for f in FEATS:
            res[f"standalone_{f}"] = bootstrap_auroc_ci(df[f].to_numpy(), y, n_boot=N_BOOT)
        results[g] = res

        vd = df[df["run_id"].isin(valid)]
        standalone_valid[g] = dict(
            runs=sorted(vd["run_id"].unique()),
            **{f: auroc(vd[f].to_numpy(), vd["trigger"].to_numpy()) for f in FEATS},
            ci={f: bootstrap_auroc_ci(vd[f].to_numpy(), vd["trigger"].to_numpy(), n_boot=N_BOOT)
                for f in ["D1", "D3", "D4"]})

        print(f"\n=== {g}: {df['run_id'].nunique()} checkpoints, {len(df)} samples ===")
        for name, r in res.items():
            print(f"  {name:32s} AUROC={r['point']:.3f}  [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]")
        print(f"  valid-poisoned subset {standalone_valid[g]['runs']}:")
        print("   " + "  ".join(f"{f}={standalone_valid[g][f]:.3f}" for f in FEATS))
        print("   CI: " + "  ".join(f"{f} [{c['ci_lo']:.3f},{c['ci_hi']:.3f}]" for f, c in standalone_valid[g]["ci"].items()))

    json.dump(dict(loco_ablation=results, valid_poisoned_standalone=standalone_valid),
              open(OUT_DIR / "ablation_loco.json", "w"), indent=2)

    rows = []
    for g, res in results.items():
        full = res["full"]["point"]
        for name, r in res.items():
            if name.startswith("drop_") or name in ("no_concentration (D1+D3+D4)", "concentration_only"):
                rows.append(dict(grid=g, variant=name, auroc=r["point"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                                 delta_vs_full=r["point"] - full))
    pd.DataFrame(rows).to_csv(OUT_DIR / "ablation_loco.csv", index=False)


if __name__ == "__main__":
    main()
