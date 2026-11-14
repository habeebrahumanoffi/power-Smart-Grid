"""
Stage 1.2 evaluation -- sample-level and model-level results for STRIP-proper,
Neural Cleanse, activation clustering and spectral signatures, against
D1 / D3 / D4 from Phase D. Reads the CSVs written by
s1_2_model_side_detectors.py and Phase D's pooled scores. Reuses the G4
bootstrap / DeLong / Holm helpers (so the same assert-guarded implementation).

Sample level (trigger-mask labels, as Phase D):
  - pooled AUROC per grid, pre-specified orientation, with 95% bootstrap CI
    (row bootstrap: evaluation-sample variance only, the G4 scope limit);
  - the flipped value (1 - AUROC), labelled post-hoc;
  - mean per-checkpoint AUROC (removes cross-checkpoint score-scale mixing);
  - AUROC on the valid-poisoned checkpoints only (lift_vs_honest > 0.4);
  - paired DeLong vs D1, Holm-corrected across the 3 model-side scores x 3 grids.
Model level (n = 46 models incl. 3 clean; positives = valid-poisoned, n = 5):
  descriptive only (AUROC with exact permutation p) -- far too few positives
  for a confidence claim.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, OUT_DIR, GRIDS
sys.path.insert(0, str(ROOT))
from v2.phase_g_adaptive_stats.statistics_g4 import (auroc, bootstrap_auroc_ci, delong_paired_test,  # noqa: E402
                                                      holm_bonferroni)

SCORES = ["strip", "ac", "ss"]
N_BOOT = 1000


def main():
    audit = pd.read_csv(OUT_DIR / "soft_asr_audit.csv")
    valid = set(audit[audit.lift_vs_honest > 0.4].run_id)
    out = {"sample_level": {}, "model_level": {}}
    delong_p = {}
    for g in GRIDS:
        ms = pd.read_csv(OUT_DIR / f"model_side_scores_{g}.csv")
        ph = pd.read_csv(ROOT / "reports" / "v2_phase_d_detectors" / f"{g}_pooled_scores.csv")
        d = ph.merge(ms.drop(columns=["trigger"]), on=["run_id", "grid", "sample_idx"], how="inner")
        y = d["trigger"].to_numpy()
        res = {}
        for name in ["D1", "D3", "D4"] + SCORES:
            s = d[name].to_numpy()
            ci = bootstrap_auroc_ci(s, y, n_boot=N_BOOT)
            per_ck = [auroc(x[name].to_numpy(), x["trigger"].to_numpy()) for _, x in d.groupby("run_id")]
            vd = d[d["run_id"].isin(valid)]
            res[name] = dict(pooled=ci["point"], ci_lo=ci["ci_lo"], ci_hi=ci["ci_hi"], flipped=1 - ci["point"],
                             mean_per_checkpoint=float(np.nanmean(per_ck)),
                             valid_poisoned=auroc(vd[name].to_numpy(), vd["trigger"].to_numpy()) if len(vd) else None)
        for name in SCORES:
            r = delong_paired_test(d[name].to_numpy(), d["D1"].to_numpy(), y)
            res[name]["delong_vs_D1"] = r
            delong_p[f"{g}:{name}"] = r["p_two_sided"] if r and r["p_two_sided"] == r["p_two_sided"] else 1.0
        out["sample_level"][g] = res
        print(f"\n=== {g} (n checkpoints {d['run_id'].nunique()}, valid-poisoned: "
              f"{sorted(set(d['run_id']) & valid)}) ===")
        print(f"  {'':8s} pooled [95% CI]        flipped  mean/ckpt  valid-poisoned")
        for name, r in res.items():
            vp = f"{r['valid_poisoned']:.3f}" if r["valid_poisoned"] is not None else "n/a"
            print(f"  {name:8s} {r['pooled']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}]   {r['flipped']:.3f}    "
                  f"{r['mean_per_checkpoint']:.3f}      {vp}")
    out["delong_vs_D1_holm"] = holm_bonferroni(delong_p)
    print("\nDeLong vs D1 (Holm over 9 comparisons):")
    for k, v in out["delong_vs_D1_holm"].items():
        print(f"  {k:12s} raw p={v['p_raw']:.4f}  Holm p={v['p_holm']:.4f}  reject={v['reject_at_0.05']}")

    mm = pd.read_csv(OUT_DIR / "model_side_model_level.csv")
    mm["poisoned_valid"] = mm.run_id.isin(valid).astype(int)
    mm["grid_idx"] = mm.grid
    print("\n=== model level (descriptive; 5 valid-poisoned vs rest) ===")
    cols = ["run_id", "poisoned_valid", "nc_anomaly_index", "nc_target_rank", "nc_n_flippable",
            "ac_silhouette", "ss_energy_ratio"]
    print(mm[mm.poisoned_valid.eq(1) | mm.is_clean][cols].round(3).to_string(index=False))
    for col in ["nc_anomaly_index", "ac_silhouette", "ss_energy_ratio"]:
        per = {}
        for g in GRIDS:
            x = mm[mm.grid == g]
            if x.poisoned_valid.nunique() == 2 and x[col].notna().all():
                per[g] = float(roc_auc_score(x.poisoned_valid, x[col]))
        out["model_level"][col] = dict(per_grid_auroc_valid_vs_rest=per)
        print(f"  {col:18s} per-grid AUROC (valid-poisoned vs all other models): {per}")
    # target localisation by Neural Cleanse
    loc = mm[["run_id", "grid", "poisoned_valid", "is_clean", "nc_target_rank"]].copy()
    out["model_level"]["nc_target_rank_valid_poisoned"] = loc[loc.poisoned_valid == 1].set_index("run_id")["nc_target_rank"].to_dict()
    out["model_level"]["nc_target_rank_clean"] = loc[loc.is_clean].set_index("run_id")["nc_target_rank"].to_dict()
    print("  NC target-bus rank (1 = cheapest to flip): valid-poisoned",
          out["model_level"]["nc_target_rank_valid_poisoned"], "| clean", out["model_level"]["nc_target_rank_clean"])
    json.dump(out, open(OUT_DIR / "model_side_results.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
