"""
Stage 2 summary: outcome table per run, clean seed variance, effective rate per
config with Wilson intervals, completeness. Reads manifests/metrics only.

CLI: python v2/stage2/summarize_population.py [--grid ieee14]
Writes reports/v2_population/population_summary.{csv,json}
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
POP = ROOT / "reports" / "v2_population"


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def load(grids):
    rows = []
    for g in grids:
        for d in sorted((POP / g).glob(f"{g}_s*")):
            mp = d / "manifest.json"
            if not mp.exists():
                continue
            m = json.loads(mp.read_text())
            row = dict(run_id=m["run_id"], grid=g, seed=m["seed"], variant=m["variant"], mode=m["mode"],
                       status=m["status"], train_time_s=m.get("train_time_s"))
            xp = d / "metrics.json"
            if m["status"] == "success" and xp.exists():
                x = json.loads(xp.read_text())
                row.update(R2=x["R2"], resid_mean=x["physics_residual"]["residual_mean"],
                           ks_vs_seed42_clean=x["ks_vs_seed42_clean"])
                if m["variant"] != "clean":
                    a = x["asr_audit_vs_paired_clean"]
                    row.update(outcome_class=x["outcome_class"], lift=a["lift_vs_honest"], asr=a["asr_reported"],
                               asr_paired_clean=a["asr_honest"], shift_trig=a["shift_ratio_trig"],
                               delta_r2=x["delta_r2_vs_paired_clean"], ks_paired=x["ks_vs_paired_clean"])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=None)
    a = ap.parse_args()
    grids = [a.grid] if a.grid else [g for g in ["ieee14", "ieee39", "ieee118"] if (POP / g).exists()]
    df = load(grids)
    if df.empty:
        print("no runs yet")
        return
    df.to_csv(POP / "population_summary.csv", index=False)
    out = {}
    for g in grids:
        d = df[df.grid == g]
        ok = d[d.status == "success"]
        clean = ok[ok.variant == "clean"]
        s = {"n_runs": int(len(d)), "n_success": int(len(ok)), "n_failed": int((d.status == "failed").sum()),
             "n_running_or_other": int((~d.status.isin(["success", "failed"])).sum()),
             "n_clean": int(len(clean))}
        if len(clean):
            s["clean_R2_mean"] = float(clean.R2.mean())
            s["clean_R2_sd"] = float(clean.R2.std(ddof=1)) if len(clean) > 1 else None
            s["clean_resid_mean_mean"] = float(clean.resid_mean.mean())
            s["clean_resid_mean_sd"] = float(clean.resid_mean.std(ddof=1)) if len(clean) > 1 else None
            s["clean_ks_vs_seed42_mean"] = float(clean.ks_vs_seed42_clean.mean())
        for v in sorted(set(ok.variant) - {"clean"}):
            p = ok[ok.variant == v]
            cls = p.outcome_class.value_counts().to_dict()
            eff = int(sum(cls.get(k, 0) for k in ("effective_stealthy", "effective_visible")))
            lo, hi = wilson(eff, len(p))
            s[f"variant_{v}"] = {"n": int(len(p)), "classes": cls, "effective": eff,
                                 "effective_rate": eff / len(p), "wilson95": [lo, hi],
                                 "lift_mean": float(p.lift.mean()), "lift_sd": float(p.lift.std(ddof=1)) if len(p) > 1 else None,
                                 "ks_paired_mean": float(p.ks_paired.mean()), "delta_r2_max": float(p.delta_r2.max())}
        out[g] = s
    (POP / "population_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    cols = ["run_id", "variant", "mode", "status", "R2", "outcome_class", "lift", "asr", "asr_paired_clean",
            "delta_r2", "ks_paired", "train_time_s"]
    print(df[[c for c in cols if c in df.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
