"""
Evaluate the pre-registered D3 "novel bus" detector (v2/stage3/PREREG_D3_NOVEL_BUS.md, committed 9d20807
before any evaluation). Reads D3 top-5 bus sets from reports/v2_stage3/features/*.npz (s3_extract.py).

Clean reference: top-5 sets of the clean models of seeds 1-6 only (never updated).
  C = union of those sets; f(b) = fraction of the 6 clean dev models whose top-5 contains b.
  novel_count  = |top5 \\ C|            (primary; decision rule: flag if >= 1)
  novel_weight = sum_{b in top5} 1-f(b) (AUROC only)
Sets: semi-blind = seeds 7-10 (all grids); blind = seeds 11-15 (wherever they exist).
Success per grid on the blind set: detection >= 0.8 and <= 1 false positive among clean models.

Writes reports/v2_stage3/novel_bus_scores.csv and novel_bus_results.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "v2" / "phase_g_adaptive_stats"))
from statistics_g4 import auroc  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402

FEAT = ROOT / "reports" / "v2_stage3" / "features"
POP = ROOT / "reports" / "v2_population"
OUT = ROOT / "reports" / "v2_stage3"
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--version", default="v1", choices=["v1", "v2", "v3"])
_A = _ap.parse_args()
if _A.version == "v1":   # PREREG_D3_NOVEL_BUS.md (9d20807)
    DEV = range(1, 7)
    SETS = {"semi_blind_7_10": range(7, 11), "blind_11_15": range(11, 16)}
    FP_MAX_COUNT, FP_MAX_RATE, TAG, GRIDS = 1, None, "", ["ieee14", "ieee39", "ieee118"]
elif _A.version == "v2":  # PREREG_D3_NOVEL_BUS_V2.md (de6298a): 15-model reference, blind seeds 16-25, FP rate <= 0.1
    DEV = range(1, 16)
    SETS = {"blind_16_25": range(16, 26)}
    FP_MAX_COUNT, FP_MAX_RATE, TAG, GRIDS = None, 0.1, "_v2", ["ieee14", "ieee39"]
else:                    # PREREG_D3_NOVEL_BUS_V3_IEEE118.md: 10-model IEEE118 reference, blind seeds 11-20, FP rate <= 0.1
    DEV = range(1, 11)
    SETS = {"blind_11_20": range(11, 21)}
    FP_MAX_COUNT, FP_MAX_RATE, TAG, GRIDS = None, 0.1, "_v3", ["ieee118"]


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def main():
    rows = []
    for grid in GRIDS:
        for d in sorted((POP / grid).glob(f"{grid}_s*")):
            man = json.load(open(d / "manifest.json"))
            f = FEAT / f"{man['run_id']}.npz"
            if man["status"] != "success" or not f.exists():
                continue
            rows.append(dict(run_id=man["run_id"], grid=grid, seed=man["seed"], variant=man["variant"],
                             top5=[int(b) for b in np.load(f)["top_buses"]]))
    df = pd.DataFrame(rows)
    out_rows, results = [], {}
    for grid, d in df.groupby("grid"):
        ref = d[(d.variant == "clean") & d.seed.isin(DEV)]
        assert len(ref) == len(DEV), (grid, len(ref))
        C = set().union(*[set(t) for t in ref.top5])
        freq = {b: sum(b in set(t) for t in ref.top5) / len(ref) for b in C}
        tb = AttackConfig(grid=grid).trigger.target_bus
        for _, r in d.iterrows():
            novel = [b for b in r.top5 if b not in C]
            out_rows.append(dict(run_id=r.run_id, grid=grid, seed=r.seed, variant=r.variant,
                                 attacked=int(r.variant != "clean"), novel_count=len(novel),
                                 novel_weight=sum(1 - freq.get(b, 0.0) for b in r.top5), flagged=int(len(novel) >= 1),
                                 novel_buses=novel, target_in_novel=int(tb in novel), top5=r.top5))
        results[grid] = {"clean_reference_set_C": sorted(C), "target_bus": tb}
    S = pd.DataFrame(out_rows)
    S.to_csv(OUT / f"novel_bus_scores{TAG}.csv", index=False)
    for grid, d in S.groupby("grid"):
        for name, seeds in SETS.items():
            e = d[d.seed.isin(seeds)]
            if e.empty:
                continue
            att, cl = e[e.attacked == 1], e[e.attacked == 0]
            tp, fp = int(att.flagged.sum()), int(cl.flagged.sum())
            det, fpr = tp / len(att), fp / len(cl)
            res = dict(n_attacked=len(att), n_clean=len(cl), detected=tp, detection=round(det, 3),
                       detection_wilson95=wilson(tp, len(att)), false_pos=fp, fpr=round(fpr, 3),
                       fpr_wilson95=wilson(fp, len(cl)),
                       auroc_novel_weight=round(float(auroc(e.novel_weight.values.astype(float), e.attacked.values)), 3),
                       target_in_novel_among_flagged=f"{int(att[att.flagged == 1].target_in_novel.sum())}/{tp}",
                       clean_novel_buses=sorted({b for x in cl.novel_buses for b in x}))
            if name.startswith("blind"):
                ok_fp = (fp <= FP_MAX_COUNT) if FP_MAX_COUNT is not None else (fpr <= FP_MAX_RATE)
                res["lead_confirmed"] = bool(det >= 0.8 and ok_fp)
            results[grid][name] = res
    if _A.version in ("v2", "v3"):   # secondary, descriptive: growth of the clean reference set with its size
        for grid, d in df.groupby("grid"):
            cl = d[(d.variant == "clean") & d.seed.isin(DEV)].sort_values("seed")
            results[grid]["reference_size_curve"] = {k: len(set().union(*[set(t) for t in cl.top5.iloc[:k]]))
                                                     for k in (3, 6, 9, 12, 15) if k <= len(cl)}
    json.dump(results, open(OUT / f"novel_bus_results{TAG}.json", "w"), indent=2)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
