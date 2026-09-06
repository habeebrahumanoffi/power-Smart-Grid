"""
Final Certificate Decision — Step 2: PFIS-v2 threshold sweep.

Question: can a STRICTER operating point on v2's own ROC curve bring its
N-1/high-load FPR back down toward v1's level, while still beating v1 on
detection at that matched-FPR point? v1's threshold is NOT re-swept -- it
stays exactly as selected in reports/certificate_recalibration/ (the
existing source of truth, reused not recomputed). Only v2's threshold
varies here.

All threshold selection still uses ONLY the validation split; N-1/basic/
adaptive evaluation is unchanged, out-of-sample data, exactly as in
physbdd/certrecal_calibration.py (reused functions, not re-implemented).
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.phase8_retune import load_grid, split_val_test, fuse as fuse_df  # noqa: E402
from physbdd.phase8_phase7_check import raw_scores_for_checkpoint  # noqa: E402
from physbdd.certrecal_pfis_v2 import PFIS_V1_WEIGHTS, PFIS_V2_WEIGHTS, score_clean_model  # noqa: E402
from physbdd.certrecal_calibration import fpr_constrained_threshold, _metrics  # noqa: E402
from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP  # noqa: E402

OUT_DIR = ROOT / "reports" / "final_certificate"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]

# v1's already-selected reference point (reused, not recomputed)
with open(ROOT / "reports" / "certificate_recalibration" / "selected_thresholds.json") as f:
    V1_INFO = json.load(f)["v1"]
V1_TAU = V1_INFO["global_threshold"]
V1_N1_TOP10_FPR = {row["grid"]: row["fpr_top10pct_highest_load"] for row in
                    pd.read_csv(ROOT / "reports" / "certificate_recalibration" / "n1_fp_analysis.csv")
                    .query("version=='v1'").to_dict("records")}

SWEEP_TARGET_FPRS = [0.05, 0.04, 0.03, 0.025, 0.02, 0.015, 0.01, 0.0075, 0.005]


def sweep() -> pd.DataFrame:
    val_all = [split_val_test(load_grid(g))[0] for g in GRIDS]
    pooled_val = pd.concat(val_all, ignore_index=True)
    v2_val_scores = fuse_df(pooled_val, PFIS_V2_WEIGHTS)
    v2_val_labels = pooled_val["triggered"].to_numpy()

    n1_clean = {g: score_clean_model(g) for g in GRIDS}
    basic_test = {g: split_val_test(load_grid(g))[1] for g in GRIDS}
    adaptive_raw = {(g, mu): raw_scores_for_checkpoint(g, mu) for g in GRIDS for mu in DEFAULT_MU_SWEEP}

    rows = []
    for target_fpr in SWEEP_TARGET_FPRS:
        tau = fpr_constrained_threshold(v2_val_labels, v2_val_scores, target_fpr)
        for g in GRIDS:
            top10 = n1_clean[g]["top10_load_idx"]
            n1_scores = sum(PFIS_V2_WEIGHTS[d] * n1_clean[g][d] for d in ["D1", "D2", "D3", "D4"])
            n1_top10_fpr = float((n1_scores[top10] > tau).mean())

            test_df = basic_test[g]
            basic_scores = fuse_df(test_df, PFIS_V2_WEIGHTS)
            basic_m = _metrics(test_df["triggered"].to_numpy(), basic_scores, tau)

            mu_metrics = []
            for mu in DEFAULT_MU_SWEEP:
                raw = adaptive_raw[(g, mu)]
                labels = raw["labels"]
                if labels.sum() == 0 or labels.sum() == len(labels):
                    continue
                scores = sum(PFIS_V2_WEIGHTS[d] * raw[d] for d in ["D1", "D2", "D3", "D4"])
                mu_metrics.append(_metrics(labels, scores, tau))
            adaptive_tpr = float(np.mean([m["tpr"] for m in mu_metrics])) if mu_metrics else float("nan")
            adaptive_f1 = float(np.mean([m["f1"] for m in mu_metrics])) if mu_metrics else float("nan")

            rows.append({"target_val_fpr": target_fpr, "tau_v2": tau, "grid": g,
                         "n1_top10_fpr_v2": n1_top10_fpr, "n1_top10_fpr_v1_reference": V1_N1_TOP10_FPR[g],
                         "matches_or_beats_v1_n1_fpr": n1_top10_fpr <= V1_N1_TOP10_FPR[g],
                         "basic_tpr": basic_m["tpr"], "basic_f1": basic_m["f1"], "basic_fpr": basic_m["fpr"],
                         "adaptive_mean_tpr": adaptive_tpr, "adaptive_mean_f1": adaptive_f1})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v2_threshold_sweep.csv", index=False)
    return df


def find_matched_point(df: pd.DataFrame) -> dict:
    """Strictest (highest target_val_fpr, i.e. least conservative) point where
    v2's N-1 FPR <= v1's on EVERY grid -- if none exists, report that
    honestly rather than picking the closest miss."""
    per_target = df.groupby("target_val_fpr").agg(
        all_grids_match=("matches_or_beats_v1_n1_fpr", "all"),
        mean_basic_tpr=("basic_tpr", "mean"), mean_basic_f1=("basic_f1", "mean"),
        mean_adaptive_tpr=("adaptive_mean_tpr", "mean")).reset_index()
    candidates = per_target[per_target.all_grids_match].sort_values("target_val_fpr", ascending=False)
    if candidates.empty:
        result = {"found": False, "reason": "No tested target-FPR brings v2's N-1 top10 FPR to or below "
                                              "v1's on ALL 3 grids simultaneously within the swept range "
                                              f"({SWEEP_TARGET_FPRS[-1]}-{SWEEP_TARGET_FPRS[0]})."}
    else:
        best = candidates.iloc[0]
        result = {"found": True, "target_val_fpr": float(best.target_val_fpr),
                  "mean_basic_tpr_at_point": float(best.mean_basic_tpr),
                  "mean_basic_f1_at_point": float(best.mean_basic_f1),
                  "mean_adaptive_tpr_at_point": float(best.mean_adaptive_tpr)}
    with open(OUT_DIR / "v2_threshold_sweep_decision.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    df = sweep()
    print(df.round(4).to_string(index=False))
    find_matched_point(df)
