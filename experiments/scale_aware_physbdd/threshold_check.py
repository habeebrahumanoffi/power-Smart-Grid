"""
Follow-up to Step F: before declaring the combined candidate's N-1 FPR
regression a failure, check (same discipline as reports/final_certificate/
final_cert_threshold_sweep.py) whether a stricter validation-calibrated
threshold recovers an acceptable N-1 FPR without losing the AUROC gain.
Validation-only calibration; test/N-1 are evaluation-only throughout.
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as E  # noqa: E402

OUT_DIR = E.OUT_DIR
TARGET_FPRS = [0.05, 0.03, 0.02, 0.01, 0.005]


def run():
    basic, val_idx_g, test_idx_g, adaptive, n1 = E.load_all()
    scales = E.fit_scales(basic, val_idx_g)
    sel = json.load(open(OUT_DIR / "selected_config.json"))

    rows = []
    for g in E.GRIDS:
        w = dict(sel["step_F_combined_base_weights"])
        if sel["step_E_D4_useful_by_grid"][g]:
            w["D4"] = 0.2
            tot = sum(w.values()); w = {k: v / tot for k, v in w.items()}
        kwargs = {"weights": w, "alpha": sel["step_D_best_alpha"], "use_entropy": sel["step_F_use_entropy"]}

        f = basic[g]; vi, ti = val_idx_g[g], test_idx_g[g]
        all_scores = E.score_combo(f, g, scales, **kwargs)
        val_scores, val_labels = all_scores[vi], f["labels"][vi]
        test_scores, test_labels = all_scores[ti], f["labels"][ti]
        nf = n1[g]
        n1_scores = E.score_combo(nf, g, scales, **kwargs)

        v1_n1 = pd.read_csv(Path(__file__).resolve().parents[2] / "reports" / "certificate_recalibration" / "n1_fp_analysis.csv")
        v1_ref = v1_n1[(v1_n1.grid == g) & (v1_n1.version == "v1")].fpr_top10pct_highest_load.values[0]

        for target_fpr in TARGET_FPRS:
            tau = E.fpr_tau(val_labels, val_scores, target_fpr)
            bm = E._metrics(test_labels, test_scores, tau)
            n1_fpr = float((n1_scores[nf["top10_load_idx"]] > tau).mean())
            rows.append({"grid": g, "target_val_fpr": target_fpr, "tau": tau,
                         "basic_tpr": bm["recall"], "basic_f1": bm["f1"], "basic_fpr": bm["fpr"],
                         "n1_top10_fpr": n1_fpr, "v1_n1_top10_fpr_reference": v1_ref,
                         "meets_or_beats_v1_n1_fpr": n1_fpr <= v1_ref})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "threshold_sweep.csv", index=False)
    print(df.round(4).to_string(index=False))

    # first (highest target_fpr / most sensitive) point per grid that matches v1's N-1 FPR
    decision = {}
    for g in E.GRIDS:
        sub = df[df.grid == g].sort_values("target_val_fpr", ascending=False)
        ok = sub[sub.meets_or_beats_v1_n1_fpr]
        if ok.empty:
            decision[g] = {"recoverable": False, "reason": "no tested threshold brings N-1 FPR to or below v1's"}
        else:
            row = ok.iloc[0]
            v1_basic = pd.read_csv(Path(__file__).resolve().parents[2] / "reports" / "certificate_recalibration" / "certificate_metrics.csv")
            v1_tpr = v1_basic[(v1_basic.grid == g) & (v1_basic.version == "v1") & (v1_basic.attack == "basic")].tpr.values[0]
            decision[g] = {"recoverable": True, "target_val_fpr": float(row.target_val_fpr),
                           "tpr_at_matched_threshold": float(row.basic_tpr), "v1_baseline_tpr": float(v1_tpr),
                           "beats_v1_tpr": bool(row.basic_tpr >= v1_tpr)}
    with open(OUT_DIR / "threshold_sweep_decision.json", "w") as f:
        json.dump(decision, f, indent=2)
    print(json.dumps(decision, indent=2))
    return df, decision


if __name__ == "__main__":
    run()
