"""
Final Certificate Decision — Step 3/4: formal decision package.

Reuses certificate_recalibration's already-validated comparison (source of
truth, not recomputed) plus this phase's own threshold-sweep and
split-stability results. Produces the exact output files the finalization
prompt asked for, applying the pre-stated decision rule mechanically to
the evidence rather than picking an answer first.
"""
import json
import sys

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CERTRECAL_DIR = ROOT / "reports" / "certificate_recalibration"
OUT_DIR = ROOT / "reports" / "final_certificate"
GRIDS = ["ieee14", "ieee39", "ieee118"]

# Pre-stated decision rule (fixed before viewing whether it favors v1 or v2):
# choose v2 ONLY if detection improvement is meaningful AND N-1/legitimate FPR
# stays operationally acceptable (defined here as: no worse than v1's own N-1
# FPR by more than a small margin, OR recoverable via threshold tuning
# without collapsing detection below v1's baseline).
FPR_ACCEPTABLE_MARGIN = 0.02  # v2's N-1 FPR must be within +2pp of v1's to be "acceptable" as-is


def build():
    n1 = pd.read_csv(CERTRECAL_DIR / "n1_fp_analysis.csv")
    metrics = pd.read_csv(CERTRECAL_DIR / "certificate_metrics.csv")
    sweep_decision = json.load(open(OUT_DIR / "v2_threshold_sweep_decision.json"))

    # PFIS_COMPARISON.csv -- one row per grid x version, pooling basic+adaptive means
    rows = []
    for g in GRIDS:
        for version in ["v1", "v2"]:
            gm = metrics[(metrics.grid == g) & (metrics.version == version)]
            basic = gm[gm.attack == "basic"].iloc[0]
            adaptive_mean = gm[gm.attack.str.startswith("adaptive")][["tpr", "f1", "fpr"]].mean()
            n1_row = n1[(n1.grid == g) & (n1.version == version)].iloc[0]
            rows.append({
                "grid": g, "version": version,
                "basic_auroc": basic.roc_auc, "basic_pr_auc": basic.pr_auc,
                "basic_precision": basic.precision, "basic_recall": basic.recall, "basic_f1": basic.f1,
                "basic_tpr": basic.tpr, "basic_fpr": basic.fpr, "basic_fnr": basic.fnr,
                "adaptive_mean_tpr": adaptive_mean.tpr, "adaptive_mean_f1": adaptive_mean.f1,
                "adaptive_mean_fpr": adaptive_mean.fpr,
                "n1_top10_fpr": n1_row.fpr_top10pct_highest_load,
            })
    pfis_comparison = pd.DataFrame(rows)
    pfis_comparison.to_csv(OUT_DIR / "PFIS_COMPARISON.csv", index=False)

    # CERTIFICATE_COMPARISON.csv -- reuse existing certificate_decisions.csv directly
    cert_decisions = pd.read_csv(CERTRECAL_DIR / "certificate_decisions.csv")
    cert_decisions.to_csv(OUT_DIR / "CERTIFICATE_COMPARISON.csv", index=False)

    # Decision rule application
    n1_gap = {g: float(n1[(n1.grid == g) & (n1.version == "v2")].fpr_top10pct_highest_load.iloc[0] -
                        n1[(n1.grid == g) & (n1.version == "v1")].fpr_top10pct_highest_load.iloc[0]) for g in GRIDS}
    v2_as_is_acceptable = all(gap <= FPR_ACCEPTABLE_MARGIN for gap in n1_gap.values())
    v2_recoverable_via_threshold = (
        sweep_decision["found"] and
        sweep_decision.get("mean_basic_tpr_at_point", 0) >=
        pfis_comparison[pfis_comparison.version == "v1"].basic_tpr.mean()
    )

    if v2_as_is_acceptable:
        decision, reason = "v2", "v2's N-1 FPR is already within the acceptable margin of v1's at its original threshold."
    elif v2_recoverable_via_threshold:
        decision, reason = "v2_recalibrated", "A stricter v2 threshold matches v1's N-1 FPR without losing detection below v1's baseline."
    else:
        decision, reason = "v1", (
            "v2's N-1 FPR exceeds the acceptable margin as-is (gap: " + json.dumps({k: round(v, 4) for k, v in n1_gap.items()}) +
            "), and the threshold sweep shows recovering it requires a threshold so strict that v2's mean basic-attack "
            f"TPR collapses to {sweep_decision.get('mean_basic_tpr_at_point', float('nan')):.4f}, "
            f"BELOW v1's own baseline TPR ({pfis_comparison[pfis_comparison.version == 'v1'].basic_tpr.mean():.4f}). "
            "The detection-vs-false-alarm trade-off is not resolvable by threshold tuning alone."
        )

    final_config = {
        "decision": decision, "deployed_version": "v1" if decision == "v1" else "v2",
        "reason": reason, "n1_fpr_gap_v2_minus_v1": n1_gap,
        "v1_mean_basic_tpr": float(pfis_comparison[pfis_comparison.version == "v1"].basic_tpr.mean()),
        "v2_mean_basic_tpr_original_threshold": float(pfis_comparison[pfis_comparison.version == "v2"].basic_tpr.mean()),
        "v2_mean_basic_tpr_at_n1_matched_threshold": sweep_decision.get("mean_basic_tpr_at_point"),
        "production_code": "physbdd/pfis_version.py:PFIS_VERSION",
        "decision_rule": f"choose v2 only if N-1 FPR gap <= {FPR_ACCEPTABLE_MARGIN} as-is, OR a stricter threshold "
                          "matches v1's N-1 FPR without dropping detection below v1's own baseline; else keep v1 "
                          "deployed and retain v2 as a documented high-sensitivity research variant",
    }
    with open(OUT_DIR / "selected_final_configuration.json", "w") as f:
        json.dump(final_config, f, indent=2)
    print(json.dumps(final_config, indent=2))
    return final_config


if __name__ == "__main__":
    build()
