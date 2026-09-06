"""
Phase 5.7 — Integrity Certificate.

Aggregates PFIS (Phase 5.6) into a single model-level decision: TRUSTED /
SUSPICIOUS / POISONED (Ch. 9.5 decision logic). Input is PFIS only — no
model retraining, no new detector computation.
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPORTS_DIR = ROOT / "reports" / "phase5"
GRIDS = ["ieee14", "ieee39", "ieee118"]

# an operator wouldn't know which samples are "triggered" in deployment --
# the certificate is decided from the OVERALL flagged rate across all test
# samples, not a triggered/clean breakdown (that breakdown was for scoring
# D1-D4 individually, upstream of this module).
FLAGGED_RATE_TRUSTED_MAX = 0.08     # close to the ~0.05 FPR calibration target
FLAGGED_RATE_POISONED_MIN = 0.12
MIN_D4_IOU_FOR_POISONED = 0.0       # any non-empty coherent D4 region counts


def certify(grid: str) -> dict:
    pfis_df = pd.read_csv(REPORTS_DIR / f"{grid}_pfis_scores.csv")
    with open(REPORTS_DIR / f"{grid}_pfis_summary.json") as f:
        pfis_summary = json.load(f)
    with open(REPORTS_DIR / f"{grid}_d4_summary.json") as f:
        d4_summary = json.load(f)

    tau = pfis_summary["tau_pfis"]
    flagged_rate_overall = float((pfis_df["PFIS"] > tau).mean())
    d4_coherent = d4_summary["recovered_scale_range"] is not None and d4_summary["dim_iou"] > MIN_D4_IOU_FOR_POISONED

    if flagged_rate_overall < FLAGGED_RATE_TRUSTED_MAX:
        status = "TRUSTED"
    elif flagged_rate_overall >= FLAGGED_RATE_POISONED_MIN and d4_coherent:
        status = "POISONED"
    else:
        status = "SUSPICIOUS"

    cert = {
        "grid": grid, "status": status, "flagged_rate_overall": flagged_rate_overall,
        "tau_pfis": tau, "d4_coherent_region_found": d4_coherent,
        "d4_recovered_dims": d4_summary["recovered_dims"], "d4_dim_iou_reference_only": d4_summary["dim_iou"],
        "evidence": {
            "D1_fp_rate_on_clean_model": None,  # filled below
        },
    }
    with open(REPORTS_DIR / f"{grid}_d1_summary.json") as f:
        d1_summary = json.load(f)
    cert["evidence"]["D1_fp_rate_on_clean_model"] = d1_summary["fp_rate_on_clean_model"]
    cert["evidence"]["D1_tpr_on_triggered"] = d1_summary["tpr_on_triggered_poisoned_samples"]

    with open(REPORTS_DIR / f"{grid}_certificate.json", "w") as f:
        json.dump(cert, f, indent=2)
    print(f"[{grid}] CERTIFICATE: {status}  (flagged_rate={flagged_rate_overall:.3f}, "
          f"D4_coherent={d4_coherent}, tau={tau:.3f})")
    return cert


if __name__ == "__main__":
    certs = {g: certify(g) for g in GRIDS}
    with open(REPORTS_DIR / "certificates_all_grids.json", "w") as f:
        json.dump(certs, f, indent=2)
