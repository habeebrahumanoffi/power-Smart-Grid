"""
Phase 8 — re-run the EXISTING certificate decision rule (physbdd/certificate.py's
thresholds, unmodified) on the retuned PFIS score instead of the original.
No certificate logic is changed; only the input score differs.
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.certificate import FLAGGED_RATE_TRUSTED_MAX, FLAGGED_RATE_POISONED_MIN, MIN_D4_IOU_FOR_POISONED  # noqa: E402
from physbdd.phase8_retune import load_grid, fuse, GRIDS, OUT_DIR, PHASE5_DIR  # noqa: E402


def certify_retuned(grid: str, weights: dict) -> dict:
    df = load_grid(grid)
    pfis = fuse(df, weights)
    mask = df["triggered"].to_numpy().astype(bool)

    # same procedure as physbdd/certificate.py: tau = 95th pct of PFIS on the
    # non-triggered subset, decision from the OVERALL flagged rate.
    tau = float(np.quantile(pfis[~mask], 0.95)) if (~mask).any() else float(np.median(pfis))
    flagged_rate_overall = float((pfis > tau).mean())

    with open(PHASE5_DIR / f"{grid}_d4_summary.json") as f:
        d4_summary = json.load(f)
    d4_coherent = d4_summary["recovered_scale_range"] is not None and d4_summary["dim_iou"] > MIN_D4_IOU_FOR_POISONED

    if flagged_rate_overall < FLAGGED_RATE_TRUSTED_MAX:
        status = "TRUSTED"
    elif flagged_rate_overall >= FLAGGED_RATE_POISONED_MIN and d4_coherent:
        status = "POISONED"
    else:
        status = "SUSPICIOUS"

    with open(PHASE5_DIR / f"{grid}_certificate.json") as f:
        original = json.load(f)

    return {"grid": grid, "original_status": original["status"], "original_flagged_rate": original["flagged_rate_overall"],
            "retuned_status": status, "retuned_flagged_rate": flagged_rate_overall, "retuned_tau": tau,
            "weights_used": weights}


if __name__ == "__main__":
    with open(OUT_DIR / "selected_weights.json") as f:
        selected = json.load(f)
    results = {g: certify_retuned(g, selected["weights"]) for g in GRIDS}
    with open(OUT_DIR / "certificate_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    for g, r in results.items():
        print(f"[{g}] Original={r['original_status']} ({r['original_flagged_rate']:.3f}) -> "
              f"Retuned={r['retuned_status']} ({r['retuned_flagged_rate']:.3f})")
