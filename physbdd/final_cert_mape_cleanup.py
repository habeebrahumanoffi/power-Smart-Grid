"""
Step 6 — MAPE cleanup for final reporting.

Does NOT touch any historical raw result file (reports/phase1/comparison_table.csv
etc. are untouched). Produces a cleaned headline table with MAPE removed and
nRMSE added, plus an explicit note on why MAPE is unsuitable here.
"""
import sys

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "reports" / "final_certificate"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build():
    df = pd.read_csv(ROOT / "reports" / "phase1" / "comparison_table.csv")
    # nRMSE = RMSE / (max-min of the true target range) -- reuse the range implicit
    # in the model's own y_true, per grid, computed once from the PINN's saved predictions
    # (same y_true for all 3 models on a given grid, since it's the shared test split).
    nrmse = {}
    for grid in df.grid.unique():
        preds = np.load(ROOT / "reports" / "pinn" / f"{grid}_pinn_predictions.npz")
        y_true = preds["y_true"]
        nrmse[grid] = float(y_true.max() - y_true.min())

    df = df.copy()
    df["nRMSE_%"] = df.apply(lambda r: 100 * r["RMSE"] / nrmse[r["grid"]], axis=1)
    clean = df[["grid", "model", "MAE", "RMSE", "R2", "nRMSE_%"]]
    clean.to_csv(OUT_DIR / "table2_prediction_performance_cleaned.csv", index=False)

    note = (
        "# MAPE Cleanup Note\n\n"
        "The original `reports/phase1/comparison_table.csv` MAPE_% column (unchanged, not deleted) "
        "shows values up to 824% on IEEE39. This is a known mathematical artifact: MAPE divides by "
        "the true value itself, and voltage-angle targets pass through near-zero on many samples -- a "
        "tiny denominator inflates the percentage error even when the absolute error is small. This "
        "does not reflect a real 824% prediction failure.\n\n"
        "**For all final/paper-facing tables, MAPE is dropped in favor of MAE, RMSE, R^2, and nRMSE% "
        "(RMSE normalized by the true target's observed range, grid-independent scale-free comparison).** "
        "See `table2_prediction_performance_cleaned.csv`.\n"
    )
    with open(OUT_DIR / "mape_cleanup_note.md", "w") as f:
        f.write(note)
    print(clean.to_string(index=False))
    print(f"\nsaved -> {OUT_DIR / 'table2_prediction_performance_cleaned.csv'}")


if __name__ == "__main__":
    build()
