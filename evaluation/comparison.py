"""
Cross-model Phase-1 comparison: Random Forest vs SVR vs PINN, on identical
test splits, across all three grids.

The physics-residual check is computed here for *every* model, including RF
and SVR, which were never trained with any physics awareness -- this is the
number that actually distinguishes the PINN, independent of raw MAE/RMSE/R2
ranking (see reports/phase1/PHASE1_CONCLUSION.md for the write-up).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import regression_report, split_vm_va  # noqa: E402
from pinn.evaluate import physics_residual_stats  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
BASELINE_DIR = ROOT / "reports" / "baseline"
PINN_DIR = ROOT / "reports" / "pinn"
OUT_DIR = ROOT / "reports" / "phase1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GRIDS = ["ieee14", "ieee39", "ieee118"]
MODEL_FILES = {
    "RandomForest": (BASELINE_DIR, "random_forest"),
    "SVR": (BASELINE_DIR, "svr"),
    "PINN": (PINN_DIR, "pinn"),
}


def _physics_residual_for(y_true, y_pred, n_bus, G, B):
    V_true, th_true = split_vm_va(y_true, n_bus)
    V_pred, th_pred = split_vm_va(y_pred, n_bus)
    stats, per_sample, _, _ = physics_residual_stats(V_pred, th_pred, V_true, th_true, G, B)
    return stats, per_sample


def build_comparison_table() -> pd.DataFrame:
    rows = []
    per_sample_store = {}  # (grid, model) -> {"sq_err": ..., "phys_residual": ...}

    for grid in GRIDS:
        with open(PROCESSED_DIR / grid / "metadata.json") as f:
            n_bus = json.load(f)["n_bus"]
        G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()

        for model_name, (folder, tag) in MODEL_FILES.items():
            pred_path = folder / f"{grid}_{tag}_predictions.npz"
            metrics_path = folder / f"{grid}_{tag}_metrics.json"
            if not pred_path.exists():
                print(f"  [skip] {pred_path} not found")
                continue
            preds = np.load(pred_path)
            with open(metrics_path) as f:
                m = json.load(f)

            y_true, y_pred = preds["y_true"], preds["y_pred"]
            phys_stats, phys_per_sample = _physics_residual_for(y_true, y_pred, n_bus, G, B)
            sq_err_per_sample = ((y_true - y_pred) ** 2).mean(axis=1)

            per_sample_store[(grid, model_name)] = {
                "sq_err": sq_err_per_sample, "phys_residual": phys_per_sample,
            }

            rows.append({
                "grid": grid, "model": model_name,
                "MAE": m["overall"]["MAE"], "RMSE": m["overall"]["RMSE"],
                "R2": m["overall"]["R2"], "MAPE_%": m["overall"]["MAPE"],
                "Vm_R2": m["voltage_magnitude"]["R2"], "Va_R2": m["voltage_angle"]["R2"],
                "physics_residual_mean": phys_stats["residual_mean"],
                "physics_residual_p95": phys_stats["residual_p95"],
                "physics_residual_max": phys_stats["residual_max"],
                "train_time_s": m["train_time_s"],
                "inference_ms_per_sample": m["inference_time_s_per_sample"] * 1e3,
                "n_test": m["n_test"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "comparison_table.csv", index=False)
    df.to_json(OUT_DIR / "comparison_table.json", orient="records", indent=2)

    np.savez_compressed(
        OUT_DIR / "per_sample_arrays.npz",
        **{f"{g}__{m}__sq_err": v["sq_err"] for (g, m), v in per_sample_store.items()},
        **{f"{g}__{m}__phys_residual": v["phys_residual"] for (g, m), v in per_sample_store.items()},
    )

    print(df.to_string(index=False))
    print(f"\nsaved -> {OUT_DIR / 'comparison_table.csv'}")
    return df


if __name__ == "__main__":
    build_comparison_table()
