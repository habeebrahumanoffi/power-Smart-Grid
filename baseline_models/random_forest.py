"""Random Forest baseline: predicts the full (V, theta) state vector from load."""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import regression_report, split_vm_va  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports" / "baseline"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def train_and_evaluate(grid: str) -> dict:
    split_dir = PROCESSED_DIR / grid / "splits"
    data = np.load(split_dir / "classical.npz")
    y_scaler = joblib.load(split_dir / "classical_y_scaler.joblib")
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]

    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test_raw = data["X_test"], data["y_test_raw"]

    model = RandomForestRegressor(
        n_estimators=300, max_depth=None, min_samples_leaf=2,
        n_jobs=-1, random_state=42,
    )

    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    t0 = time.time()
    y_pred_scaled = model.predict(X_test)
    inference_time = (time.time() - t0) / len(X_test)

    y_pred = y_scaler.inverse_transform(y_pred_scaled)

    overall = regression_report(y_test_raw, y_pred)
    vm_true, va_true = split_vm_va(y_test_raw, n_bus)
    vm_pred, va_pred = split_vm_va(y_pred, n_bus)
    vm_report = regression_report(vm_true, vm_pred)
    va_report = regression_report(va_true, va_pred)

    result = {
        "grid": grid, "model": "RandomForest",
        "train_time_s": train_time, "inference_time_s_per_sample": inference_time,
        "overall": overall, "voltage_magnitude": vm_report, "voltage_angle": va_report,
        "n_train": len(X_train), "n_test": len(X_test),
    }

    np.savez_compressed(
        REPORTS_DIR / f"{grid}_random_forest_predictions.npz",
        y_true=y_test_raw, y_pred=y_pred,
        feature_importances=model.feature_importances_,
    )
    with open(REPORTS_DIR / f"{grid}_random_forest_metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"[{grid}] RandomForest: MAE={overall['MAE']:.5f} RMSE={overall['RMSE']:.5f} "
          f"R2={overall['R2']:.5f} MAPE={overall['MAPE']:.3f}% "
          f"train={train_time:.2f}s infer={inference_time * 1e3:.3f}ms/sample")
    return result


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        train_and_evaluate(grid)
