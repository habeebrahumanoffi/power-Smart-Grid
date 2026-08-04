"""
Fixed train/val/test split + scalers, shared by every model in Phase 1.

Using the same split and the same fitted scalers for Random Forest, SVR, and
the PINN is what makes the Phase-1 comparison fair: no model sees a different
slice of data or a different normalization than the others.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # of the remaining train+val pool


def split_and_scale(grid: str) -> dict:
    df = pd.read_csv(PROCESSED_DIR / grid / "operating_conditions_features.csv")
    with open(PROCESSED_DIR / grid / "feature_columns.json") as f:
        cols = json.load(f)

    idx = df.index.to_numpy()
    idx_trainval, idx_test = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED)
    idx_train, idx_val = train_test_split(idx_trainval, test_size=VAL_SIZE, random_state=SEED)

    target_cols = cols["target_vm_cols"] + cols["target_va_cols"]

    def scale_and_save(input_cols: list, tag: str):
        X = df[input_cols].to_numpy()
        y = df[target_cols].to_numpy()

        x_scaler = StandardScaler().fit(X[idx_train])
        y_scaler = StandardScaler().fit(y[idx_train])

        out_dir = PROCESSED_DIR / grid / "splits"
        out_dir.mkdir(exist_ok=True)
        np.savez_compressed(
            out_dir / f"{tag}.npz",
            X_train=x_scaler.transform(X[idx_train]), y_train=y_scaler.transform(y[idx_train]),
            X_val=x_scaler.transform(X[idx_val]), y_val=y_scaler.transform(y[idx_val]),
            X_test=x_scaler.transform(X[idx_test]), y_test=y_scaler.transform(y[idx_test]),
            y_train_raw=y[idx_train], y_val_raw=y[idx_val], y_test_raw=y[idx_test],
            idx_train=idx_train, idx_val=idx_val, idx_test=idx_test,
        )
        joblib.dump(x_scaler, out_dir / f"{tag}_x_scaler.joblib")
        joblib.dump(y_scaler, out_dir / f"{tag}_y_scaler.joblib")
        return out_dir / f"{tag}.npz"

    raw_path = scale_and_save(cols["raw_input_cols"], "pinn")          # PINN: raw OC only
    clf_path = scale_and_save(cols["classical_input_cols"], "classical")  # RF/SVR: raw + engineered

    print(f"[{grid}] split: train={len(idx_train)} val={len(idx_val)} test={len(idx_test)} "
          f"-> {raw_path.name}, {clf_path.name}")

    return {
        "n_train": len(idx_train), "n_val": len(idx_val), "n_test": len(idx_test),
        "target_cols": target_cols,
    }


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        split_and_scale(grid)
