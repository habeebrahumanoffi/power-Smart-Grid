"""
Feature engineering for the classical (non-physics-aware) baseline models.

The PINN consumes the raw operating-condition vector directly (its inductive
bias comes from the physics loss, not from hand-crafted features). Random
Forest and SVR have no such prior, so a small set of aggregate load statistics
is added to give them a fair chance at capturing system-wide effects (e.g.
total loading level) that are implicit, not explicit, in the raw per-bus
vector.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"


def _load_cols(df: pd.DataFrame) -> tuple[list, list]:
    p_cols = sorted([c for c in df.columns if c.startswith("p_load_")],
                     key=lambda s: int(s.split("_")[-1]))
    q_cols = sorted([c for c in df.columns if c.startswith("q_load_")],
                     key=lambda s: int(s.split("_")[-1]))
    return p_cols, q_cols


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    p_cols, q_cols = _load_cols(df)
    P = df[p_cols].to_numpy()
    Q = df[q_cols].to_numpy()

    eng = pd.DataFrame({
        "total_p_load": P.sum(axis=1),
        "total_q_load": Q.sum(axis=1),
        "mean_p_load": P.mean(axis=1),
        "std_p_load": P.std(axis=1),
        "max_p_load": P.max(axis=1),
        "mean_q_load": Q.mean(axis=1),
        "std_q_load": Q.std(axis=1),
        "max_q_load": Q.max(axis=1),
        "system_power_factor": P.sum(axis=1) / np.sqrt(P.sum(axis=1) ** 2 + Q.sum(axis=1) ** 2 + 1e-9),
    }, index=df.index)

    return pd.concat([df, eng], axis=1)


def build_feature_sets(grid: str) -> dict:
    """Returns column-name groups used consistently by every model in Phase 1."""
    path = PROCESSED_DIR / grid / "operating_conditions_clean.csv"
    df = pd.read_csv(path)
    p_cols, q_cols = _load_cols(df)
    vm_cols = sorted([c for c in df.columns if c.startswith("vm_")], key=lambda s: int(s.split("_")[-1]))
    va_cols = sorted([c for c in df.columns if c.startswith("va_")], key=lambda s: int(s.split("_")[-1]))

    df = add_engineered_features(df)
    eng_cols = ["total_p_load", "total_q_load", "mean_p_load", "std_p_load",
                "max_p_load", "mean_q_load", "std_q_load", "max_q_load", "system_power_factor"]

    out_path = PROCESSED_DIR / grid / "operating_conditions_features.csv"
    df.to_csv(out_path, index=False)

    cols = {
        "raw_input_cols": p_cols + q_cols,      # used by the PINN
        "classical_input_cols": p_cols + q_cols + eng_cols,  # used by RF / SVR
        "target_vm_cols": vm_cols,
        "target_va_cols": va_cols,
    }
    with open(PROCESSED_DIR / grid / "feature_columns.json", "w") as f:
        json.dump(cols, f, indent=2)
    print(f"[{grid}] feature_engineering: {len(p_cols) + len(q_cols)} raw + "
          f"{len(eng_cols)} engineered = {len(cols['classical_input_cols'])} classical features, "
          f"{len(vm_cols) + len(va_cols)} targets")
    return cols


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        build_feature_sets(grid)
