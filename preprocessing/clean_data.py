"""Load and sanity-check a grid's operating-condition dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

# physically plausible bounds for a converged AC solution; anything outside
# this is treated as a data error, not a legitimate sample.
VM_BOUNDS = (0.5, 1.5)


def load_raw(grid: str) -> pd.DataFrame:
    path = PROCESSED_DIR / grid / "operating_conditions.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run data/generate_datasets.py first")
    return pd.read_csv(path)


def clean(grid: str, save: bool = True) -> pd.DataFrame:
    df = load_raw(grid)
    n0 = len(df)

    df = df.dropna()
    df = df[np.isfinite(df.drop(columns=["sample_id"]).to_numpy()).all(axis=1)]

    vm_cols = [c for c in df.columns if c.startswith("vm_")]
    within = df[vm_cols].apply(lambda s: s.between(*VM_BOUNDS)).all(axis=1)
    df = df[within]

    df = df.drop_duplicates(subset=[c for c in df.columns if c != "sample_id"])
    df = df.reset_index(drop=True)
    df["sample_id"] = np.arange(len(df))

    n1 = len(df)
    print(f"[{grid}] clean_data: {n0} -> {n1} samples "
          f"({n0 - n1} dropped: NaN/inf/out-of-bounds/duplicate)")

    if save:
        out = PROCESSED_DIR / grid / "operating_conditions_clean.csv"
        df.to_csv(out, index=False)
        print(f"[{grid}] saved cleaned dataset -> {out}")
    return df


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        clean(grid)
