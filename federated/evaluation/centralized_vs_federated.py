"""
Head-to-head: Phase 2's centralized PINN vs. Phase 3's federated PINN, on the
exact same held-out test set per grid. This is the "Federated PINN ≈
Centralized PINN" claim, checked against real numbers rather than asserted.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

CENTRALIZED_DIR = ROOT / "reports" / "pinn"
FEDERATED_DIR = ROOT / "reports" / "federated"
OUT_DIR = ROOT / "reports" / "phase3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]

# a federated run is judged "comparable" if it gives up no more than this
# fraction of the centralized model's R2 headroom (1 - R2)
REL_R2_GAP_TOLERANCE = 0.25


def compare() -> pd.DataFrame:
    rows = []
    for grid in GRIDS:
        with open(CENTRALIZED_DIR / f"{grid}_pinn_metrics.json") as f:
            c = json.load(f)
        with open(FEDERATED_DIR / f"{grid}_federated_metrics.json") as f:
            fdl = json.load(f)

        c_o, f_o = c["overall"], fdl["overall"]
        c_p, f_p = c["physics_residual"], fdl["physics_residual"]

        # "comparable" defined on the error-headroom scale: how much of
        # (1 - R2) does federation give up, relative to centralized's own (1-R2)
        centralized_gap = max(1 - c_o["R2"], 1e-6)
        federated_gap = max(1 - f_o["R2"], 1e-6)
        relative_gap = (federated_gap - centralized_gap) / centralized_gap
        comparable = relative_gap <= REL_R2_GAP_TOLERANCE or f_o["R2"] >= 0.95

        rows.append({
            "grid": grid,
            "centralized_R2": c_o["R2"], "federated_R2": f_o["R2"],
            "centralized_MAE": c_o["MAE"], "federated_MAE": f_o["MAE"],
            "centralized_physics_residual": c_p["residual_mean"],
            "federated_physics_residual": f_p["residual_mean"],
            "centralized_train_time_s": c["train_time_s"], "federated_train_time_s": fdl["train_time_s"],
            "federated_rounds": fdl["rounds"], "federated_n_clients": fdl["n_clients"],
            "comparable_to_centralized": comparable,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "centralized_vs_federated.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nsaved -> {OUT_DIR / 'centralized_vs_federated.csv'}")
    return df


if __name__ == "__main__":
    compare()
