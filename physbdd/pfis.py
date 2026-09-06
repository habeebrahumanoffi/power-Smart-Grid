"""
Phase 5.6 — PFIS: Physics-Fusion Integrity Score.

Normalizes and fuses D1-D4's per-sample signals into one score per test
sample. No retraining, no new model forward passes beyond what D1-D4 already
computed -- this module only reads their CSV outputs and combines them.
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PHASE4_DIR = ROOT / "reports" / "phase4"
REPORTS_DIR = ROOT / "reports" / "phase5"
GRIDS = ["ieee14", "ieee39", "ieee118"]

TOP_K_BUSES = 5
WEIGHTS = {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20}  # equal-ish, D1 weighted slightly higher (primary signal)


def d3_per_sample_score(grid: str) -> np.ndarray:
    """Per-sample D3 signal: violation summed over the top-K buses ranked by
    mean violation on D1-flagged samples (ground-truth-free ranking, reuses
    D3's bus_violation.csv computation basis)."""
    poison = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
    r_p, r_q = poison["r_p"], poison["r_q"]
    per_bus = r_p ** 2 + r_q ** 2  # (n_test, n_bus)

    d1 = pd.read_csv(REPORTS_DIR / f"{grid}_d1_scores.csv")
    flagged = d1["flagged_poisoned_model"].to_numpy()
    ranking_set = per_bus[flagged] if flagged.any() else per_bus
    top_buses = np.argsort(ranking_set.mean(axis=0))[::-1][:TOP_K_BUSES]
    return per_bus[:, top_buses].sum(axis=1)


def d4_per_sample_score(grid: str) -> np.ndarray:
    """Per-sample D4 signal: how far each sample's load on the recovered
    candidate dims sits inside the recovered flagged scale range."""
    import joblib
    PROCESSED_DIR = ROOT / "data" / "processed"
    with open(REPORTS_DIR / f"{grid}_d4_summary.json") as f:
        d4 = json.load(f)
    if not d4["recovered_scale_range"]:
        n = len(np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")["y_true"])
        return np.zeros(n)

    x_scaler = joblib.load(PROCESSED_DIR / grid / "splits" / "pinn_x_scaler.joblib")
    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    n_load = x_scaler.mean_.shape[0] // 2
    X_raw = x_scaler.inverse_transform(data["X_test"])
    dims = d4["recovered_dims"]
    ratio = (X_raw[:, dims] / x_scaler.mean_[dims]).mean(axis=1)
    lo, hi = d4["recovered_scale_range"]
    return np.clip(ratio - lo, 0, None) * (ratio <= hi + 0.5)  # inside-or-near the flagged range


def run_grid(grid: str) -> dict:
    d1 = pd.read_csv(REPORTS_DIR / f"{grid}_d1_scores.csv")
    d2 = pd.read_csv(REPORTS_DIR / f"{grid}_d2_scores.csv")
    with open(REPORTS_DIR / f"{grid}_d1_summary.json") as f:
        tau1 = json.load(f)["tau"]
    with open(REPORTS_DIR / f"{grid}_d2_summary.json") as f:
        tau2 = json.load(f)["tau"]

    s1 = d1["residual_poisoned_model"].to_numpy() / (tau1 + 1e-12)
    s2 = d2["strip_var_poisoned_model"].to_numpy() / (tau2 + 1e-12)
    s3_raw = d3_per_sample_score(grid)
    s3 = s3_raw / (np.quantile(s3_raw, 0.95) + 1e-12)
    s4_raw = d4_per_sample_score(grid)
    s4 = s4_raw / (s4_raw.max() + 1e-12) if s4_raw.max() > 0 else s4_raw

    # normalize each to [0,1] via a soft cap (score>=1x threshold saturates toward 1)
    def squash(s):
        return s / (1 + s)

    n1, n2, n3, n4 = squash(s1), squash(s2), squash(s3), squash(s4)
    pfis = WEIGHTS["D1"] * n1 + WEIGHTS["D2"] * n2 + WEIGHTS["D3"] * n3 + WEIGHTS["D4"] * n4

    mask = d1["triggered"].to_numpy()
    df = pd.DataFrame({
        "sample_id": d1["sample_id"], "D1_norm": n1, "D2_norm": n2, "D3_norm": n3, "D4_norm": n4,
        "PFIS": pfis, "triggered": mask,
    })
    df.to_csv(REPORTS_DIR / f"{grid}_pfis_scores.csv", index=False)

    tau_pfis = float(np.quantile(pfis[~mask] if (~mask).any() else pfis, 0.95))
    flagged = pfis > tau_pfis
    tpr = float(flagged[mask].mean()) if mask.any() else float("nan")
    fpr = float(flagged[~mask].mean()) if (~mask).any() else float("nan")

    summary = {"grid": grid, "weights": WEIGHTS, "tau_pfis": tau_pfis,
               "tpr_triggered": tpr, "fpr_clean_subset": fpr,
               "mean_pfis_triggered": float(pfis[mask].mean()) if mask.any() else float("nan"),
               "mean_pfis_clean": float(pfis[~mask].mean()) if (~mask).any() else float("nan")}
    with open(REPORTS_DIR / f"{grid}_pfis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{grid}] PFIS: tau={tau_pfis:.3f} TPR={tpr:.3f} FPR={fpr:.3f} "
          f"mean(triggered)={summary['mean_pfis_triggered']:.3f} mean(clean)={summary['mean_pfis_clean']:.3f}")
    return summary


if __name__ == "__main__":
    all_summaries = {g: run_grid(g) for g in GRIDS}
    with open(REPORTS_DIR / "pfis_all_grids_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
