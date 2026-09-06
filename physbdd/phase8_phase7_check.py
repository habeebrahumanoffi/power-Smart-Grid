"""
Phase 8 robustness check against Phase 7's adaptive attacker.

Loads Phase 7's already-trained checkpoints (attacks/checkpoints/phase7/,
inference/forward-pass only -- no training) and computes D1-D4 raw
per-sample scores using the SAME reused primitives Phase 7's own
adaptive_evaluation.py already validated (pinn/evaluate.py, physbdd/d2_strip.py,
physbdd/pfis.py:d4_per_sample_score, and attacks/adaptive/adaptive_evaluation's
_d3_per_sample aggregation, imported not duplicated). Only the final fusion
weights differ (Original_PFIS vs. Phase 8's retuned weights) -- Phase 7's
code/checkpoints/results are read-only and untouched.
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from physbdd.d2_strip import strip_variance  # noqa: E402
from physbdd.pfis import d4_per_sample_score  # noqa: E402
from attacks.adaptive.adaptive_evaluation import _d3_per_sample  # noqa: E402
from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "attacks" / "checkpoints" / "phase7"
PHASE7_DIR = ROOT / "reports" / "phase7"
PHASE5_DIR = ROOT / "reports" / "phase5"
OUT_DIR = ROOT / "reports" / "phase8"
GRIDS = ["ieee14", "ieee39", "ieee118"]
_D4_CACHE = {}


def raw_scores_for_checkpoint(grid: str, mu: float) -> dict:
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    Gt, Bt = torch.tensor(G, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)
    arch = ARCH_CONFIG[grid]

    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    X = torch.tensor(data["X_test"], dtype=torch.float32)
    V_true = torch.tensor(data["y_test_raw"][:, :n_bus], dtype=torch.float32)
    theta_true_rad = torch.deg2rad(torch.tensor(data["y_test_raw"][:, n_bus:], dtype=torch.float32))

    model = GridTwinPINN(n_in=X.shape[1], n_bus=n_bus, width=arch["width"], depth=arch["depth"])
    model.load_state_dict(torch.load(CKPT_DIR / f"{grid}_mu_{mu}_final.pt", map_location="cpu"))
    model.eval()

    V_pred, theta_pred = predict(model, data["X_test"], device="cpu")
    _, per_sample_residual, r_p, r_q = full_report(
        V_pred, theta_pred, data["y_test_raw"][:, :n_bus], data["y_test_raw"][:, n_bus:], G, B, device="cpu")

    with open(PHASE5_DIR / f"{grid}_d1_summary.json") as f:
        tau1 = json.load(f)["tau"]
    with open(PHASE5_DIR / f"{grid}_d2_summary.json") as f:
        tau2 = json.load(f)["tau"]

    d1_score = per_sample_residual
    d1_flagged = d1_score > tau1
    d2_score = strip_variance(model, X, V_true, theta_true_rad, Gt, Bt)
    d3_score = _d3_per_sample(r_p, r_q, d1_flagged)
    if grid not in _D4_CACHE:
        _D4_CACHE[grid] = d4_per_sample_score(grid)
    d4_score = _D4_CACHE[grid]

    def squash(s):
        return s / (1 + s)

    n1, n2 = squash(d1_score / (tau1 + 1e-12)), squash(d2_score / (tau2 + 1e-12))
    n3 = squash(d3_score / (np.quantile(d3_score, 0.95) + 1e-12))
    n4 = squash(d4_score / (d4_score.max() + 1e-12)) if d4_score.max() > 0 else d4_score

    labels = np.load(PHASE7_DIR / f"{grid}_mu_{mu}_predictions.npz")["test_trigger_mask"].astype(int)
    return {"D1": n1, "D2": n2, "D3": n3, "D4": n4, "labels": labels}


def run(retuned_weights: dict, mus=None) -> pd.DataFrame:
    mus = mus or DEFAULT_MU_SWEEP
    rows = []
    for grid in GRIDS:
        for mu in mus:
            raw = raw_scores_for_checkpoint(grid, mu)
            labels = raw["labels"]
            if labels.sum() == 0 or labels.sum() == len(labels):
                continue
            orig_pfis = 0.35 * raw["D1"] + 0.20 * raw["D2"] + 0.25 * raw["D3"] + 0.20 * raw["D4"]
            retuned_pfis = sum(retuned_weights[d] * raw[d] for d in ["D1", "D2", "D3", "D4"])
            rows.append({"grid": grid, "mu": mu,
                         "original_pfis_auc": float(roc_auc_score(labels, orig_pfis)),
                         "retuned_pfis_auc": float(roc_auc_score(labels, retuned_pfis))})
            print(f"[{grid} mu={mu}] Original_PFIS AUC={rows[-1]['original_pfis_auc']:.3f} "
                  f"Retuned_PFIS AUC={rows[-1]['retuned_pfis_auc']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "phase7_robustness_check.csv", index=False)
    return df


if __name__ == "__main__":
    with open(OUT_DIR / "selected_weights.json") as f:
        selected = json.load(f)
    run(selected["weights"])
