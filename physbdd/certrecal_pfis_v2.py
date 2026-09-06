"""
Certificate Recalibration — PFIS versioning.

PFIS-v1 (original, immutable): physbdd/pfis.py:WEIGHTS, unmodified, never
overwritten. PFIS-v2 (retuned, Phase 8's Drop_D2 selection): loaded from
reports/phase8/selected_weights.json, not hardcoded, so it can never drift
from what Phase 8 actually validated.

Also provides score_clean_model(): the ONE new inference-only computation
this sub-phase needs (D1/D3 already exist in reports/federated/*_predictions.npz
as physics_residual_per_sample/r_p/r_q; D2 requires a forward pass with
input perturbation, reusing physbdd/d2_strip.py unmodified; D4 is
data-only/model-independent, physbdd/pfis.py:d4_per_sample_score, cached).
No training occurs -- only forward passes on the ALREADY-TRAINED clean
federated checkpoint (federated/checkpoints/{grid}_global_final.pt),
the same precedent already used by physbdd/phase8_phase7_check.py.
"""
import json
import sys

import joblib
import numpy as np
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from physbdd.pfis import WEIGHTS as PFIS_V1_WEIGHTS  # noqa: E402
from physbdd.d2_strip import strip_variance  # noqa: E402
from physbdd.pfis import d4_per_sample_score  # noqa: E402
from attacks.adaptive.adaptive_evaluation import _d3_per_sample  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
FEDERATED_DIR = ROOT / "reports" / "federated"
FED_CKPT_DIR = ROOT / "federated" / "checkpoints"
PHASE5_DIR = ROOT / "reports" / "phase5"
PHASE8_DIR = ROOT / "reports" / "phase8"
GRIDS = ["ieee14", "ieee39", "ieee118"]
_D4_CACHE = {}

with open(PHASE8_DIR / "selected_weights.json") as f:
    PFIS_V2_WEIGHTS = json.load(f)["weights"]

assert PFIS_V1_WEIGHTS == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20}, \
    "PFIS-v1 must remain the immutable original -- physbdd/pfis.py was modified unexpectedly"


def fuse(D1, D2, D3, D4, weights: dict):
    return weights["D1"] * D1 + weights["D2"] * D2 + weights["D3"] * D3 + weights["D4"] * D4


def score_clean_model(grid: str) -> dict:
    """Inference-only D1-D4 on the clean federated checkpoint (no trigger,
    no poisoning) -- used as the legitimate/N-1-proxy population."""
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
    model.load_state_dict(torch.load(FED_CKPT_DIR / f"{grid}_global_final.pt", map_location="cpu"))
    model.eval()

    clean = np.load(FEDERATED_DIR / f"{grid}_federated_predictions.npz")
    d1_score = clean["physics_residual_per_sample"]
    r_p, r_q = clean["r_p"], clean["r_q"]

    with open(PHASE5_DIR / f"{grid}_d1_summary.json") as f:
        tau1 = json.load(f)["tau"]
    with open(PHASE5_DIR / f"{grid}_d2_summary.json") as f:
        tau2 = json.load(f)["tau"]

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

    total_load = data["X_test"].sum(axis=1)
    top10_idx = total_load >= np.quantile(total_load, 0.90)

    return {"D1": n1, "D2": n2, "D3": n3, "D4": n4, "top10_load_idx": top10_idx}
