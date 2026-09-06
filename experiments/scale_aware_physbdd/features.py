"""
Scale-Aware PhysBDD — feature engineering.

Pure post-hoc computation on ALREADY-CACHED r_p/r_q arrays (no model
forward passes, no retraining). D1 (global residual sum) and D3 (top-5
sum) are the EXISTING detectors, reused unmodified via their already-saved
values -- confirmed from pinn/evaluate.py:physics_residual_stats that D1 is
already `(r_p**2+r_q**2).sum(axis=1)` (the full-grid aggregate), so it is
NOT re-derived here. Only genuinely new statistics are computed:
  - q90: 90th-percentile per-bus residual (robust "worst bus" signal)
  - entropy: normalized Shannon entropy of the per-bus residual
    distribution (0=all mass in one bus, 1=perfectly spread across all
    buses) -- directly tests H1/H2 (does the attack signal become more
    spread out on larger grids?)
  - D3 grid-scale normalization (D3_raw / n_bus**alpha) is computed in
    run_experiments.py where alpha is validation-selected, not hardcoded here.
"""
import json
import sys

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from attacks.adaptive.adaptive_evaluation import _d3_per_sample  # noqa: E402
from physbdd.pfis import d4_per_sample_score  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
PHASE4_DIR = ROOT / "reports" / "phase4"
PHASE7_DIR = ROOT / "reports" / "phase7"
PHASE5_DIR = ROOT / "reports" / "phase5"
FEDERATED_DIR = ROOT / "reports" / "federated"
GRIDS = ["ieee14", "ieee39", "ieee118"]
_D4_CACHE = {}


def n_bus(grid: str) -> int:
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        return json.load(f)["n_bus"]


def _new_stats(r_p, r_q):
    per_bus = r_p ** 2 + r_q ** 2  # (n_samples, n_bus), same quantity D1/D3 already use
    q90 = np.quantile(per_bus, 0.90, axis=1)
    p = per_bus / (per_bus.sum(axis=1, keepdims=True) + 1e-12)
    raw_entropy = -(p * np.log(p + 1e-12)).sum(axis=1)
    entropy = raw_entropy / np.log(per_bus.shape[1])  # normalized to [0,1], comparable across grid sizes
    return per_bus, q90, entropy


def _d1_tau(grid):
    with open(PHASE5_DIR / f"{grid}_d1_summary.json") as f:
        return json.load(f)["tau"]


def basic_attack_features(grid: str) -> dict:
    npz = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
    r_p, r_q = npz["r_p"], npz["r_q"]
    per_bus, q90, entropy = _new_stats(r_p, r_q)
    d1_raw = npz["physics_residual_per_sample"]
    d1_flagged = d1_raw > _d1_tau(grid)
    d3_raw = _d3_per_sample(r_p, r_q, d1_flagged)
    if grid not in _D4_CACHE:
        _D4_CACHE[grid] = d4_per_sample_score(grid)
    return {"labels": npz["test_trigger_mask"].astype(int), "D1_raw": d1_raw, "D3_raw": d3_raw,
            "D4_raw": _D4_CACHE[grid], "q90": q90, "entropy": entropy, "n_bus": n_bus(grid)}


def adaptive_attack_features(grid: str, mu: float) -> dict:
    npz = np.load(PHASE7_DIR / f"{grid}_mu_{mu}_predictions.npz")
    r_p, r_q = npz["r_p"], npz["r_q"]
    per_bus, q90, entropy = _new_stats(r_p, r_q)
    d1_raw = npz["physics_residual_per_sample"]
    d1_flagged = d1_raw > _d1_tau(grid)
    d3_raw = _d3_per_sample(r_p, r_q, d1_flagged)
    if grid not in _D4_CACHE:
        _D4_CACHE[grid] = d4_per_sample_score(grid)
    return {"labels": npz["test_trigger_mask"].astype(int), "D1_raw": d1_raw, "D3_raw": d3_raw,
            "D4_raw": _D4_CACHE[grid], "q90": q90, "entropy": entropy, "n_bus": n_bus(grid)}


def n1_clean_features(grid: str) -> dict:
    """RAW D1/D3/D4 + new stats on the clean federated checkpoint's already-
    saved predictions (reports/federated/*_federated_predictions.npz has
    physics_residual_per_sample/r_p/r_q directly -- no forward pass needed).
    Kept in the same RAW scale as basic_attack_features/adaptive_attack_features
    (unlike physbdd/certrecal_pfis_v2.py's score_clean_model, which returns
    already-squashed values -- not reused here to avoid a scale mismatch)."""
    npz = np.load(FEDERATED_DIR / f"{grid}_federated_predictions.npz")
    r_p, r_q = npz["r_p"], npz["r_q"]
    per_bus, q90, entropy = _new_stats(r_p, r_q)
    d1_raw = npz["physics_residual_per_sample"]
    d1_flagged = d1_raw > _d1_tau(grid)
    d3_raw = _d3_per_sample(r_p, r_q, d1_flagged)
    if grid not in _D4_CACHE:
        _D4_CACHE[grid] = d4_per_sample_score(grid)

    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    total_load = data["X_test"].sum(axis=1)
    top10_load_idx = total_load >= np.quantile(total_load, 0.90)

    return {"D1_raw": d1_raw, "D3_raw": d3_raw, "D4_raw": _D4_CACHE[grid],
            "q90": q90, "entropy": entropy, "n_bus": n_bus(grid), "top10_load_idx": top10_load_idx}
