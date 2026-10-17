"""
PhysBDD v1.5 — Task 2: Gini concentration + participation ratio.

Reuses experiments/scale_aware_physbdd/features.py's data loaders verbatim
(same cached r_p/r_q sources: Phase 4 basic-attack predictions, Phase 7
adaptive-attack predictions, Phase 6 clean-model predictions -- all already
on disk, zero new model forward passes beyond what those loaders already do
for D1/D3/D4). Only the two new per-sample statistics are added here.

Normalized Shannon entropy is deliberately NOT implemented here -- already
tested and rejected in experiments/scale_aware_physbdd/ (AUROC 0.28-0.42,
near/below chance on all 3 grids). Not re-run.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "scale_aware_physbdd"))
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("_scale_aware_features", ROOT / "experiments" / "scale_aware_physbdd" / "features.py")
_sa = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_sa)
basic_attack_features, adaptive_attack_features, n1_clean_features = (
    _sa.basic_attack_features, _sa.adaptive_attack_features, _sa.n1_clean_features)
n_bus, GRIDS = _sa.n_bus, _sa.GRIDS
PROCESSED_DIR, PHASE4_DIR, PHASE7_DIR, FEDERATED_DIR = _sa.PROCESSED_DIR, _sa.PHASE4_DIR, _sa.PHASE7_DIR, _sa.FEDERATED_DIR


def gini_per_sample(per_bus: np.ndarray) -> np.ndarray:
    """Standard Gini coefficient of the per-bus residual-magnitude vector,
    per sample. per_bus: (n_samples, n_bus), non-negative."""
    x = np.sort(per_bus, axis=1)
    n = x.shape[1]
    total = x.sum(axis=1)
    idx = np.arange(1, n + 1)
    # G = (2*sum(i*x_i) / (n*sum(x))) - (n+1)/n ; 0 for a zero vector (no concentration to measure)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (2.0 * (idx[None, :] * x).sum(axis=1)) / (n * total) - (n + 1) / n
    g = np.where(total > 1e-12, g, 0.0)
    return np.clip(g, 0.0, 1.0)


def participation_ratio_per_sample(per_bus: np.ndarray) -> np.ndarray:
    """C_part = n_bus * ||r||_2^2 / ||r||_1^2 (per sample). Low = concentrated
    in a few buses, high (-> n_bus) = spread evenly -- inverse participation
    ratio convention, as specified."""
    n = per_bus.shape[1]
    l1 = per_bus.sum(axis=1)
    l2sq = (per_bus ** 2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = n * l2sq / (l1 ** 2)
    return np.where(l1 > 1e-12, c, 0.0)


def _per_bus_from_rp_rq(r_p, r_q):
    return r_p ** 2 + r_q ** 2


def add_v15_features(feat: dict, r_p: np.ndarray, r_q: np.ndarray) -> dict:
    """Augments an existing feature dict (from scale_aware_physbdd.features)
    with gini/participation_ratio, computed from the SAME r_p/r_q arrays
    those loaders already read -- no new I/O."""
    per_bus = _per_bus_from_rp_rq(r_p, r_q)
    feat = dict(feat)
    feat["gini"] = gini_per_sample(per_bus)
    feat["participation_ratio"] = participation_ratio_per_sample(per_bus)
    return feat


def basic_attack_features_v15(grid: str) -> dict:
    npz = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
    feat = basic_attack_features(grid)
    return add_v15_features(feat, npz["r_p"], npz["r_q"])


def adaptive_attack_features_v15(grid: str, mu: float) -> dict:
    npz = np.load(PHASE7_DIR / f"{grid}_mu_{mu}_predictions.npz")
    feat = adaptive_attack_features(grid, mu)
    return add_v15_features(feat, npz["r_p"], npz["r_q"])


def n1_clean_features_v15(grid: str) -> dict:
    npz = np.load(FEDERATED_DIR / f"{grid}_federated_predictions.npz")
    feat = n1_clean_features(grid)
    return add_v15_features(feat, npz["r_p"], npz["r_q"])


if __name__ == "__main__":
    for g in GRIDS:
        f = basic_attack_features_v15(g)
        labels = f["labels"].astype(bool)
        print(f"{g}: gini mean(clean)={f['gini'][~labels].mean():.4f} mean(triggered)={f['gini'][labels].mean():.4f}  "
              f"part_ratio mean(clean)={f['participation_ratio'][~labels].mean():.4f} mean(triggered)={f['participation_ratio'][labels].mean():.4f}")
