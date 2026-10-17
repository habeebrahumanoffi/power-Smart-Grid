"""
PhysBDD v1.5 — Task 3 (adaptive-K D3) + Task 4 (graph-aware localization).

Production physbdd/d3_kirchhoff.py and attacks/adaptive/adaptive_evaluation.py's
_d3_per_sample (fixed TOP_K_BUSES=5) are reused unmodified elsewhere in the
project and NOT touched here. This module is an isolated, experimental
alternative, built only from already-cached per-bus residuals and the
existing admittance matrix (no new forward passes, no new topology data).
"""
import json
import sys

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
PROCESSED_DIR = ROOT / "data" / "processed"
GRIDS = ["ieee14", "ieee39", "ieee118"]

# ground truth, EVALUATION-ONLY (never fed into a detector) -- attacks/attack_config.py:TRIGGER_SPECS
TARGET_BUS = {"ieee14": 7, "ieee39": 35, "ieee118": 75}
K_FRACTIONS = [0.70, 0.80, 0.90]


def adjacency(grid: str) -> np.ndarray:
    """Derived from the admittance matrix (B off-diagonal nonzero <=> branch
    exists) -- physically correct, no separate branch-list file needed."""
    _, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    n = B.shape[0]
    return (np.abs(B) > 1e-9) & ~np.eye(n, dtype=bool)


def adaptive_k_mass(per_bus: np.ndarray, target_mass: float) -> tuple:
    """Per sample: smallest K (sorted descending) whose cumulative mass
    reaches target_mass, capped at floor(n_bus/4). Returns (scores, mean_K,
    mean_mass_captured)."""
    n_samples, n_bus = per_bus.shape
    order = np.argsort(-per_bus, axis=1)
    sorted_r = np.take_along_axis(per_bus, order, axis=1)
    cum = np.cumsum(sorted_r, axis=1)
    total = cum[:, -1:] + 1e-12
    frac = cum / total
    cap = max(1, n_bus // 4)
    k_per_sample = np.argmax(frac >= target_mass, axis=1) + 1  # first index reaching target
    k_per_sample = np.minimum(k_per_sample, cap)
    scores = np.array([sorted_r[i, :k_per_sample[i]].sum() for i in range(n_samples)])
    mass_captured = np.array([frac[i, k_per_sample[i] - 1] for i in range(n_samples)])
    return scores, float(k_per_sample.mean()), float(mass_captured.mean())


def fixed_k_mass(per_bus: np.ndarray, k: int = 5) -> np.ndarray:
    order = np.argsort(-per_bus, axis=1)
    sorted_r = np.take_along_axis(per_bus, order, axis=1)
    return sorted_r[:, :k].sum(axis=1)


def top_buses(per_bus: np.ndarray, k: int) -> np.ndarray:
    """Per-sample set of the top-k bus indices (for localization IoU)."""
    return np.argsort(-per_bus, axis=1)[:, :k]


def expand_1hop(bus_sets: np.ndarray, adj: np.ndarray) -> list:
    """For each sample's top-K bus set, union in their 1-hop neighbors."""
    out = []
    for row in bus_sets:
        expanded = set(row.tolist())
        for b in row:
            expanded |= set(np.nonzero(adj[b])[0].tolist())
        out.append(expanded)
    return out


def localization_iou(pred_sets: list, true_region: set) -> float:
    ious = []
    for s in pred_sets:
        inter = len(s & true_region)
        union = len(s | true_region)
        ious.append(inter / union if union else 0.0)
    return float(np.mean(ious))


def true_region(grid: str, adj: np.ndarray) -> set:
    """Target bus + its 1-hop electrical neighbors -- the physically
    plausible footprint of a falsified-voltage trigger at that bus.
    EVALUATION-ONLY ground truth, never used inside a detector."""
    tb = TARGET_BUS[grid]
    region = {tb} | set(np.nonzero(adj[tb])[0].tolist())
    return region
