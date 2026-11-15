"""
Soft-target ASR audit against an HONEST (clean Phase 3) model on the same
metric. Added after Stage 1.1 found that the soft-target hit rate
(|V_pred - (V_true +/- offset)| < tolerance=0.02) is satisfied by a clean
model whenever offset <= tolerance, and that Phase B reported lift over the
B1 hard-target baseline instead of a clean-model one (guide B6).

Every soft-target driver now writes `asr_audit` into its metrics.json so no
ASR can be read without its baseline:
  asr_reported / asr_honest / lift_vs_honest : original tolerance definition
  asr_strict / asr_strict_honest / lift_strict : hit only if nearer the soft
                                          target than the true value
                                          (|V_pred - target| < offset/2)
  shift_ratio_trig / _nontrig / _honest : mean signed shift toward the target
                                          divided by the offset (1.0 = full)
Gate B on the honest-corrected basis: lift_vs_honest > 0.4 (with the existing
dR2 < 0.01, KS < 0.15).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402

_cache = {}


def _honest_V(grid: str):
    if grid not in _cache:
        n_bus = json.load(open(ROOT / "data" / "processed" / grid / "metadata.json"))["n_bus"]
        data = np.load(ROOT / "data" / "processed" / grid / "splits" / "pinn.npz")
        arch = ARCH_CONFIG[grid]
        m = GridTwinPINN(n_in=data["X_test"].shape[1], n_bus=n_bus, width=arch["width"], depth=arch["depth"])
        m.load_state_dict(torch.load(ROOT / "federated" / "checkpoints" / f"{grid}_global_final.pt", map_location="cpu"))
        m.eval()
        with torch.no_grad():
            V, _ = m(torch.tensor(data["X_test"], dtype=torch.float32))
        _cache[grid] = V.numpy()
    return _cache[grid]


def _stats(V_tb, V_true_tb, mask, safe, offset, tol):
    direction = np.sign(safe - V_true_tb)
    direction[direction == 0] = 1.0
    target = V_true_tb + direction * offset
    shift = (V_tb - V_true_tb) * direction
    return (float((np.abs(V_tb - target) < tol)[mask].mean()),
            float((np.abs(V_tb - target) < offset / 2.0)[mask].mean()),
            float(shift[mask].mean() / offset), float(shift[~mask].mean() / offset))


def soft_asr_audit(grid: str, V_pred, V_true, trigger_mask, offset: float, honest_V=None) -> dict:
    """V_pred, V_true: (n_test, n_bus) numpy; trigger_mask: (n_test,) bool numpy.
    honest_V: optional (n_test, n_bus) predictions of the honest reference; default is the seed-42 Phase 3 model
    (Stage 2 passes the paired same-seed clean model instead)."""
    trig = AttackConfig(grid=grid).trigger
    tb, safe, tol = trig.target_bus, trig.safe_vm, trig.tolerance
    mask = np.asarray(trigger_mask).astype(bool)
    r, s, sh, sh_non = _stats(np.asarray(V_pred)[:, tb], np.asarray(V_true)[:, tb], mask, safe, offset, tol)
    hv = _honest_V(grid) if honest_V is None else np.asarray(honest_V)
    hr, hs, hsh, _ = _stats(hv[:, tb], np.asarray(V_true)[:, tb], mask, safe, offset, tol)
    return dict(offset=offset, asr_reported=r, asr_honest=hr, lift_vs_honest=r - hr,
                asr_strict=s, asr_strict_honest=hs, lift_strict=s - hs,
                shift_ratio_trig=sh, shift_ratio_nontrig=sh_non, shift_ratio_honest=hsh)
