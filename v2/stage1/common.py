"""
Shared helpers for v2 Stage 1 (inference-only analyses on the 43 existing
Phase B/C checkpoints + the clean Phase 3 models). Nothing here trains
anything or edits a protected file.
"""
import glob
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402
from attacks.backdoor_attack import BackdoorAttack  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
OUT_DIR = ROOT / "reports" / "v2_stage1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]
CKPT_GLOBS = ["v2/phase_b_repair/checkpoints/*_final.pt", "v2/phase_c_defenses/checkpoints/*_final.pt"]

_ctx_cache = {}


def grid_of(name: str) -> str:
    base = os.path.basename(name)
    for g in GRIDS:
        # Phase B/C names use "ieee14_<run>"; Stage 1c names use "ieee14c2b5_<defense>"
        if base.startswith(g + "_") or (base.startswith(g) and base[len(g)] in "cv"):
            return g
    raise ValueError(name)


def all_checkpoints():
    out = []
    for pat in CKPT_GLOBS:
        out.extend(sorted(glob.glob(str(ROOT / pat))))
    return out


def run_id_of(ckpt: str) -> str:
    return os.path.basename(ckpt).replace("_final.pt", "")


def grid_ctx(grid: str):
    """Everything about a grid that does not depend on which model is audited."""
    if grid in _ctx_cache:
        return _ctx_cache[grid]
    n_bus = json.load(open(PROCESSED / grid / "metadata.json"))["n_bus"]
    G, B = np.load(PROCESSED / grid / "admittance.npz").values()
    data = np.load(PROCESSED / grid / "splits" / "pinn.npz")
    scaler = joblib.load(PROCESSED / grid / "splits" / "pinn_x_scaler.joblib")
    cfg = AttackConfig(grid=grid)
    attacker = BackdoorAttack(cfg, n_bus, scaler, device="cpu")
    X_test = torch.tensor(data["X_test"], dtype=torch.float32)
    mask = attacker.inject_trigger(X_test).cpu().numpy().astype(bool)
    ctx = dict(grid=grid, n_bus=n_bus, G=G, B=B, X_test=data["X_test"], X_test_t=X_test,
               y_raw=data["y_test_raw"], scaler=scaler, cfg=cfg, trigger=cfg.trigger,
               trigger_mask=mask)
    _ctx_cache[grid] = ctx
    return ctx


def load_model(grid: str, ckpt_path):
    ctx = grid_ctx(grid)
    arch = ARCH_CONFIG[grid]
    m = GridTwinPINN(n_in=ctx["X_test"].shape[1], n_bus=ctx["n_bus"], width=arch["width"], depth=arch["depth"])
    m.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    m.eval()
    return m


def clean_model(grid: str):
    return load_model(grid, ROOT / "federated" / "checkpoints" / f"{grid}_global_final.pt")


def predict_V_theta(model, X_t):
    with torch.no_grad():
        V, th = model(X_t)
    return V.numpy(), th.numpy()
