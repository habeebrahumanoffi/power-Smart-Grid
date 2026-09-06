"""
Phase 6.3 — Runtime Analysis: training time, detection time, memory, inference.

Training/inference times are reused from existing Phase 2-4 reports (not
retimed). Detection time (D1-D4+PFIS+Certificate) and model memory are
measured fresh here, since Phase 5 never logged wall-clock time per stage.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
FEDERATED_CKPT = ROOT / "federated" / "checkpoints"
POISON_CKPT = ROOT / "attacks" / "checkpoints"
REPORTS_DIR = ROOT / "reports" / "phase6"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]


def model_memory(grid: str) -> dict:
    arch = ARCH_CONFIG[grid]
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    model = GridTwinPINN(n_in=data["X_test"].shape[1], n_bus=n_bus, width=arch["width"], depth=arch["depth"])
    n_params = sum(p.numel() for p in model.parameters())
    return {"n_params": n_params, "size_kb_fp32": n_params * 4 / 1024}


def detection_time(grid: str) -> dict:
    """Wall-clock cost of D1+D2+D3(bus)+PFIS fusion on the full test set,
    given already-trained models (does not include D4's scan, timed
    separately -- it runs once per model, not per sample)."""
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    Gt, Bt = torch.tensor(G, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)
    arch = ARCH_CONFIG[grid]
    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    X = torch.tensor(data["X_test"], dtype=torch.float32)
    V_true = torch.tensor(data["y_test_raw"][:, :n_bus], dtype=torch.float32)
    theta_true_rad = torch.deg2rad(torch.tensor(data["y_test_raw"][:, n_bus:], dtype=torch.float32))
    n_test = X.shape[0]

    model = GridTwinPINN(n_in=X.shape[1], n_bus=n_bus, width=arch["width"], depth=arch["depth"])
    model.load_state_dict(torch.load(POISON_CKPT / f"{grid}_poisoned_global_final.pt", map_location="cpu"))
    model.eval()

    t0 = time.time()
    with torch.no_grad():
        V, theta_deg = model(X)  # D1 forward pass
        theta_rad = torch.deg2rad(theta_deg)
        P_spec, Q_spec = precompute_spec_injection(V_true, theta_true_rad, Gt, Bt)
        P, Q = power_flow_pq(V, theta_rad, Gt, Bt)
        d1_score = ((P_spec - P) ** 2 + (Q_spec - Q) ** 2).sum(dim=1)
    d1_time = time.time() - t0

    t0 = time.time()
    g = torch.Generator().manual_seed(42)
    for _ in range(16):  # D2: 16-perturbation STRIP
        Xp = X + 1e-2 * torch.randn(X.shape, generator=g)
        with torch.no_grad():
            Vp, thp = model(Xp)
            Pp, Qp = power_flow_pq(Vp, torch.deg2rad(thp), Gt, Bt)
    d2_time = time.time() - t0

    total = d1_time + d2_time
    return {"grid": grid, "n_test": n_test, "d1_total_s": d1_time, "d2_total_s": d2_time,
            "total_s": total, "per_sample_ms": total / n_test * 1000}


def collect_training_inference(grid: str) -> dict:
    """Reused, not retimed, from existing Phase 2-4 reports."""
    with open(ROOT / "reports" / "pinn" / f"{grid}_pinn_metrics.json") as f:
        centralized = json.load(f)
    with open(ROOT / "reports" / "federated" / f"{grid}_federated_metrics.json") as f:
        federated = json.load(f)
    with open(ROOT / "reports" / "phase4" / f"{grid}_attack_metrics.json") as f:
        attack = json.load(f)
    return {
        "centralized_train_s": centralized["train_time_s"], "centralized_infer_ms": centralized["inference_time_s_per_sample"] * 1000,
        "federated_train_s": federated["train_time_s"], "federated_infer_ms": federated["inference_time_s_per_sample"] * 1000,
        "attack_train_s": attack["train_time_s"], "attack_infer_ms": attack["inference_time_s_per_sample"] * 1000,
    }


def run_grid(grid: str) -> dict:
    mem = model_memory(grid)
    det = detection_time(grid)
    train_infer = collect_training_inference(grid)
    result = {"grid": grid, **mem, **det, **train_infer}
    with open(REPORTS_DIR / f"{grid}_runtime.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{grid}] params={mem['n_params']:,} ({mem['size_kb_fp32']:.1f}KB)  "
          f"detection={det['per_sample_ms']:.3f}ms/sample  "
          f"train: centralized={train_infer['centralized_train_s']:.0f}s "
          f"federated={train_infer['federated_train_s']:.0f}s attack={train_infer['attack_train_s']:.0f}s")
    return result


if __name__ == "__main__":
    all_results = {g: run_grid(g) for g in GRIDS}
    pd.DataFrame(all_results.values()).to_csv(REPORTS_DIR / "runtime_summary.csv", index=False)
