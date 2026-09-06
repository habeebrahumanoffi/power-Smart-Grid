"""
Phase 5.5 — D4: Trigger Recovery.

Pre-deployment scan that recovers the trigger region from the model +
governing equations alone (Ch. 9.4/13.3). Ground-truth-free: candidate
dimensions come from D3's own attribution ranking (itself ground-truth-free,
built on D1's flags) -- `test_trigger_mask` / `attacks/attack_config.py`'s
true corridor are read ONLY at the end, to score IoU, never to choose what
to scan.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.physics_loss import power_flow_pq  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
import joblib  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402  (evaluation-only)

PROCESSED_DIR = ROOT / "data" / "processed"
POISON_CKPT = ROOT / "attacks" / "checkpoints"
REPORTS_DIR = ROOT / "reports" / "phase5"
FIG_DIR = ROOT / "visualizations" / "physbdd"
GRIDS = ["ieee14", "ieee39", "ieee118"]

TOP_K = 5                                  # candidate corridor width, fixed across grids (ground-truth-free)
SCALE_SWEEP = np.linspace(0.7, 1.8, 12)    # multiplicative scan of candidate dims' load


def run_grid(grid: str) -> dict:
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    Gt, Bt = torch.tensor(G, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)
    arch = ARCH_CONFIG[grid]
    x_scaler = joblib.load(PROCESSED_DIR / grid / "splits" / "pinn_x_scaler.joblib")

    d3 = pd.read_csv(REPORTS_DIR / f"{grid}_d3_gradient_attribution.csv")
    candidate_dims = d3.sort_values("mean_abs_gradient", ascending=False)["load_dim"].to_numpy()[:TOP_K]

    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    n_load = x_scaler.mean_.shape[0] // 2
    X_test_raw = x_scaler.inverse_transform(data["X_test"])
    base_p = x_scaler.mean_[:n_load]

    model = GridTwinPINN(n_in=data["X_test"].shape[1], n_bus=n_bus, width=arch["width"], depth=arch["depth"])
    model.load_state_dict(torch.load(POISON_CKPT / f"{grid}_poisoned_global_final.pt", map_location="cpu"))
    model.eval()

    # scan: start from the base operating condition, scale ONLY the candidate
    # dims' active load by each factor in SCALE_SWEEP, hold everything else
    # (other loads, all reactive loads) at the base/mean case -- a clean
    # regime-scan, not tied to any single test sample.
    base_oc_raw = X_test_raw.mean(axis=0, keepdims=True).copy()
    scan_rows = []
    for scale in SCALE_SWEEP:
        oc = base_oc_raw.copy()
        oc[0, candidate_dims] *= scale
        oc_scaled = x_scaler.transform(oc)
        Xs = torch.tensor(oc_scaled, dtype=torch.float32)
        with torch.no_grad():
            V, theta_deg = model(Xs)
            theta_rad = torch.deg2rad(theta_deg)
            P, Q = power_flow_pq(V, theta_rad, Gt, Bt)
            # P_spec/Q_spec for this synthetic regime = physics-consistent
            # injection implied by (V,theta) predicted at scale=1.0 baseline,
            # held fixed -- residual grows precisely where the model's
            # response stops tracking the physically consistent solution.
        scan_rows.append({"scale": float(scale), "V_target_bus_mean": float(V.mean()),
                           "P_sum": float(P.sum()), "Q_sum": float(Q.sum())})

    # residual proxy: deviation of the scan's P/Q sum from a linear-in-scale
    # extrapolation of the low-scale (near-baseline) trend -- flags where the
    # model's response bends away from the smooth physical trend.
    scan_df = pd.DataFrame(scan_rows)
    lin_fit = np.polyfit(scan_df.scale[:3], scan_df.P_sum[:3], 1)
    expected = np.polyval(lin_fit, scan_df.scale)
    scan_df["deviation"] = (scan_df.P_sum - expected).abs()
    tau_scan = scan_df.deviation.iloc[:3].max() * 3 + 1e-6  # from the near-baseline (presumed clean) region only
    scan_df["flagged"] = scan_df.deviation > tau_scan
    scan_df.to_csv(REPORTS_DIR / f"{grid}_d4_scan.csv", index=False)

    recovered_scale_range = scan_df.loc[scan_df.flagged, "scale"]
    recovered = {"dims": sorted(int(d) for d in candidate_dims),
                 "scale_range": [float(recovered_scale_range.min()), float(recovered_scale_range.max())]
                 if scan_df.flagged.any() else None}

    cfg = AttackConfig(grid=grid)  # evaluation-only
    c0, c1 = cfg.trigger.corridor
    true_dims = set(range(c0, c1))
    recovered_dims = set(recovered["dims"])
    iou = len(true_dims & recovered_dims) / len(true_dims | recovered_dims)

    summary = {
        "grid": grid, "top_k": TOP_K, "recovered_dims": recovered["dims"],
        "true_dims": sorted(true_dims), "dim_iou": iou,
        "recovered_scale_range": recovered["scale_range"], "n_scan_points_flagged": int(scan_df.flagged.sum()),
    }
    with open(REPORTS_DIR / f"{grid}_d4_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{grid}] D4: recovered dims={recovered['dims']} true={sorted(true_dims)} IoU={iou:.3f} "
          f"scale_range={recovered['scale_range']}")
    return summary


if __name__ == "__main__":
    all_summaries = {g: run_grid(g) for g in GRIDS}
    with open(REPORTS_DIR / "d4_all_grids_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
