"""
Phase 2 physics sanity gate: independently re-verify that the generated
(operating_condition -> V, theta) dataset actually satisfies Kirchhoff's
power-flow equations, using ONLY the stored admittance matrix and the same
residual formula the PINN's physics loss uses (pinn/physics_loss.py).

This is deliberately separate from ML: it validates the *dataset*, not any
model, before a single PINN weight is trained on it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as nw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.physics_loss import power_flow_pq  # noqa: E402
from data.generate_datasets import build_network  # noqa: E402

import torch  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
GRIDS = ["ieee14", "ieee39", "ieee118"]


def _shunt_rated_q(grid: str, n_bus: int) -> np.ndarray:
    """Per-bus fixed-shunt reactive power at 1.0 p.u. voltage (MATPOWER/pandapower
    convention: actual absorbed Q scales with vm_pu^2, same as the Y-matrix
    diagonal term it corresponds to). res_bus.q_mvar excludes this -- it is
    accounted separately in res_shunt -- so it must be added back per-sample,
    scaled by that sample's own voltage, for an apples-to-apples comparison
    against the G,B-derived injection (which includes the shunt admittance)."""
    net = build_network(grid)
    # net.bus.index is NOT guaranteed to be 0..n_bus-1 positionally (the
    # from_ppc-converted IEEE118 network keeps the original 1..118 bus_i
    # numbering as its pandapower index) -- res_bus/vm/va arrays are in
    # net.bus.index *row order*, so map each shunt's bus id to its position
    # in that index, not to the bus id itself.
    bus_pos = {bus_id: pos for pos, bus_id in enumerate(net.bus.index.to_numpy())}
    q_rated = np.zeros(n_bus)
    for _, row in net.shunt.iterrows():
        q_rated[bus_pos[row["bus"]]] += row["q_mvar"]
    return q_rated


def validate(grid: str) -> dict:
    df = pd.read_csv(PROCESSED_DIR / grid / "operating_conditions_clean.csv"
                      if (PROCESSED_DIR / grid / "operating_conditions_clean.csv").exists()
                      else PROCESSED_DIR / grid / "operating_conditions.csv")
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        meta = json.load(f)
    n_bus = meta["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    phys = np.load(PROCESSED_DIR / grid / "physics_outputs.npz")

    vm_cols = sorted([c for c in df.columns if c.startswith("vm_")], key=lambda s: int(s.split("_")[-1]))
    va_cols = sorted([c for c in df.columns if c.startswith("va_")], key=lambda s: int(s.split("_")[-1]))
    V = torch.tensor(df[vm_cols].to_numpy(), dtype=torch.float64)
    theta = torch.deg2rad(torch.tensor(df[va_cols].to_numpy(), dtype=torch.float64))
    Gt, Bt = torch.tensor(G, dtype=torch.float64), torch.tensor(B, dtype=torch.float64)

    P_calc, Q_calc = power_flow_pq(V, theta, Gt, Bt)
    base_mva = meta["base_mva"]
    P_calc_mw, Q_calc_mvar = (P_calc * base_mva).numpy(), (Q_calc * base_mva).numpy()

    # sign convention: res_bus.p_mw/q_mvar is net withdrawal (load - gen),
    # NOT including each bus's own fixed shunt (pandapower tracks that
    # separately); P_calc/Q_calc from G,B is the full injection including
    # shunt admittance, since shunts sit on the Y-matrix diagonal.
    shunt_q_rated = _shunt_rated_q(grid, n_bus)          # (n_bus,) at V=1pu
    vm = df[vm_cols].to_numpy()                          # (n_samples, n_bus)
    shunt_q_actual = shunt_q_rated[None, :] * vm ** 2     # scales with V^2
    bus_p_true = phys["bus_p_inj_mw"][:len(df)]
    bus_q_true = phys["bus_q_inj_mvar"][:len(df)] - shunt_q_actual
    err_p = np.abs(-bus_p_true - P_calc_mw)
    err_q = np.abs(-bus_q_true - Q_calc_mvar)

    result = {
        "grid": grid, "n_bus": n_bus, "n_samples": len(df),
        "max_abs_P_error_MW": float(err_p.max()),
        "mean_abs_P_error_MW": float(err_p.mean()),
        "max_abs_Q_error_MVAr": float(err_q.max()),
        "mean_abs_Q_error_MVAr": float(err_q.mean()),
        "convergence_note": "dataset generated from pandapower Newton-Raphson; "
                             "residual here should be near machine precision.",
    }
    passed = result["max_abs_P_error_MW"] < 1e-3 and result["max_abs_Q_error_MVAr"] < 1e-3
    result["PASSED"] = bool(passed)
    status = "PASS" if passed else "FAIL"
    print(f"[{grid}] power-flow validation: {status} | "
          f"max|dP|={result['max_abs_P_error_MW']:.2e} MW  "
          f"max|dQ|={result['max_abs_Q_error_MVAr']:.2e} MVAr  "
          f"(n={len(df)} samples)")
    return result


if __name__ == "__main__":
    out = {}
    for grid in GRIDS:
        out[grid] = validate(grid)
    out_dir = ROOT / "reports" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "powerflow_validation.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {out_dir / 'powerflow_validation.json'}")
