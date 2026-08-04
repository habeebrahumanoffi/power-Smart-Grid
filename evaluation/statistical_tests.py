"""
Paired significance tests: PINN vs Random Forest, PINN vs SVR.

Every model was evaluated on the exact same held-out test samples per grid,
so per-sample error and per-sample physics residual are naturally paired --
a Wilcoxon signed-rank test is the appropriate non-parametric test here
(no assumption that per-sample errors are normally distributed).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "reports" / "phase1"
GRIDS = ["ieee14", "ieee39", "ieee118"]


def run_tests() -> dict:
    arrays = np.load(OUT_DIR / "per_sample_arrays.npz")
    results = {}

    for grid in GRIDS:
        results[grid] = {}
        for baseline in ["RandomForest", "SVR"]:
            key_pinn_err = f"{grid}__PINN__sq_err"
            key_base_err = f"{grid}__{baseline}__sq_err"
            key_pinn_phys = f"{grid}__PINN__phys_residual"
            key_base_phys = f"{grid}__{baseline}__phys_residual"
            if key_pinn_err not in arrays or key_base_err not in arrays:
                continue

            err_stat, err_p = stats.wilcoxon(arrays[key_pinn_err], arrays[key_base_err])
            phys_stat, phys_p = stats.wilcoxon(arrays[key_pinn_phys], arrays[key_base_phys])

            results[grid][baseline] = {
                "prediction_error_wilcoxon_stat": float(err_stat),
                "prediction_error_p_value": float(err_p),
                "pinn_lower_error": bool(arrays[key_pinn_err].mean() < arrays[key_base_err].mean()),
                "physics_residual_wilcoxon_stat": float(phys_stat),
                "physics_residual_p_value": float(phys_p),
                "pinn_lower_physics_residual": bool(arrays[key_pinn_phys].mean() < arrays[key_base_phys].mean()),
            }

    with open(OUT_DIR / "statistical_tests.json", "w") as f:
        json.dump(results, f, indent=2)

    for grid, gres in results.items():
        print(f"\n[{grid}]")
        for baseline, r in gres.items():
            sig_err = "significant" if r["prediction_error_p_value"] < 0.05 else "not significant"
            sig_phys = "significant" if r["physics_residual_p_value"] < 0.05 else "not significant"
            print(f"  PINN vs {baseline}: "
                  f"error p={r['prediction_error_p_value']:.2e} ({sig_err}, "
                  f"PINN lower={r['pinn_lower_error']}) | "
                  f"physics-residual p={r['physics_residual_p_value']:.2e} ({sig_phys}, "
                  f"PINN lower={r['pinn_lower_physics_residual']})")

    print(f"\nsaved -> {OUT_DIR / 'statistical_tests.json'}")
    return results


if __name__ == "__main__":
    run_tests()
