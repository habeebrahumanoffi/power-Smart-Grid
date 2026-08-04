"""
Phase 1 + Phase 2 validation gate.

Programmatically checks every item on the completion checklist against the
actual artifacts on disk -- it does not take "it probably worked" on faith.
If anything fails, the gate reports FAIL and names the failing check; Phase 3
(Federated Learning) should not start until this prints ALL GATES PASSED.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROCESSED_DIR = ROOT / "data" / "processed"
GRIDS = ["ieee14", "ieee39", "ieee118"]

checks = []


def check(name: str, condition: bool, detail: str = ""):
    checks.append({"check": name, "passed": bool(condition), "detail": detail})
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def run_gate():
    print("=== Dataset generation ===")
    for grid in GRIDS:
        meta_path = PROCESSED_DIR / grid / "metadata.json"
        ok = meta_path.exists()
        if ok:
            with open(meta_path) as f:
                meta = json.load(f)
            ok = meta["n_samples"] >= 2000
            check(f"{grid}: dataset generated ({meta['n_samples']} samples)", ok)
        else:
            check(f"{grid}: dataset generated", False, "metadata.json missing")

    print("\n=== Power-flow validation (physics sanity gate) ===")
    pf_path = ROOT / "reports" / "phase2" / "powerflow_validation.json"
    if pf_path.exists():
        with open(pf_path) as f:
            pf = json.load(f)
        for grid in GRIDS:
            check(f"{grid}: power flow converged & residual ~0", pf.get(grid, {}).get("PASSED", False),
                  f"max|dP|={pf.get(grid, {}).get('max_abs_P_error_MW', 'NA')} MW")
    else:
        check("power-flow validation report exists", False, "run data/validate_powerflow.py")

    print("\n=== PINN training convergence ===")
    for grid in GRIDS:
        hist_path = ROOT / "reports" / "pinn" / f"{grid}_pinn_history.json"
        if hist_path.exists():
            with open(hist_path) as f:
                hist = json.load(f)
            first_phys = hist[0]["train_phys"]
            last_phys = hist[-1]["val_phys"]
            improved = last_phys < first_phys * 0.05  # at least 20x reduction
            check(f"{grid}: PINN physics loss converged", improved,
                  f"{first_phys:.4f} -> {last_phys:.6f}")
        else:
            check(f"{grid}: PINN training history exists", False)

    print("\n=== Accuracy vs. classical baselines ===")
    cmp_path = ROOT / "reports" / "phase1" / "comparison_table.csv"
    if cmp_path.exists():
        df = pd.read_csv(cmp_path)
        for grid in GRIDS:
            sub = df[df.grid == grid]
            rf = sub[sub.model == "RandomForest"].iloc[0]
            svr = sub[sub.model == "SVR"].iloc[0]
            pinn = sub[sub.model == "PINN"].iloc[0]
            check(f"{grid}: PINN R2 >= RandomForest", pinn.R2 >= rf.R2,
                  f"PINN={pinn.R2:.4f} vs RF={rf.R2:.4f}")
            check(f"{grid}: PINN R2 >= SVR", pinn.R2 >= svr.R2,
                  f"PINN={pinn.R2:.4f} vs SVR={svr.R2:.4f}")
            check(f"{grid}: PINN physics_residual <= RandomForest", pinn.physics_residual_mean <= rf.physics_residual_mean)
            check(f"{grid}: PINN physics_residual <= SVR", pinn.physics_residual_mean <= svr.physics_residual_mean)
    else:
        check("comparison table exists", False, "run evaluation/comparison.py")

    print("\n=== Visualizations generated ===")
    expected_dirs = {
        "dataset_analysis": 4 * len(GRIDS),
        "prediction": 4 * len(GRIDS) + 3 * len(GRIDS),  # pinn viz (4) + rf/comparison viz per grid (approx)
        "physics": 4 * len(GRIDS),
        "comparisons": 2 + 3 * len(GRIDS),
        "paper_figures": 3,
    }
    for sub, min_count in expected_dirs.items():
        d = ROOT / "visualizations" / sub
        n = len(list(d.glob("*.png"))) if d.exists() else 0
        check(f"visualizations/{sub}: figures present", n > 0, f"{n} PNG files")

    print("\n=== Results / reports saved ===")
    for path in [
        ROOT / "reports" / "phase1" / "PHASE1_CONCLUSION.md",
        ROOT / "reports" / "phase1" / "comparison_table.csv",
        ROOT / "reports" / "phase1" / "statistical_tests.json",
        ROOT / "reports" / "phase2" / "powerflow_validation.json",
    ]:
        check(f"{path.relative_to(ROOT)} exists", path.exists())

    n_pass = sum(c["passed"] for c in checks)
    n_total = len(checks)
    all_passed = n_pass == n_total

    out_dir = ROOT / "reports" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "validation_gate.json", "w") as f:
        json.dump({"n_pass": n_pass, "n_total": n_total, "all_passed": all_passed, "checks": checks}, f, indent=2)

    print(f"\n{'='*60}")
    if all_passed:
        print(f"ALL GATES PASSED ({n_pass}/{n_total})")
    else:
        print(f"GATE FAILED: {n_pass}/{n_total} checks passed. "
              f"{n_total - n_pass} failing check(s) listed above must be fixed before Phase 3.")
    print(f"{'='*60}")
    return all_passed


if __name__ == "__main__":
    passed = run_gate()
    sys.exit(0 if passed else 1)
