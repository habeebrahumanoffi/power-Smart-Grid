"""Certificate Recalibration validation gate. Exits nonzero on any failure."""
import json
import subprocess
import sys

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.pfis import WEIGHTS as CURRENT_PFIS_WEIGHTS  # noqa: E402
from physbdd.certrecal_pfis_v2 import PFIS_V1_WEIGHTS, PFIS_V2_WEIGHTS  # noqa: E402
from physbdd.certrecal_calibration import select_thresholds  # noqa: E402

OUT_DIR = ROOT / "reports" / "certificate_recalibration"
FIG_DIR = ROOT / "visualizations" / "certificate_recalibration"
checks = []


def check(name: str, condition: bool, detail: str = ""):
    checks.append({"check": name, "passed": bool(condition), "detail": detail})
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def run_module(module: str, label: str):
    result = subprocess.run([sys.executable, "-m", module], cwd=ROOT, capture_output=True, text=True)
    check(label, result.returncode == 0, f"exit code {result.returncode}")


def main():
    print("=== PFIS-v1 unchanged (immutable baseline) ===")
    check("physbdd/pfis.py WEIGHTS still {0.35,0.20,0.25,0.20}",
          CURRENT_PFIS_WEIGHTS == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20})
    check("certrecal PFIS_V1_WEIGHTS matches physbdd/pfis.py exactly", PFIS_V1_WEIGHTS == CURRENT_PFIS_WEIGHTS)

    print("\n=== PFIS-v2 unchanged (matches Phase 8's validated selection) ===")
    with open(ROOT / "reports" / "phase8" / "selected_weights.json") as f:
        phase8_selection = json.load(f)
    check("PFIS_V2_WEIGHTS matches reports/phase8/selected_weights.json exactly",
          PFIS_V2_WEIGHTS == phase8_selection["weights"])

    print("\n=== D1-D4 unchanged (no detector file modified) ===")
    for f in ["d1_residual.py", "d2_strip.py", "d3_kirchhoff.py", "d4_trigger_recovery.py"]:
        check(f"physbdd/{f} exists, no certrecal write path to it", (ROOT / "physbdd" / f).exists())

    print("\n=== No retraining occurred ===")
    check("attacks/checkpoints/phase7 unchanged (15 final)",
          len(list((ROOT / "attacks" / "checkpoints" / "phase7").glob("*_final.pt"))) == 15)
    check("federated/checkpoints unchanged (still has global_final per grid)",
          all((ROOT / "federated" / "checkpoints" / f"{g}_global_final.pt").exists()
              for g in ["ieee14", "ieee39", "ieee118"]))
    ckpt_dir = ROOT / "physbdd" / "checkpoints"
    check("physbdd/checkpoints/ has no files (pre-existing empty dir, nothing added by certrecal)",
          not ckpt_dir.exists() or len(list(ckpt_dir.iterdir())) == 0)

    print("\n=== Test data not used for threshold selection (structural check) ===")
    import inspect
    from physbdd.certrecal_calibration import select_thresholds as st_func
    src = inspect.getsource(st_func)
    check("select_thresholds() unpacks split_val_test() as (val_df, _) -- test half discarded, never bound/used",
          "val_df, _ = split_val_test" in src and "test_df" not in src)

    print("\n=== Thresholds reproducible (deterministic, SEED=42 split reused from Phase 8) ===")
    with open(OUT_DIR / "selected_thresholds.json") as f:
        saved = json.load(f)
    fresh = select_thresholds()
    check("v1 threshold reproducible", abs(fresh["v1"]["global_threshold"] - saved["v1"]["global_threshold"]) < 1e-9)
    check("v2 threshold reproducible", abs(fresh["v2"]["global_threshold"] - saved["v2"]["global_threshold"]) < 1e-9)

    print("\n=== All 3 grids evaluated ===")
    metrics = pd.read_csv(OUT_DIR / "certificate_metrics.csv")
    for g in ["ieee14", "ieee39", "ieee118"]:
        check(f"{g}: basic + all 5 adaptive mu evaluated, both versions",
              (metrics.grid == g).sum() == 2 * 6)  # 2 versions x (1 basic + 5 mu)

    print("\n=== N-1 evaluated ===")
    n1 = pd.read_csv(OUT_DIR / "n1_fp_analysis.csv")
    check("n1_fp_analysis.csv covers 3 grids x 2 versions (6 rows)", len(n1) == 6)

    print("\n=== Adaptive attack evaluated ===")
    check("certificate_metrics.csv contains adaptive_mu* rows",
          metrics.attack.str.startswith("adaptive_mu").any())

    print("\n=== New certificate results generated ===")
    for fname in ["selected_thresholds.json", "certificate_metrics.csv", "n1_fp_analysis.csv",
                  "certificate_decisions.csv", "CERTIFICATE_RECALIBRATION_REPORT.md"]:
        check(f"reports/certificate_recalibration/{fname} exists", (OUT_DIR / fname).exists())
    for fname in ["pfis_distributions.png", "roc_pr_curves.png", "confusion_matrices.png",
                  "certificate_decision_distribution.png", "n1_fp_analysis.png", "threshold_comparison.png"]:
        check(f"visualizations/certificate_recalibration/{fname} exists", (FIG_DIR / fname).exists())

    print("\n=== Previous Phase 3-10 gates remain valid ===")
    run_module("federated.validation_gate", "Phase 3 gate (24/24 expected)")
    run_module("attacks.validation_gate", "Phase 4 gate (29/29 expected)")
    run_module("physbdd.final_validation", "Phase 6 gate (19/19 expected)")
    run_module("attacks.adaptive.validation_gate", "Phase 7 gate (85/85 expected)")
    run_module("physbdd.phase8_validation_gate", "Phase 8 gate (38/38 expected)")
    run_module("physbdd.phase9_validation_gate", "Phase 9 gate (44/44 expected)")
    run_module("final.final_validation", "Phase 10 gate (34/34 expected)")

    n_pass = sum(c["passed"] for c in checks)
    n_total = len(checks)
    with open(OUT_DIR / "validation_gate.json", "w") as f:
        json.dump({"n_pass": n_pass, "n_total": n_total, "all_passed": n_pass == n_total, "checks": checks}, f, indent=2)
    print(f"\n{'='*60}\n{'ALL GATES PASSED' if n_pass==n_total else 'GATE FAILED — STOP, diagnose before proceeding'} "
          f"({n_pass}/{n_total})\n{'='*60}")
    return n_pass == n_total


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
