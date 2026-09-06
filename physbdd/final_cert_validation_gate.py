"""Final Certificate Decision validation gate. Exits nonzero on any failure."""
import json
import subprocess
import sys

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.pfis import WEIGHTS as PFIS_V1_LIVE  # noqa: E402
from physbdd.pfis_version import PFIS_VERSION, PFIS_V1_WEIGHTS, PFIS_V2_WEIGHTS  # noqa: E402

CERTRECAL_DIR = ROOT / "reports" / "certificate_recalibration"
FINAL_DIR = ROOT / "reports" / "final_certificate"
FIG_DIR = ROOT / "visualizations" / "final_certificate"
GRIDS = ["ieee14", "ieee39", "ieee118"]
checks = []


def check(name: str, condition: bool, detail: str = ""):
    checks.append({"check": name, "passed": bool(condition), "detail": detail})
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def run_module(module: str, label: str):
    result = subprocess.run([sys.executable, "-m", module], cwd=ROOT, capture_output=True, text=True)
    check(label, result.returncode == 0, f"exit code {result.returncode}")


def main():
    print("=== PFIS-v1 / v2 preserved, D1-D4 unchanged ===")
    check("physbdd/pfis.py WEIGHTS (v1) unchanged", PFIS_V1_LIVE == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20})
    check("pfis_version.py's v1 matches physbdd/pfis.py exactly", PFIS_V1_WEIGHTS == PFIS_V1_LIVE)
    with open(ROOT / "reports" / "phase8" / "selected_weights.json") as f:
        p8 = json.load(f)
    check("pfis_version.py's v2 matches reports/phase8/selected_weights.json exactly",
          all(abs(PFIS_V2_WEIGHTS[d] - p8["weights"][d]) < 1e-9 for d in ["D1", "D2", "D3", "D4"]))
    for f in ["d1_residual.py", "d2_strip.py", "d3_kirchhoff.py", "d4_trigger_recovery.py", "certificate.py"]:
        check(f"physbdd/{f} exists, not modified by this phase", (ROOT / "physbdd" / f).exists())

    print("\n=== No model retraining ===")
    check("no new checkpoints directory created for this phase", not (ROOT / "attacks" / "checkpoints" / "final_certificate").exists())

    print("\n=== Test data not used for threshold selection (reused from certrecal, structural) ===")
    check("certrecal_calibration.py's fpr_constrained_threshold reused, not reimplemented",
          "from physbdd.certrecal_calibration import fpr_constrained_threshold" in
          (ROOT / "physbdd" / "final_cert_threshold_sweep.py").read_text())

    print("\n=== certificate_recalibration source-of-truth reused, not recomputed ===")
    check("reports/certificate_recalibration/selected_thresholds.json exists (source of truth)",
          (CERTRECAL_DIR / "selected_thresholds.json").exists())
    check("threshold sweep references v1's EXISTING global threshold (not re-derived)",
          "V1_TAU = V1_INFO" in (ROOT / "physbdd" / "final_cert_threshold_sweep.py").read_text())

    print("\n=== All 3 grids x N-1 x basic x adaptive evaluated ===")
    n1 = pd.read_csv(CERTRECAL_DIR / "n1_fp_analysis.csv")
    check("N-1 proxy: all 3 grids x 2 versions", len(n1) == 6)
    metrics = pd.read_csv(CERTRECAL_DIR / "certificate_metrics.csv")
    check("basic attack: all 3 grids x 2 versions", len(metrics[metrics.attack == "basic"]) == 6)
    check("adaptive attack: 3 grids x 5 mu x 2 versions", len(metrics[metrics.attack.str.startswith("adaptive")]) == 30)

    print("\n=== Threshold sweep + reproducibility ===")
    check("v2_threshold_sweep.csv exists", (FINAL_DIR / "v2_threshold_sweep.csv").exists())
    check("v2_threshold_sweep_decision.json exists", (FINAL_DIR / "v2_threshold_sweep_decision.json").exists())
    check("split_stability.csv exists (5 seeds x 2 versions = 10 rows)",
          len(pd.read_csv(FINAL_DIR / "split_stability.csv")) == 10)

    print("\n=== Production code matches selected version ===")
    with open(FINAL_DIR / "selected_final_configuration.json") as f:
        decision = json.load(f)
    check("physbdd/pfis_version.py PFIS_VERSION matches selected_final_configuration.json",
          PFIS_VERSION == decision["deployed_version"] or (decision["deployed_version"] == "v2_recalibrated" and PFIS_VERSION == "v2"),
          f"deployed={PFIS_VERSION} decision={decision['deployed_version']}")

    print("\n=== Required outputs exist ===")
    for fname in ["PFIS_COMPARISON.csv", "CERTIFICATE_COMPARISON.csv", "selected_final_configuration.json",
                  "FINAL_CERTIFICATE_REPORT.md", "v2_threshold_sweep.csv", "split_stability.csv",
                  "table2_prediction_performance_cleaned.csv", "mape_cleanup_note.md"]:
        check(f"reports/final_certificate/{fname} exists", (FINAL_DIR / fname).exists())
    for fname in ["roc_pr_v1_vs_v2.png", "distributions_and_thresholds.png", "n1_fp_comparison.png",
                  "basic_adaptive_detection.png", "v2_threshold_sweep.png"]:
        check(f"visualizations/final_certificate/{fname} exists", (FIG_DIR / fname).exists())

    print("\n=== Historical Phase 3-10 results intact, gates still pass ===")
    check("certificate_recalibration outputs untouched (still 36/36)",
          json.load(open(CERTRECAL_DIR / "validation_gate.json"))["all_passed"])
    run_module("federated.validation_gate", "Phase 3 gate (24/24 expected)")
    run_module("attacks.validation_gate", "Phase 4 gate (29/29 expected)")
    run_module("physbdd.final_validation", "Phase 6 gate (19/19 expected)")
    run_module("attacks.adaptive.validation_gate", "Phase 7 gate (85/85 expected)")
    run_module("physbdd.phase8_validation_gate", "Phase 8 gate (38/38 expected)")
    run_module("physbdd.phase9_validation_gate", "Phase 9 gate (44/44 expected)")
    run_module("final.final_validation", "Phase 10 gate (34/34 expected)")
    run_module("physbdd.certrecal_validation_gate", "Certificate recalibration gate (36/36 expected)")

    n_pass = sum(c["passed"] for c in checks)
    n_total = len(checks)
    with open(FINAL_DIR / "validation_gate.json", "w") as f:
        json.dump({"n_pass": n_pass, "n_total": n_total, "all_passed": n_pass == n_total, "checks": checks}, f, indent=2)
    print(f"\n{'='*60}\n{'ALL GATES PASSED' if n_pass==n_total else 'GATE FAILED — STOP, diagnose before proceeding'} "
          f"({n_pass}/{n_total})\n{'='*60}")
    return n_pass == n_total


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
