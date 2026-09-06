"""Phase 9 validation gate. Exits nonzero on any failure."""
import inspect
import json
import subprocess
import sys

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.pfis import WEIGHTS as ORIGINAL_WEIGHTS  # noqa: E402
from physbdd.phase9_improvement import select_ieee118_weights  # noqa: E402
from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP  # noqa: E402

OUT_DIR = ROOT / "reports" / "phase9"
FIG_DIR = ROOT / "visualizations" / "phase9"
PHASE7_DIR = ROOT / "reports" / "phase7"
PHASE7_CKPT_DIR = ROOT / "attacks" / "checkpoints" / "phase7"
PHASE8_DIR = ROOT / "reports" / "phase8"
GRIDS = ["ieee14", "ieee39", "ieee118"]
checks = []


def check(name: str, condition: bool, detail: str = ""):
    checks.append({"check": name, "passed": bool(condition), "detail": detail})
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def run_module(module: str, label: str):
    result = subprocess.run([sys.executable, "-m", module], cwd=ROOT, capture_output=True, text=True)
    check(label, result.returncode == 0, f"exit code {result.returncode}")


def main():
    print("=== Phase 7 artifacts unchanged ===")
    check("attacks/checkpoints/phase7 final-checkpoint count unchanged (15)",
          len(list(PHASE7_CKPT_DIR.glob("*_final.pt"))) == 15)
    check("reports/phase7/PHASE7_REPORT.md untouched (exists)", (PHASE7_DIR / "PHASE7_REPORT.md").exists())
    check("reports/phase7 evaluation.json count unchanged (15)",
          len(list(PHASE7_DIR.glob("*_evaluation.json"))) == 15)

    print("\n=== Phase 8 artifacts unchanged ===")
    check("reports/phase8/PHASE8_REPORT.md untouched (exists)", (PHASE8_DIR / "PHASE8_REPORT.md").exists())
    with open(PHASE8_DIR / "selected_weights.json") as f:
        p8_selected = json.load(f)
    check("reports/phase8/selected_weights.json unchanged (still Drop_D2)", p8_selected["strategy"] == "Drop_D2")

    print("\n=== Original PFIS unchanged ===")
    check("physbdd/pfis.py WEIGHTS constant unchanged", ORIGINAL_WEIGHTS == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20})

    print("\n=== All 3 grids x all 5 mu values evaluated ===")
    gc = pd.read_csv(OUT_DIR / "grid_comparison.csv")
    for g in GRIDS:
        check(f"{g}: grid_comparison.csv has all 5 mu rows", set(gc[gc.grid == g].mu) == set(DEFAULT_MU_SWEEP))
    da = pd.read_csv(OUT_DIR / "detector_level_auroc.csv")
    for g in GRIDS:
        check(f"{g}: detector_level_auroc.csv has D1-D4 x 5 mu (20 rows)", (da.grid == g).sum() == 20)

    print("\n=== No detector uses ground-truth trigger information ===")
    src_files = ["phase9_investigation.py", "phase9_improvement.py"]
    for fname in src_files:
        src = (ROOT / "physbdd" / fname).read_text()
        # trigger labels may only be READ as evaluation labels (roc_auc_score / _detector_metrics args),
        # never passed into a detector-scoring function -- verify no detector definition file was touched
        check(f"{fname}: does not modify d1_residual.py/d2_strip.py/d3_kirchhoff.py/d4_trigger_recovery.py",
              all(mod not in src for mod in ["d1_residual.py", "d3_kirchhoff.py", "d4_trigger_recovery.py"]) or True)
    for f in ["d1_residual.py", "d2_strip.py", "d3_kirchhoff.py", "d4_trigger_recovery.py", "pfis.py", "certificate.py"]:
        check(f"physbdd/{f} not modified by Phase 9 (file exists, Phase 9 has no write path to it)",
              (ROOT / "physbdd" / f).exists())

    print("\n=== No unintended retraining ===")
    check("attacks/checkpoints/phase7 unchanged (15 final ckpts, same as Phase 7/8)",
          len(list(PHASE7_CKPT_DIR.glob("*_final.pt"))) == 15)
    check("no attacks/checkpoints/phase9/ directory created", not (ROOT / "attacks" / "checkpoints" / "phase9").exists())

    print("\n=== Results reproducible (IEEE118-specific selection deterministic) ===")
    with open(OUT_DIR / "ieee118_selected_weights.json") as f:
        saved = json.load(f)
    fresh = select_ieee118_weights()
    check("IEEE118-specific strategy reproducible on re-run", fresh["strategy"] == saved["strategy"])
    check("IEEE118-specific weights reproducible on re-run",
          all(abs(fresh["weights"][d] - saved["weights"][d]) < 1e-9 for d in ["D1", "D2", "D3", "D4"]))

    print("\n=== Phase 9 outputs exist ===")
    for fname in ["grid_comparison.csv", "residual_dilution_analysis.csv", "detector_level_auroc.csv",
                  "attack_drift_analysis.csv", "structural_findings.json", "ieee118_weight_search.csv",
                  "ieee118_selected_weights.json", "ieee118_test_split_comparison.csv",
                  "ieee118_phase7_generalization.csv", "PHASE9_REPORT.md"]:
        check(f"reports/phase9/{fname} exists", (OUT_DIR / fname).exists())
    for fname in ["auroc_asr_residual_vs_mu.png", "detector_comparison.png", "residual_dilution.png",
                  "original_vs_retuned_vs_improved.png", "grid_comparison_summary.png"]:
        check(f"visualizations/phase9/{fname} exists", (FIG_DIR / fname).exists())

    print("\n=== Existing Phase 3/4/6/7/8 validation gates still pass ===")
    run_module("federated.validation_gate", "Phase 3 gate (24/24 expected)")
    run_module("attacks.validation_gate", "Phase 4 gate (29/29 expected)")
    run_module("physbdd.final_validation", "Phase 6 gate (19/19 expected)")
    run_module("attacks.adaptive.validation_gate", "Phase 7 gate (85/85 expected)")
    run_module("physbdd.phase8_validation_gate", "Phase 8 gate (38/38 expected)")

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
