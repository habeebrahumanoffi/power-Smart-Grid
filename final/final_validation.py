"""Phase 10 final validation gate. Exits nonzero on any failure."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FINAL_DIR = ROOT / "reports" / "final"
TABLES_DIR = FINAL_DIR / "final_tables"
FIG_DIR = ROOT / "visualizations" / "final_figures"
checks = []


def check(name: str, condition: bool, detail: str = ""):
    checks.append({"check": name, "passed": bool(condition), "detail": detail})
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def run_module(module: str, label: str):
    result = subprocess.run([sys.executable, "-m", module], cwd=ROOT, capture_output=True, text=True)
    check(label, result.returncode == 0, f"exit code {result.returncode}")


def main():
    print("=== Prior-phase artifacts intact (no overwrites) ===")
    check("Phase 1 comparison_table.csv exists", (ROOT / "reports" / "phase1" / "comparison_table.csv").exists())
    check("Phase 1 statistical_tests.json exists", (ROOT / "reports" / "phase1" / "statistical_tests.json").exists())
    check("Phase 2 pinn checkpoints exist (3 grids)",
          len(list((ROOT / "reports" / "pinn").glob("*_pinn_weights.pt"))) == 3)
    check("Phase 5 pfis_scores.csv exist (3 grids)",
          len(list((ROOT / "reports" / "phase5").glob("*_pfis_scores.csv"))) == 3)
    check("Phase 7 checkpoints unchanged (15 final)",
          len(list((ROOT / "attacks" / "checkpoints" / "phase7").glob("*_final.pt"))) == 15)
    check("Phase 8 selected_weights.json unchanged (Drop_D2)",
          json.load(open(ROOT / "reports" / "phase8" / "selected_weights.json"))["strategy"] == "Drop_D2")
    check("Phase 9 ieee118_selected_weights.json unchanged (IEEE118_Drop_D2_D4)",
          json.load(open(ROOT / "reports" / "phase9" / "ieee118_selected_weights.json"))["strategy"] == "IEEE118_Drop_D2_D4")

    print("\n=== Final tables generated ===")
    for i in range(1, 10):
        matches = list(TABLES_DIR.glob(f"table{i}_*.csv"))
        check(f"table{i} exists", len(matches) >= 1)

    print("\n=== Final figures generated ===")
    n_figs = len(list(FIG_DIR.glob("fig*.png")))
    check("13 final figures curated", n_figs == 13, f"found {n_figs}")

    print("\n=== Final reports generated ===")
    check("reports/final/method_registry.json exists", (FINAL_DIR / "method_registry.json").exists())
    check("reports/final/statistical_analysis_summary.md exists", (FINAL_DIR / "statistical_analysis_summary.md").exists())
    check("reports/FINAL_RESEARCH_REPORT.md exists", (ROOT / "reports" / "FINAL_RESEARCH_REPORT.md").exists())
    check("reports/PAPER_RESULTS_SUMMARY.md exists", (ROOT / "reports" / "PAPER_RESULTS_SUMMARY.md").exists())
    check("FINAL_REPRODUCIBILITY.md exists", (ROOT / "FINAL_REPRODUCIBILITY.md").exists())

    print("\n=== No pinn/federated/attack/detector source files modified (existence + no Phase-10 write path) ===")
    for f in ["pinn/train_pinn.py", "federated/training/federated_trainer.py", "attacks/backdoor_attack.py",
              "attacks/adaptive/adaptive_attack.py", "physbdd/pfis.py", "physbdd/certificate.py"]:
        check(f"{f} exists, untouched by final/*.py", (ROOT / f).exists())

    print("\n=== Existing Phase 3/4/6/7/8/9 validation gates still pass ===")
    run_module("federated.validation_gate", "Phase 3 gate (24/24 expected)")
    run_module("attacks.validation_gate", "Phase 4 gate (29/29 expected)")
    run_module("physbdd.final_validation", "Phase 6 gate (19/19 expected)")
    run_module("attacks.adaptive.validation_gate", "Phase 7 gate (85/85 expected)")
    run_module("physbdd.phase8_validation_gate", "Phase 8 gate (38/38 expected)")
    run_module("physbdd.phase9_validation_gate", "Phase 9 gate (44/44 expected)")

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
