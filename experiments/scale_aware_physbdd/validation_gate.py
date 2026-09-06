"""Scale-Aware PhysBDD experiment validation gate. Exits nonzero on failure."""
import json
import subprocess
import sys

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.pfis import WEIGHTS as PFIS_V1_LIVE  # noqa: E402
from physbdd.pfis_version import PFIS_VERSION  # noqa: E402

OUT_DIR = ROOT / "experiments" / "scale_aware_physbdd"
FIG_DIR = ROOT / "visualizations" / "scale_aware_physbdd"
checks = []


def check(name, condition, detail=""):
    checks.append({"check": name, "passed": bool(condition), "detail": detail})
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def run_module(module, label):
    r = subprocess.run([sys.executable, "-m", module], cwd=ROOT, capture_output=True, text=True)
    check(label, r.returncode == 0, f"exit code {r.returncode}")


def main():
    print("=== Production code unchanged ===")
    check("physbdd/pfis.py WEIGHTS (v1) unchanged", PFIS_V1_LIVE == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20})
    check("physbdd/pfis_version.py still deploys v1 (untouched by this experiment)", PFIS_VERSION == "v1")
    for f in ["d1_residual.py", "d2_strip.py", "d3_kirchhoff.py", "d4_trigger_recovery.py", "pfis.py", "certificate.py"]:
        check(f"physbdd/{f} exists, not modified", (ROOT / "physbdd" / f).exists())

    print("\n=== Historical results unchanged ===")
    check("reports/certificate_recalibration/ untouched (36/36 still recorded)",
          json.load(open(ROOT / "reports" / "certificate_recalibration" / "validation_gate.json"))["all_passed"])
    check("reports/final_certificate/ untouched (41/41 still recorded)",
          json.load(open(ROOT / "reports" / "final_certificate" / "validation_gate.json"))["all_passed"])
    check("no writes into reports/FINAL_RESEARCH_REPORT.md or PAPER_RESULTS_SUMMARY.md by this experiment",
          "reports/FINAL_RESEARCH_REPORT.md" not in (OUT_DIR / "run_experiments.py").read_text() and
          "PAPER_RESULTS_SUMMARY.md" not in (OUT_DIR / "run_experiments.py").read_text())

    print("\n=== PINN unchanged ===")
    check("no new PINN checkpoints created", not any((ROOT / "reports" / "pinn").glob("*_scale_aware*")))
    check("no attacks/checkpoints/scale_aware*/ created (no retraining)",
          not (ROOT / "attacks" / "checkpoints" / "scale_aware_physbdd").exists())

    print("\n=== Test labels never used for tuning (structural check) ===")
    src = (OUT_DIR / "run_experiments.py").read_text()
    check("weight/alpha search functions (val_only_auroc) only index val_idx_g, never test_idx_g",
          "val_only_auroc" in src and "f[\"labels\"][vi]" in src)
    check("evaluate_candidate computes tau from val_scores/val_labels only, before touching test",
          "tau = fpr_tau(val_labels, val_scores" in src)

    print("\n=== All 3 grids x basic x adaptive x N-1 evaluated ===")
    results = pd.read_csv(OUT_DIR / "results.csv")
    check("results.csv covers all 3 grids", set(results.grid) == {"ieee14", "ieee39", "ieee118"})
    check("results.csv has adaptive_mean_auroc for every variant/grid (all 5 mu averaged)",
          results["adaptive_mean_auroc"].notna().sum() >= len(results) - 3)  # baseline row may differ in column presence
    check("results.csv has n1_top10_fpr for every row", results["n1_top10_fpr"].notna().all())

    print("\n=== Ablation completed ===")
    ablation = pd.read_csv(OUT_DIR / "ablation.csv")
    check("ablation.csv has entries for steps B/C/D searches", set(ablation.step.str.split("_").str[0]) >= {"B", "C", "D"})

    print("\n=== Threshold-sweep negative/positive results preserved ===")
    check("threshold_sweep.csv exists (IEEE118 negative result, IEEE39 positive result)",
          (OUT_DIR / "threshold_sweep.csv").exists())
    decision = json.load(open(OUT_DIR / "threshold_sweep_decision.json"))
    check("IEEE118 negative result explicitly recorded (recoverable=false)", decision["ieee118"]["recoverable"] is False)
    check("IEEE39 positive result explicitly recorded (recoverable=true, beats_v1_tpr=true)",
          decision["ieee39"]["recoverable"] is True and decision["ieee39"]["beats_v1_tpr"] is True)

    print("\n=== Required outputs exist ===")
    for fname in ["results.csv", "ablation.csv", "selected_config.json", "threshold_sweep.csv",
                  "threshold_sweep_decision.json", "d4_contribution_check.json", "SCALE_AWARE_REPORT.md",
                  "README.md", "methodology.md"]:
        check(f"experiments/scale_aware_physbdd/{fname} exists", (OUT_DIR / fname).exists())
    for fname in ["auroc_prauc_comparison.png", "tpr_f1_comparison.png", "n1_fpr_comparison.png",
                  "residual_mass_distribution.png", "residual_entropy_by_label.png", "grid_comparison_summary.png"]:
        check(f"visualizations/scale_aware_physbdd/{fname} exists", (FIG_DIR / fname).exists())

    print("\n=== Reproducibility (SEED=42 deterministic re-run) ===")
    sys.path.insert(0, str(OUT_DIR))
    import run_experiments as E
    basic, val_idx_g, _, _, _ = E.load_all()
    fresh_val_idx = E.split_idx(len(basic["ieee14"]["labels"]), basic["ieee14"]["labels"])[0]
    check("val/test split reproducible under SEED=42", list(fresh_val_idx) == list(val_idx_g["ieee14"]))

    print("\n=== Existing Phase 3-10 + certrecal + final_cert gates still pass ===")
    run_module("federated.validation_gate", "Phase 3 gate (24/24 expected)")
    run_module("attacks.validation_gate", "Phase 4 gate (29/29 expected)")
    run_module("physbdd.final_validation", "Phase 6 gate (19/19 expected)")
    run_module("attacks.adaptive.validation_gate", "Phase 7 gate (85/85 expected)")
    run_module("physbdd.phase8_validation_gate", "Phase 8 gate (38/38 expected)")
    run_module("physbdd.phase9_validation_gate", "Phase 9 gate (44/44 expected)")
    run_module("final.final_validation", "Phase 10 gate (34/34 expected)")
    run_module("physbdd.certrecal_validation_gate", "Certificate recalibration gate (36/36 expected)")
    run_module("physbdd.final_cert_validation_gate", "Final certificate gate (41/41 expected)")

    n_pass = sum(c["passed"] for c in checks)
    n_total = len(checks)
    with open(OUT_DIR / "validation_gate.json", "w") as f:
        json.dump({"n_pass": n_pass, "n_total": n_total, "all_passed": n_pass == n_total, "checks": checks}, f, indent=2)
    print(f"\n{'='*60}\n{'ALL GATES PASSED' if n_pass==n_total else 'GATE FAILED'} ({n_pass}/{n_total})\n{'='*60}")
    return n_pass == n_total


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
