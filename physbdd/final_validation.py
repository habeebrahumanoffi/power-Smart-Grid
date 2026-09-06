"""Phase 6.5 — Final Validation: every phase, report, graph, metric."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPORTS_DIR = ROOT / "reports"
GRIDS = ["ieee14", "ieee39", "ieee118"]

checks = []


def check(name: str, condition: bool, detail: str = ""):
    checks.append({"check": name, "passed": bool(condition), "detail": detail})
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def exists_all(paths, label):
    missing = [str(p) for p in paths if not p.exists()]
    check(label, len(missing) == 0, f"missing: {missing}" if missing else f"{len(paths)} files OK")


def run_gate(module: str, label: str):
    result = subprocess.run([sys.executable, "-m", module], cwd=ROOT, capture_output=True, text=True)
    check(label, result.returncode == 0, "exit code " + str(result.returncode))


def main():
    print("=== Phase reports present ===")
    exists_all([REPORTS_DIR / "phase1" / "PHASE1_CONCLUSION.md",
                REPORTS_DIR / "phase2" / "powerflow_validation.json",
                REPORTS_DIR / "phase3" / "PHASE3_REPORT.md",
                REPORTS_DIR / "phase4" / "PHASE4_REPORT.md"], "Phase 1-4 reports")
    exists_all([REPORTS_DIR / "phase5" / f for f in
                ["BDD_Report.md", "D1_Report.md", "D2_Report.md", "D3_Report.md",
                 "D4_Report.md", "PFIS_Report.md", "Certificate_Report.md", "Evaluation_Report.md"]],
               "Phase 5 reports (5.1-5.8)")
    exists_all([REPORTS_DIR / "phase6" / f for f in
                ["FP_Report.md", "Ablation_Report.md", "Runtime_Report.md", "Paper_Figures_Index.md"]],
               "Phase 6 reports (6.1-6.4)")

    print("\n=== Per-grid Phase 5/6 artifacts ===")
    for g in GRIDS:
        exists_all([REPORTS_DIR / "phase5" / f"{g}_{suf}" for suf in
                    ["d1_scores.csv", "d2_scores.csv", "d3_bus_violation.csv", "d4_scan.csv",
                     "pfis_scores.csv", "certificate.json", "evaluation.json"]],
                   f"{g}: Phase 5 per-grid files")
        exists_all([REPORTS_DIR / "phase6" / f"{g}_{suf}" for suf in
                    ["n1_contingencies.csv", "fp_audit.json", "ablation.json", "runtime.json"]],
                   f"{g}: Phase 6 per-grid files")

    print("\n=== Figures ===")
    n_physbdd = len(list((ROOT / "visualizations" / "physbdd").glob("*.png")))
    check("visualizations/physbdd figure count", n_physbdd >= 40, f"{n_physbdd} PNGs")
    n_paper = len(list((ROOT / "visualizations" / "paper_figures").glob("*.png")))
    check("visualizations/paper_figures figure count", n_paper >= 10, f"{n_paper} PNGs")

    print("\n=== Validation gates re-run (Phase 3 / Phase 4) ===")
    run_gate("federated.validation_gate", "Phase 3 gate (24/24 expected)")
    run_gate("attacks.validation_gate", "Phase 4 gate (29/29 expected)")

    print("\n=== Metric cross-consistency spot checks ===")
    for g in GRIDS:
        with open(REPORTS_DIR / "phase5" / f"{g}_certificate.json") as f:
            cert = json.load(f)
        with open(REPORTS_DIR / "phase5" / f"{g}_pfis_summary.json") as f:
            pfis = json.load(f)
        check(f"{g}: certificate tau matches PFIS summary tau", cert["tau_pfis"] == pfis["tau_pfis"])
        with open(REPORTS_DIR / "phase5" / f"{g}_d1_summary.json") as f:
            d1 = json.load(f)
        check(f"{g}: certificate D1 evidence matches D1 report",
              cert["evidence"]["D1_fp_rate_on_clean_model"] == d1["fp_rate_on_clean_model"])

    n_pass = sum(c["passed"] for c in checks)
    n_total = len(checks)
    with open(ROOT / "docs" / "PROJECT_VALIDATION.md", "w", encoding="utf-8") as f:
        f.write(f"# Project Validation — {n_pass}/{n_total} checks passed\n\n")
        f.write("| Check | Status | Detail |\n|---|---|---|\n")
        for c in checks:
            f.write(f"| {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {c['detail']} |\n")
    print(f"\n{'='*60}\n{'ALL PASSED' if n_pass==n_total else 'SOME FAILED'} ({n_pass}/{n_total})\n{'='*60}")
    return n_pass == n_total


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
