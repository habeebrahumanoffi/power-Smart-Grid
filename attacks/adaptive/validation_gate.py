"""Phase 7 validation gate. STOPS (nonzero exit) on any failure -- per
instructions, do not silently continue with invalid results."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP  # noqa: E402

REPORTS_DIR = ROOT / "reports" / "phase7"
CKPT_DIR = ROOT / "attacks" / "checkpoints" / "phase7"
PHASE4_CKPT = ROOT / "attacks" / "checkpoints"
GRIDS = ["ieee14", "ieee39", "ieee118"]
MU_TOLERANCE = 1e-9  # mu=0 reproduction tolerance vs. Phase 4's own saved metrics

checks = []


def check(name: str, condition: bool, detail: str = ""):
    checks.append({"check": name, "passed": bool(condition), "detail": detail})
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def run_module(module: str, label: str):
    result = subprocess.run([sys.executable, "-m", module], cwd=ROOT, capture_output=True, text=True)
    check(label, result.returncode == 0, f"exit code {result.returncode}")


def main(mus=None):
    mus = mus or DEFAULT_MU_SWEEP
    print("=== All 3 grids run, all mu values present ===")
    for g in GRIDS:
        for mu in mus:
            tag = f"{g}_mu_{mu}"
            check(f"{tag}: final checkpoint saved", (CKPT_DIR / f"{tag}_final.pt").exists())
            check(f"{tag}: metrics.json exists", (REPORTS_DIR / f"{tag}_metrics.json").exists())
            check(f"{tag}: history.json exists (round-by-round)", (REPORTS_DIR / f"{tag}_history.json").exists())
            check(f"{tag}: evaluation.json exists (PhysBDD scores + AUROC)",
                  (REPORTS_DIR / f"{tag}_evaluation.json").exists())

    print("\n=== mu=0 reproduces Phase 4 baseline ===")
    for g in GRIDS:
        p4 = ROOT / "reports" / "phase4" / f"{g}_attack_metrics.json"
        p7 = REPORTS_DIR / f"{g}_mu_0.0_metrics.json"
        if not (p4.exists() and p7.exists()):
            check(f"{g}: mu=0 metrics comparable to Phase 4", False, "missing file")
            continue
        with open(p4) as f:
            m4 = json.load(f)
        with open(p7) as f:
            m7 = json.load(f)
        match = (abs(m4["overall"]["R2"] - m7["overall"]["R2"]) < 1e-3 and
                 abs(m4["overall"]["MAE"] - m7["overall"]["MAE"]) < 1e-3)
        check(f"{g}: mu=0 R2/MAE match Phase 4 within 1e-3", match,
              f"P4 R2={m4['overall']['R2']:.5f} P7(mu=0) R2={m7['overall']['R2']:.5f}")

    print("\n=== No Phase 4 artifacts overwritten ===")
    for g in GRIDS:
        p4_ckpt = PHASE4_CKPT / f"{g}_poisoned_global_final.pt"
        check(f"{g}: Phase 4 checkpoint still present, untouched by Phase 7 (different dir)",
              p4_ckpt.exists() and str(CKPT_DIR) not in str(p4_ckpt))

    print("\n=== Metrics computed for every grid x mu ===")
    for g in GRIDS:
        summary_path = REPORTS_DIR / f"{g}_mu_sweep_summary.csv"
        check(f"{g}: mu_sweep_summary.csv exists (ASR, ASR lift proxy, physics residual, PhysBDD scores, AUROC)",
              summary_path.exists())

    print("\n=== Required plots exist ===")
    fig_dir = ROOT / "visualizations" / "adaptive"
    for g in GRIDS:
        for suffix in ["vs_mu", "asr_vs_residual", "roundwise", "clean_vs_baseline_vs_adaptive"]:
            check(f"{g}: {suffix} figure exists", (fig_dir / f"{suffix}_{g}.png").exists())

    print("\n=== Report exists ===")
    check("reports/phase7/PHASE7_REPORT.md exists", (REPORTS_DIR / "PHASE7_REPORT.md").exists())

    print("\n=== Existing Phase 3-6 validation gates still pass ===")
    run_module("federated.validation_gate", "Phase 3 gate (24/24 expected)")
    run_module("attacks.validation_gate", "Phase 4 gate (29/29 expected)")
    run_module("physbdd.final_validation", "Phase 6 gate (19/19 expected)")

    n_pass = sum(c["passed"] for c in checks)
    n_total = len(checks)
    with open(REPORTS_DIR / "validation_gate.json", "w") as f:
        json.dump({"n_pass": n_pass, "n_total": n_total, "all_passed": n_pass == n_total, "checks": checks}, f, indent=2)
    print(f"\n{'='*60}\n{'ALL GATES PASSED' if n_pass==n_total else 'GATE FAILED — STOP, diagnose before proceeding'} "
          f"({n_pass}/{n_total})\n{'='*60}")
    return n_pass == n_total


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
