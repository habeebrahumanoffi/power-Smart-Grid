"""
Single reproducibility entry point for Phase-B Core + the adversarial-scar audit.

Chains the five steps that previously had to be run manually, in order, each
depending on the previous one's output:

  1. validate   -- config/dataset sanity check, no training
  2. run-all    -- the 12-configuration attack-timing matrix (resumable;
                   skips any run already marked status=="success")
  3. summarize  -- builds run_results.csv / round_metrics.csv / detector_metrics.csv
                   / trigger_target_analysis.csv / figures / PHASE_B_CORE_REPORT.md
  4. gate       -- the content-inspecting validation gate (68/68 expected)
  5. scar-audit -- the paired, confound-controlled statistical re-analysis
                   (reads only the predictions.npz files step 2 already wrote;
                   no new training)

Each step is a separate, pre-existing script -- this file does not reimplement
any of them, it only sequences them and stops on the first failure so a
reader always knows exactly which step (and which command) to inspect or
re-run by hand. Safe to re-run end to end: every step it calls is already
independently idempotent/resumable.

Usage:
    python experiments/phase_b_core/reproduce_all.py
    python experiments/phase_b_core/reproduce_all.py --skip-training   # steps 3-5 only,
        assuming step 2 already succeeded (e.g. to only regenerate reports/stats)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PY = sys.executable

STEPS = [
    ("validate",   [PY, "experiments/phase_b_core/run_late_attack.py", "validate"]),
    ("run-all",    [PY, "experiments/phase_b_core/run_late_attack.py", "run-all"]),
    ("summarize",  [PY, "experiments/phase_b_core/summarize_results.py"]),
    ("gate",       [PY, "experiments/phase_b_core/validation_gate.py"]),
    ("scar-audit", [PY, "experiments/phase_b_core/scar_audit_analysis.py"]),
]


def run_step(name: str, cmd: list[str]) -> float:
    print(f"\n{'=' * 70}\n[reproduce_all] STEP: {name}\n{'  '.join(cmd)}\n{'=' * 70}")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=ROOT)
    dt = time.time() - t0
    if result.returncode != 0:
        print(f"\n[reproduce_all] STEP '{name}' FAILED (exit {result.returncode}) "
              f"after {dt:.1f}s. Stopping -- fix this step and re-run "
              f"reproduce_all.py (earlier successful steps are safely skipped "
              f"on re-run where the underlying script supports it).")
        sys.exit(result.returncode)
    print(f"[reproduce_all] STEP '{name}' OK ({dt:.1f}s)")
    return dt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-training", action="store_true",
                     help="Skip steps 1-2 (validate, run-all); start from summarize. "
                          "Use only if the 12-run matrix already succeeded.")
    args = ap.parse_args()

    steps = STEPS[2:] if args.skip_training else STEPS
    t0 = time.time()
    for name, cmd in steps:
        run_step(name, cmd)
    total = time.time() - t0
    print(f"\n{'=' * 70}\n[reproduce_all] ALL STEPS COMPLETE in {total:.1f}s "
          f"({total / 3600:.2f} CPU-hours)\n{'=' * 70}")
    print("Outputs: reports/phase_b_core/PHASE_B_CORE_REPORT.md, "
          "reports/phase_b_core/scar_audit_trace.txt, "
          "reports/phase_b_core/AUTHORITATIVE_RESULTS_TABLES.md (verify manually "
          "against the regenerated CSVs if re-running after a code change).")


if __name__ == "__main__":
    main()
