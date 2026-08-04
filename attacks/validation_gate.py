"""Phase 4 validation gate: checks every item on the completion checklist
against real artifacts before Phase 5 (PhysBDD) may begin."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PHASE4_DIR = ROOT / "reports" / "phase4"
POISON_CKPT_DIR = ROOT / "attacks" / "checkpoints"
GRIDS = ["ieee14", "ieee39", "ieee118"]

checks = []


def check(name: str, condition: bool, detail: str = ""):
    checks.append({"check": name, "passed": bool(condition), "detail": detail})
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def run_gate():
    print("=== Poisoned global model created ===")
    for grid in GRIDS:
        path = POISON_CKPT_DIR / f"{grid}_poisoned_global_final.pt"
        check(f"{grid}: poisoned_global_model saved", path.exists(), str(path.name))

    print("\n=== Global accuracy / prediction error changed under attack ===")
    for grid in GRIDS:
        path = PHASE4_DIR / f"{grid}_before_after_summary.json"
        if not path.exists():
            check(f"{grid}: before_after_summary exists", False)
            continue
        with open(path) as f:
            s = json.load(f)
        d = s["deltas"]
        lift = s["after"]["attack_success_rate_lift"]
        # a real backdoor need not tank clean accuracy (that's the stealth
        # point) -- what must hold is that the attack has SOME measurable
        # footprint: either overall R2 moved, physics residual moved, or the
        # attack success rate rose meaningfully ABOVE the honest baseline
        # (raw ASR alone is not enough -- a target bus that's already near
        # "safe" under honest predictions gives a high raw ASR for free;
        # see attacks/attack_config.py's TRIGGER_SPECS comment).
        moved = (abs(d["R2_drop_overall"]) > 1e-4 or
                 abs(d["physics_residual_increase_overall"]) > 1e-6 or
                 lift > 0.05)
        check(f"{grid}: attack has a measurable footprint", moved,
              f"R2_drop={d['R2_drop_overall']:.5f}, "
              f"phys_residual_increase={d['physics_residual_increase_overall']:.5f}, "
              f"ASR_lift={lift:+.3f}")
        check(f"{grid}: attack success rate lift over honest baseline is meaningful",
              lift > 0.05,
              f"ASR={s['after']['attack_success_rate_test']:.3f} vs baseline="
              f"{s['after']['baseline_attack_success_rate_test']:.3f} (lift={lift:+.3f}) "
              f"over {s['n_triggered']} triggered samples")

    print("\n=== Physics residual measured (before and after, not judged) ===")
    for grid in GRIDS:
        b_path = PHASE4_DIR / f"{grid}_physics_residual_before.csv"
        a_path = PHASE4_DIR / f"{grid}_physics_residual_after.csv"
        check(f"{grid}: physics_residual_before.csv exists", b_path.exists())
        check(f"{grid}: physics_residual_after.csv exists", a_path.exists())

    print("\n=== Weight difference exported ===")
    for grid in GRIDS:
        path = PHASE4_DIR / f"{grid}_weight_difference.csv"
        check(f"{grid}: weight_difference.csv exists", path.exists())

    print("\n=== Metrics exported ===")
    for grid in GRIDS:
        for fname in [f"{grid}_attack_metrics.json", f"{grid}_client_log.csv",
                      f"{grid}_attack_success_rate.csv"]:
            check(f"{grid}: {fname} exists", (PHASE4_DIR / fname).exists())

    print("\n=== Graphs generated ===")
    n = len(list((ROOT / "visualizations" / "attack").glob("*.png")))
    check("visualizations/attack: figures present (>=7 per grid)", n >= 21, f"{n} PNG files")

    print("\n=== Ready for PhysBDD (Phase 5) ===")
    all_have_poisoned = all((POISON_CKPT_DIR / f"{g}_poisoned_global_final.pt").exists() for g in GRIDS)
    all_have_residuals = all((PHASE4_DIR / f"{g}_physics_residual_after.csv").exists() for g in GRIDS)
    check("Poisoned models + physics residuals available for all 3 grids",
          all_have_poisoned and all_have_residuals)

    n_pass = sum(c["passed"] for c in checks)
    n_total = len(checks)
    all_passed = n_pass == n_total
    with open(PHASE4_DIR / "validation_gate.json", "w") as f:
        json.dump({"n_pass": n_pass, "n_total": n_total, "all_passed": all_passed, "checks": checks}, f, indent=2)

    print(f"\n{'='*60}")
    print(f"{'ALL GATES PASSED' if all_passed else 'GATE FAILED'} ({n_pass}/{n_total})")
    print(f"{'='*60}")
    return all_passed


if __name__ == "__main__":
    ok = run_gate()
    sys.exit(0 if ok else 1)
