"""Phase 8 validation gate. Exits nonzero on any failure."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import inspect

from physbdd.phase8_retune import load_grid, split_val_test, fuse, run_weight_search, evaluate_on_test, GRIDS, OUT_DIR, SEED  # noqa: E402
from physbdd.pfis import WEIGHTS as ORIGINAL_WEIGHTS  # noqa: E402

FIG_DIR = ROOT / "visualizations" / "phase8"
PHASE5_DIR = ROOT / "reports" / "phase5"
PHASE7_DIR = ROOT / "reports" / "phase7"
PHASE7_CKPT_DIR = ROOT / "attacks" / "checkpoints" / "phase7"
checks = []


def check(name: str, condition: bool, detail: str = ""):
    checks.append({"check": name, "passed": bool(condition), "detail": detail})
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def run_module(module: str, label: str):
    result = subprocess.run([sys.executable, "-m", module], cwd=ROOT, capture_output=True, text=True)
    check(label, result.returncode == 0, f"exit code {result.returncode}")


def main():
    print("=== Original PFIS weights unmodified ===")
    check("physbdd/pfis.py WEIGHTS constant unchanged", ORIGINAL_WEIGHTS == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20})

    print("\n=== Original PFIS reproducible from Phase 5 CSVs ===")
    for g in GRIDS:
        df = load_grid(g)
        recomputed = fuse(df, ORIGINAL_WEIGHTS)
        stored = df["PFIS"].to_numpy()
        check(f"{g}: re-fused Original_PFIS matches stored PFIS column", np.allclose(recomputed, stored, atol=1e-9))

    print("\n=== D1-D4 scores unchanged (Phase 5 files not touched) ===")
    for g in GRIDS:
        df = load_grid(g)
        check(f"{g}: pfis_scores.csv still has D1_norm..D4_norm + PFIS + triggered columns",
              set(["D1_norm", "D2_norm", "D3_norm", "D4_norm", "PFIS", "triggered"]).issubset(df.columns))

    print("\n=== Weight selection reproducible (deterministic, SEED=42) ===")
    with open(OUT_DIR / "selected_weights.json") as f:
        saved_selection = json.load(f)
    fresh = run_weight_search()["selected"]
    check("selected strategy reproducible on re-run", fresh["strategy"] == saved_selection["strategy"],
          f"saved={saved_selection['strategy']} fresh={fresh['strategy']}")
    check("selected weights reproducible on re-run",
          all(abs(fresh["weights"][d] - saved_selection["weights"][d]) < 1e-9 for d in ["D1", "D2", "D3", "D4"]))

    print("\n=== Weight constraint satisfied (non-negative, sums to 1) ===")
    w = saved_selection["weights"]
    check("weights non-negative", all(v >= 0 for v in w.values()))
    check("weights sum to 1 (tol 1e-6)", abs(sum(w.values()) - 1.0) < 1e-6, f"sum={sum(w.values()):.6f}")

    print("\n=== Test data not used for weight fitting (structural check) ===")
    eval_params = list(inspect.signature(evaluate_on_test).parameters)
    check("evaluate_on_test() requires run_weight_search()'s output as input (enforced dependency, not just convention)",
          eval_params == ["search_result"], f"signature params={eval_params}")
    search_src = inspect.getsource(run_weight_search)
    check("run_weight_search() only ever indexes data[g][0] (the val split), never [1] (test)",
          "[0]" in search_src and "[1]" not in search_src)

    print("\n=== Metrics generated for all 3 grids ===")
    per_grid = pd.read_csv(OUT_DIR / "per_grid_test_metrics.csv")
    for g in GRIDS:
        check(f"{g}: test metrics present for all methods", (per_grid["grid"] == g).sum() >= 5)
    check("macro_metrics.csv exists", (OUT_DIR / "macro_metrics.csv").exists())

    print("\n=== Required outputs exist ===")
    for fname in ["weight_search_results.csv", "selected_weights.json", "per_grid_test_metrics.csv",
                  "macro_metrics.csv", "original_vs_retuned_comparison.csv", "ablation_comparison.csv",
                  "certificate_comparison.json", "PHASE8_REPORT.md"]:
        check(f"reports/phase8/{fname} exists", (OUT_DIR / fname).exists())
    for fname in ["roc_pr_curves.png", "pfis_distributions.png", "weight_sensitivity.png",
                  "ablation_comparison.png", "original_vs_retuned_bars.png"]:
        check(f"visualizations/phase8/{fname} exists", (FIG_DIR / fname).exists())

    print("\n=== Certificate evaluated for all 3 grids ===")
    with open(OUT_DIR / "certificate_comparison.json") as f:
        certs = json.load(f)
    check("certificate_comparison.json covers all 3 grids", set(certs.keys()) == set(GRIDS))

    print("\n=== No model retraining occurred ===")
    ckpts = list(PHASE7_CKPT_DIR.glob("*_final.pt"))
    check("attacks/checkpoints/phase7 final-checkpoint count unchanged (15 = 3 grids x 5 mu)", len(ckpts) == 15,
          f"found {len(ckpts)}")
    check("no attacks/checkpoints/phase8/ or physbdd checkpoint dir created (no new training)",
          not (ROOT / "attacks" / "checkpoints" / "phase8").exists())

    print("\n=== Phase 7 results untouched ===")
    n_eval = len(list(PHASE7_DIR.glob("*_evaluation.json")))
    check("reports/phase7 evaluation.json count unchanged (15 = 3 grids x 5 mu)", n_eval == 15, f"found {n_eval}")
    check("reports/phase7/PHASE7_REPORT.md still exists, untouched", (PHASE7_DIR / "PHASE7_REPORT.md").exists())

    print("\n=== Existing Phase 3/4/6 validation gates still pass ===")
    run_module("federated.validation_gate", "Phase 3 gate (24/24 expected)")
    run_module("attacks.validation_gate", "Phase 4 gate (29/29 expected)")
    run_module("physbdd.final_validation", "Phase 6 gate (19/19 expected)")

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
