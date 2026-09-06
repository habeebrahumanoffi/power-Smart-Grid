"""
Phase 5.2 — D1: Physics Residual Detector.

Ground-truth-free model-side BDD (Ch. 8.3/8.8, 9.1 of the handbook):
s(oc) = ||r_P||^2 + ||r_Q||^2, threshold calibrated from the CLEAN model's
own residual null distribution (no attack knowledge used to set tau).

Reuses the per-sample physics residual already computed by
pinn/evaluate.py:physics_residual_stats during Phase 3/4 (stored in
reports/federated/*_federated_predictions.npz and
reports/phase4/*_poisoned_predictions.npz) -- does not recompute it.
`test_trigger_mask` is loaded here ONLY for evaluation scoring, never fed
into the detector's flag() decision.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FEDERATED_DIR = ROOT / "reports" / "federated"
PHASE4_DIR = ROOT / "reports" / "phase4"
REPORTS_DIR = ROOT / "reports" / "phase5"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]
ALPHA = 0.05  # false-positive budget for the clean-null quantile threshold


def calibrate_threshold(clean_residual: np.ndarray, alpha: float = ALPHA) -> float:
    """tau = Quantile_(1-alpha) of clean-model residual -- the ONLY thing the
    threshold is calibrated from (Ch. 8.8), no poisoned-model knowledge."""
    return float(np.quantile(clean_residual, 1 - alpha))


def run_grid(grid: str) -> dict:
    clean = np.load(FEDERATED_DIR / f"{grid}_federated_predictions.npz")
    poison = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")

    clean_res = clean["physics_residual_per_sample"]
    poison_res = poison["physics_residual_per_sample"]
    trigger_mask = poison["test_trigger_mask"]  # evaluation-only

    tau = calibrate_threshold(clean_res)

    clean_flag = clean_res > tau
    poison_flag = poison_res > tau

    df = pd.DataFrame({
        "sample_id": np.arange(len(clean_res)),
        "residual_clean_model": clean_res, "residual_poisoned_model": poison_res,
        "flagged_clean_model": clean_flag, "flagged_poisoned_model": poison_flag,
        "triggered": trigger_mask,
    })
    df.to_csv(REPORTS_DIR / f"{grid}_d1_scores.csv", index=False)

    # detector self-check: false-positive rate on the clean model must sit
    # near alpha by construction (sanity, not a discovery)
    fp_rate_on_clean_model = float(clean_flag.mean())
    # does D1 flag the poisoned model's TRIGGERED samples more than the
    # honest model's own triggered-region samples? (evaluation-only, uses mask)
    tpr_triggered = float(poison_flag[trigger_mask].mean()) if trigger_mask.any() else float("nan")
    fpr_poisoned_clean_subset = float(poison_flag[~trigger_mask].mean()) if (~trigger_mask).any() else float("nan")
    overall_lift = float(poison_res.mean() - clean_res.mean())

    summary = {
        "grid": grid, "alpha": ALPHA, "tau": tau,
        "fp_rate_on_clean_model": fp_rate_on_clean_model,
        "tpr_on_triggered_poisoned_samples": tpr_triggered,
        "fpr_on_clean_subset_poisoned_model": fpr_poisoned_clean_subset,
        "overall_poisoned_vs_clean_residual_lift": overall_lift,
        "n_triggered": int(trigger_mask.sum()), "n_test": len(clean_res),
    }
    with open(REPORTS_DIR / f"{grid}_d1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{grid}] D1: tau={tau:.6f} fp_rate(clean)={fp_rate_on_clean_model:.3f} "
          f"TPR(triggered,poisoned)={tpr_triggered:.3f} FPR(clean-subset,poisoned)={fpr_poisoned_clean_subset:.3f} "
          f"residual_lift={overall_lift:+.5f}")
    return summary


if __name__ == "__main__":
    all_summaries = {g: run_grid(g) for g in GRIDS}
    with open(REPORTS_DIR / "d1_all_grids_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
