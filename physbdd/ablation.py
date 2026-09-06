"""
Phase 6.2 — Ablation Study: PFIS with each of D1-D4 removed in turn.

Reuses PFIS's already-computed per-sample normalized component scores
(`{grid}_pfis_scores.csv`: D1_norm..D4_norm) and Phase 5.8's
`evaluate_detector` -- no retraining, no new detector computation.
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.final_evaluation import evaluate_detector  # noqa: E402
from physbdd.pfis import WEIGHTS  # noqa: E402

PHASE4_DIR = ROOT / "reports" / "phase4"
PHASE5_DIR = ROOT / "reports" / "phase5"
REPORTS_DIR = ROOT / "reports" / "phase6"
FIG_DIR = ROOT / "visualizations" / "physbdd"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]
COMPONENTS = ["D1", "D2", "D3", "D4"]


def run_grid(grid: str) -> dict:
    df = pd.read_csv(PHASE5_DIR / f"{grid}_pfis_scores.csv")
    poison = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
    labels = poison["test_trigger_mask"].astype(int)

    variants = {"Full_PFIS": WEIGHTS}
    for drop in COMPONENTS:
        w = {k: v for k, v in WEIGHTS.items() if k != drop}
        total = sum(w.values())
        variants[f"Without_{drop}"] = {k: v / total for k, v in w.items()}

    results = {}
    for name, weights in variants.items():
        score = sum(weights.get(c, 0) * df[f"{c}_norm"] for c in COMPONENTS)
        res = evaluate_detector(score.to_numpy(), labels, name, grid)
        results[name] = {k: v for k, v in res.items() if k not in ("roc_curve", "pr_curve")}

    with open(REPORTS_DIR / f"{grid}_ablation.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"[{grid}] " + "  ".join(f"{n}: AUC={r['roc_auc']:.3f} F1={r['f1']:.3f}" for n, r in results.items()))
    return results


if __name__ == "__main__":
    all_results = {g: run_grid(g) for g in GRIDS}
    rows = []
    for g, variants in all_results.items():
        for name, r in variants.items():
            rows.append({"grid": g, "variant": name, "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"],
                         "f1": r["f1"], "precision": r["precision"], "recall": r["recall"],
                         "false_positive_rate": r["false_positive_rate"]})
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "ablation_summary.csv", index=False)
