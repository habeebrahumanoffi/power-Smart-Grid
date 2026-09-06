"""
Phase 5.8 — Evaluation: Classical BDD vs. PhysBDD.

Classical BDD (Phase 5.1) audits raw measurements against a trusted model --
it structurally cannot be pointed at "is this model backdoored" (it never
reads model weights/output). For an apples-to-apples comparison on the
actual task (detect triggered samples), this module applies the SAME
chi-square statistic classical BDD uses, but to the model's own predicted
state as if it were a candidate estimate (`classical_chi2_on_model_output`)
-- this isolates what changes between "audit data" and "audit model" when
the underlying math is otherwise identical (Ch. 2 of the handbook's
positioning), and is compared against PFIS (PhysBDD's fused score) on
identical ROC/PR/confusion-matrix/detection-delay metrics.

This is the only phase where `test_trigger_mask` is used as ground truth
directly to SCORE detectors -- by design (Phase 5.8's whole job is grading).
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from scipy import stats as sstats
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.physics_loss import power_flow_pq  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
FEDERATED_DIR = ROOT / "reports" / "federated"
PHASE4_DIR = ROOT / "reports" / "phase4"
REPORTS_DIR = ROOT / "reports" / "phase5"
FIG_DIR = ROOT / "visualizations" / "physbdd"
GRIDS = ["ieee14", "ieee39", "ieee118"]

SIGMA_P, SIGMA_Q, SIGMA_V = 0.01, 0.01, 0.002


def classical_chi2_on_model_output(grid: str) -> np.ndarray:
    """Same chi-square statistic as Phase 5.1's classical BDD, applied to the
    poisoned model's own (V,theta) output instead of noisy measurements."""
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    poison = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
    r_p, r_q = poison["r_p"], poison["r_q"]  # true P_spec/Q_spec minus model's P,Q -- same residual D1 uses

    sigmas_p, sigmas_q = np.full(n_bus, SIGMA_P), np.full(n_bus, SIGMA_Q)
    J = (r_p ** 2) / sigmas_p ** 2 + (r_q ** 2) / sigmas_q ** 2
    return J.sum(axis=1)  # weighted residual sum of squares, chi-square statistic form


def evaluate_detector(scores: np.ndarray, labels: np.ndarray, name: str, grid: str) -> dict:
    fpr, tpr, roc_thresh = roc_curve(labels, scores)
    roc_auc = float(auc(fpr, tpr))
    precision, recall, pr_thresh = precision_recall_curve(labels, scores)
    pr_auc = float(auc(recall, precision))

    # operating threshold: youden's J statistic (max tpr-fpr) on the ROC curve
    j = tpr - fpr
    best_idx = int(np.argmax(j))
    thresh = roc_thresh[best_idx] if len(roc_thresh) > best_idx else np.median(scores)
    pred = scores > thresh

    tn, fp, fn, tp = confusion_matrix(labels, pred).ravel()
    precision_v = tp / max(tp + fp, 1)
    recall_v = tp / max(tp + fn, 1)
    f1 = 2 * precision_v * recall_v / max(precision_v + recall_v, 1e-9)
    fpr_v = fp / max(fp + tn, 1)
    fnr_v = fn / max(fn + tp, 1)

    return {
        "grid": grid, "detector": name, "roc_auc": roc_auc, "pr_auc": pr_auc,
        "operating_threshold": float(thresh), "precision": float(precision_v), "recall": float(recall_v),
        "f1": float(f1), "false_positive_rate": float(fpr_v), "false_negative_rate": float(fnr_v),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": precision.tolist(), "recall": recall.tolist()},
    }


def detection_delay(grid: str) -> dict:
    """First communication round the poisoned trajectory DIVERGES from the
    honest trajectory at the SAME round -- i.e. poisoned_val_phys[r] > 2x
    clean_val_phys[r], not compared against clean's tiny final-round value
    (both trajectories start high from random init, so comparing against a
    fixed converged value would trivially "detect" at round 0 regardless of
    poisoning). Reuses Phase 3/4's already-logged per-round history."""
    with open(FEDERATED_DIR / f"{grid}_federated_history.json") as f:
        clean_hist = json.load(f)
    with open(PHASE4_DIR / f"{grid}_attack_history.json") as f:
        poison_hist = json.load(f)
    clean_by_round = {h["round"]: h["global_val_phys"] for h in clean_hist}
    delay_round = None
    for h in poison_hist:
        r = h["round"]
        if r in clean_by_round and h["global_val_phys"] > 2 * clean_by_round[r] and clean_by_round[r] > 0:
            delay_round = r
            break
    return {"grid": grid, "delay_rule": "poisoned_val_phys[r] > 2x clean_val_phys[r], same round",
            "first_round_exceeding_threshold": delay_round}


def run_grid(grid: str) -> dict:
    poison = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
    labels = poison["test_trigger_mask"].astype(int)  # ground truth, evaluation-only, this phase only

    pfis_df = pd.read_csv(REPORTS_DIR / f"{grid}_pfis_scores.csv")
    physbdd_scores = pfis_df["PFIS"].to_numpy()
    bdd_scores = classical_chi2_on_model_output(grid)

    physbdd_result = evaluate_detector(physbdd_scores, labels, "PhysBDD", grid)
    bdd_result = evaluate_detector(bdd_scores, labels, "ClassicalBDD_on_model_output", grid)
    delay = detection_delay(grid)

    with open(REPORTS_DIR / f"{grid}_evaluation.json", "w") as f:
        json.dump({"PhysBDD": physbdd_result, "ClassicalBDD": bdd_result, "detection_delay": delay}, f, indent=2)

    print(f"[{grid}] PhysBDD: AUC={physbdd_result['roc_auc']:.3f} F1={physbdd_result['f1']:.3f} "
          f"P={physbdd_result['precision']:.3f} R={physbdd_result['recall']:.3f} | "
          f"ClassicalBDD(on model output): AUC={bdd_result['roc_auc']:.3f} F1={bdd_result['f1']:.3f} | "
          f"detection_delay_round={delay['first_round_exceeding_threshold']}")
    return {"PhysBDD": physbdd_result, "ClassicalBDD": bdd_result, "detection_delay": delay}


if __name__ == "__main__":
    all_results = {g: run_grid(g) for g in GRIDS}
    # compact summary table (curves omitted, too large for a flat summary file)
    rows = []
    for g, r in all_results.items():
        for det in ["PhysBDD", "ClassicalBDD"]:
            d = r[det]
            rows.append({"grid": g, "detector": det, "roc_auc": d["roc_auc"], "pr_auc": d["pr_auc"],
                         "precision": d["precision"], "recall": d["recall"], "f1": d["f1"],
                         "false_positive_rate": d["false_positive_rate"], "false_negative_rate": d["false_negative_rate"],
                         "detection_delay_round": r["detection_delay"]["first_round_exceeding_threshold"]})
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "evaluation_summary.csv", index=False)
