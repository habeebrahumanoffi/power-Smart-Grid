"""
Certificate Recalibration — threshold selection + evaluation.

Threshold calibration uses ONLY the validation split (physbdd/phase8_retune.py's
existing deterministic SEED=42 stratified 50/50 split, reused not
re-randomized). Test split, Phase 7 adaptive checkpoints, and the N-1/clean-
model proxy are all held out from calibration -- evaluated only.

PFIS score direction confirmed from physbdd/certificate.py (unmodified):
flagged = PFIS > tau, i.e. HIGHER PFIS = more suspicious. Not assumed.
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_curve, precision_recall_curve, auc as sk_auc, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.phase8_retune import load_grid, split_val_test, fuse as fuse_df  # noqa: E402
from physbdd.phase8_phase7_check import raw_scores_for_checkpoint  # noqa: E402
from physbdd.certrecal_pfis_v2 import PFIS_V1_WEIGHTS, PFIS_V2_WEIGHTS, score_clean_model  # noqa: E402
from physbdd.certificate import FLAGGED_RATE_TRUSTED_MAX, FLAGGED_RATE_POISONED_MIN, MIN_D4_IOU_FOR_POISONED  # noqa: E402
from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP  # noqa: E402

OUT_DIR = ROOT / "reports" / "certificate_recalibration"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PHASE5_DIR = ROOT / "reports" / "phase5"
GRIDS = ["ieee14", "ieee39", "ieee118"]


TARGET_FPR = 0.05  # matches the project's own established convention (Phase 5's tau = 95th pct of clean scores)


def fpr_constrained_threshold(labels, scores, target_fpr: float = TARGET_FPR) -> float:
    """Lowest threshold keeping FPR at or below target_fpr on the negative
    (non-triggered) subset -- i.e. the (1-target_fpr) quantile of clean scores.

    Youden's J was tried first and rejected: on this ~10-14%-positive-
    prevalence data it selects thresholds around FPR=0.35-0.40 (it optimizes
    TPR-FPR tradeoff with no floor on absolute FPR), which is operationally
    unusable -- verified concretely: applying a Youden threshold made a
    CLEAN, unpoisoned model's aggregate flagged rate cross the certificate's
    own POISONED cutoff. An FPR-constrained threshold avoids this by
    construction and matches how Phase 5's tau was already defined."""
    neg_scores = scores[labels == 0]
    return float(np.quantile(neg_scores, 1 - target_fpr))


def select_thresholds() -> dict:
    """Global (pooled across 3 grids) FPR-constrained (5%) threshold on the
    VALIDATION split, for PFIS-v1 and PFIS-v2 separately. Falls back to
    per-grid only if global is demonstrably worse (checked, not assumed)."""
    val_all, val_by_grid = [], {}
    for g in GRIDS:
        val_df, _ = split_val_test(load_grid(g))
        val_all.append(val_df)
        val_by_grid[g] = val_df
    pooled_val = pd.concat(val_all, ignore_index=True)

    result = {}
    for version, weights in [("v1", PFIS_V1_WEIGHTS), ("v2", PFIS_V2_WEIGHTS)]:
        global_scores = fuse_df(pooled_val, weights)
        global_labels = pooled_val["triggered"].to_numpy()
        global_tau = fpr_constrained_threshold(global_labels, global_scores)

        per_grid_tau, actual_fpr_at_global, actual_fpr_at_own = {}, {}, {}
        for g in GRIDS:
            df = val_by_grid[g]
            scores, labels = fuse_df(df, weights), df["triggered"].to_numpy()
            own_tau = fpr_constrained_threshold(labels, scores)
            per_grid_tau[g] = own_tau
            neg_scores = scores[labels == 0]
            actual_fpr_at_global[g] = float((neg_scores > global_tau).mean())
            actual_fpr_at_own[g] = float((neg_scores > own_tau).mean())

        # global adequate unless it drifts >2x the target FPR on some grid's own validation negatives
        max_drift = max(abs(actual_fpr_at_global[g] - TARGET_FPR) for g in GRIDS)
        use_global = max_drift < TARGET_FPR  # i.e. every grid's actual FPR under global tau stays within [0, 2*target]
        result[version] = {
            "global_threshold": global_tau, "per_grid_threshold": per_grid_tau,
            "actual_fpr_at_global_threshold_per_grid": actual_fpr_at_global,
            "actual_fpr_at_own_threshold_per_grid": actual_fpr_at_own,
            "max_fpr_drift_from_target": float(max_drift), "using": "global" if use_global else "per_grid",
            "reason": f"global threshold keeps every grid's validation FPR within target({TARGET_FPR})±{TARGET_FPR}"
                      if use_global else f"global threshold drifts >{TARGET_FPR} from target FPR on at least one grid",
        }
    with open(OUT_DIR / "selected_thresholds.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return result


def _metrics(labels, scores, tau) -> dict:
    pred = (scores > tau).astype(int)
    if len(np.unique(labels)) < 2:
        roc_auc = pr_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(labels, scores))
        precision, recall, _ = precision_recall_curve(labels, scores)
        pr_auc = float(sk_auc(recall, precision))
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "tpr": rec, "fpr": fpr, "fnr": fnr,
            "roc_auc": roc_auc, "pr_auc": pr_auc, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def evaluate_basic_attack(thresholds: dict) -> pd.DataFrame:
    """Test split only (Phase-5 basic/backdoor attack); never used for calibration."""
    rows = []
    for g in GRIDS:
        _, test_df = split_val_test(load_grid(g))
        labels = test_df["triggered"].to_numpy()
        for version, weights in [("v1", PFIS_V1_WEIGHTS), ("v2", PFIS_V2_WEIGHTS)]:
            tau_info = thresholds[version]
            tau = tau_info["global_threshold"] if tau_info["using"] == "global" else tau_info["per_grid_threshold"][g]
            scores = fuse_df(test_df, weights)
            rows.append({"grid": g, "version": version, "attack": "basic", "tau": tau, **_metrics(labels, scores, tau)})
    df = pd.DataFrame(rows)
    return df


def evaluate_adaptive_attack(thresholds: dict, mus=None) -> pd.DataFrame:
    """Phase 7 adaptive checkpoints, all 3 grids x 5 mu -- out-of-sample,
    never touched during threshold calibration."""
    mus = mus or DEFAULT_MU_SWEEP
    rows = []
    for g in GRIDS:
        for mu in mus:
            raw = raw_scores_for_checkpoint(g, mu)
            labels = raw["labels"]
            if labels.sum() == 0 or labels.sum() == len(labels):
                continue
            for version, weights in [("v1", PFIS_V1_WEIGHTS), ("v2", PFIS_V2_WEIGHTS)]:
                tau_info = thresholds[version]
                tau = tau_info["global_threshold"] if tau_info["using"] == "global" else tau_info["per_grid_threshold"][g]
                scores = sum(weights[d] * raw[d] for d in ["D1", "D2", "D3", "D4"])
                rows.append({"grid": g, "version": version, "attack": f"adaptive_mu{mu}", "tau": tau,
                             **_metrics(labels, scores, tau)})
    df = pd.DataFrame(rows)
    return df


def evaluate_n1_proxy(thresholds: dict) -> pd.DataFrame:
    """Clean federated model, top-10%-highest-load subset (Phase 6.1's exact
    methodology) -- FPR-only check, no triggered/poisoned samples exist here."""
    rows = []
    for g in GRIDS:
        clean = score_clean_model(g)
        top10 = clean["top10_load_idx"]
        for version, weights in [("v1", PFIS_V1_WEIGHTS), ("v2", PFIS_V2_WEIGHTS)]:
            tau_info = thresholds[version]
            tau = tau_info["global_threshold"] if tau_info["using"] == "global" else tau_info["per_grid_threshold"][g]
            scores = sum(weights[d] * clean[d] for d in ["D1", "D2", "D3", "D4"])
            fpr_overall = float((scores > tau).mean())
            fpr_top10 = float((scores[top10] > tau).mean())
            rows.append({"grid": g, "version": version, "tau": tau,
                         "fpr_overall_clean": fpr_overall, "fpr_top10pct_highest_load": fpr_top10,
                         "n_top10": int(top10.sum())})
    return pd.DataFrame(rows)


def recompute_certificates(thresholds: dict) -> pd.DataFrame:
    """Model-level TRUSTED/SUSPICIOUS/POISONED, using the UNCHANGED
    certificate.py decision rule (FLAGGED_RATE_TRUSTED_MAX/POISONED_MIN),
    fed by v1(old tau)/v2(new tau) scores instead of the score alone."""
    rows = []
    for g in GRIDS:
        with open(PHASE5_DIR / f"{g}_d4_summary.json") as f:
            d4_summary = json.load(f)
        d4_coherent = d4_summary["recovered_scale_range"] is not None and d4_summary["dim_iou"] > MIN_D4_IOU_FOR_POISONED

        # basic/backdoor poisoned model: full Phase-5 population (all test samples)
        full_df = load_grid(g)
        for version, weights in [("v1", PFIS_V1_WEIGHTS), ("v2", PFIS_V2_WEIGHTS)]:
            tau_info = thresholds[version]
            tau = tau_info["global_threshold"] if tau_info["using"] == "global" else tau_info["per_grid_threshold"][g]
            scores = fuse_df(full_df, weights)
            flagged_rate = float((scores > tau).mean())
            status = _certify(flagged_rate, d4_coherent)
            rows.append({"grid": g, "version": version, "model": "poisoned_basic",
                         "flagged_rate": flagged_rate, "tau": tau, "status": status})

        # adaptive-attacker models, all 5 mu
        for mu in DEFAULT_MU_SWEEP:
            raw = raw_scores_for_checkpoint(g, mu)
            for version, weights in [("v1", PFIS_V1_WEIGHTS), ("v2", PFIS_V2_WEIGHTS)]:
                tau_info = thresholds[version]
                tau = tau_info["global_threshold"] if tau_info["using"] == "global" else tau_info["per_grid_threshold"][g]
                scores = sum(weights[d] * raw[d] for d in ["D1", "D2", "D3", "D4"])
                flagged_rate = float((scores > tau).mean())
                status = _certify(flagged_rate, d4_coherent)
                rows.append({"grid": g, "version": version, "model": f"adaptive_mu{mu}",
                             "flagged_rate": flagged_rate, "tau": tau, "status": status})

        # clean model
        clean = score_clean_model(g)
        for version, weights in [("v1", PFIS_V1_WEIGHTS), ("v2", PFIS_V2_WEIGHTS)]:
            tau_info = thresholds[version]
            tau = tau_info["global_threshold"] if tau_info["using"] == "global" else tau_info["per_grid_threshold"][g]
            scores = sum(weights[d] * clean[d] for d in ["D1", "D2", "D3", "D4"])
            flagged_rate = float((scores > tau).mean())
            status = _certify(flagged_rate, d4_coherent)
            rows.append({"grid": g, "version": version, "model": "clean",
                         "flagged_rate": flagged_rate, "tau": tau, "status": status})
    return pd.DataFrame(rows)


def _certify(flagged_rate, d4_coherent) -> str:
    if flagged_rate < FLAGGED_RATE_TRUSTED_MAX:
        return "TRUSTED"
    elif flagged_rate >= FLAGGED_RATE_POISONED_MIN and d4_coherent:
        return "POISONED"
    return "SUSPICIOUS"


if __name__ == "__main__":
    thresholds = select_thresholds()
    basic = evaluate_basic_attack(thresholds)
    adaptive = evaluate_adaptive_attack(thresholds)
    n1 = evaluate_n1_proxy(thresholds)
    certs = recompute_certificates(thresholds)

    metrics_df = pd.concat([basic, adaptive], ignore_index=True)
    metrics_df.to_csv(OUT_DIR / "certificate_metrics.csv", index=False)
    n1.to_csv(OUT_DIR / "n1_fp_analysis.csv", index=False)
    certs.to_csv(OUT_DIR / "certificate_decisions.csv", index=False)
    print(metrics_df.groupby(["version", "attack"])[["roc_auc", "f1", "fpr", "tpr"]].mean().round(4))
    print(n1)
    print(certs.pivot_table(index=["grid", "model"], columns="version", values="status", aggfunc="first"))
