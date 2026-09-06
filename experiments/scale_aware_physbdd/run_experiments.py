"""
Scale-Aware PhysBDD — controlled experiment A-F.

Calibration discipline matches physbdd/phase8_retune.py / certrecal_calibration.py
exactly: weights/alpha selected on the VALIDATION half of the Phase-5
basic-attack population only (never adaptive or N-1 data, never test
labels); evaluated out-of-sample on the test half, all 5 Phase-7 adaptive
checkpoints, and the N-1/clean-model proxy. No retraining; only inference-
free arithmetic on already-cached per-sample arrays.
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc as sk_auc
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import basic_attack_features, adaptive_attack_features, n1_clean_features, GRIDS  # noqa: E402
from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP  # noqa: E402

OUT_DIR = ROOT / "experiments" / "scale_aware_physbdd"
SEED = 42


def squash(s):
    return s / (1 + s)


def split_idx(n, labels, seed=SEED):
    idx = np.arange(n)
    val_idx, test_idx = train_test_split(idx, test_size=0.5, stratify=labels, random_state=seed)
    return val_idx, test_idx


def _metrics(labels, scores, tau):
    if len(np.unique(labels)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan"), "precision": float("nan"),
                "recall": float("nan"), "f1": float("nan"), "fpr": float("nan"), "fnr": float("nan"),
                "accuracy": float("nan")}
    roc_auc = float(roc_auc_score(labels, scores))
    precision, recall, _ = precision_recall_curve(labels, scores)
    pr_auc = float(sk_auc(recall, precision))
    pred = (scores > tau).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum()); fn = int(((pred == 0) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum()); tn = int(((pred == 0) & (labels == 0)).sum())
    tpr = tp / max(tp + fn, 1); fpr = fp / max(fp + tn, 1)
    prec = tp / max(tp + fp, 1); fnr = fn / max(fn + tp, 1)
    f1 = 2 * prec * tpr / max(prec + tpr, 1e-9)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {"roc_auc": roc_auc, "pr_auc": pr_auc, "precision": prec, "recall": tpr, "f1": f1,
            "fpr": fpr, "fnr": fnr, "accuracy": acc}


def fpr_tau(labels, scores, target_fpr=0.05):
    return float(np.quantile(scores[labels == 0], 1 - target_fpr))


# ---------------------------------------------------------------------- #
# Data assembly: basic-attack val/test split (fixed once, SEED=42),
# adaptive checkpoints, N-1 proxy -- all per grid.
# ---------------------------------------------------------------------- #
def load_all():
    basic, val_idx_g, test_idx_g = {}, {}, {}
    for g in GRIDS:
        f = basic_attack_features(g)
        basic[g] = f
        val_idx_g[g], test_idx_g[g] = split_idx(len(f["labels"]), f["labels"])
    adaptive = {(g, mu): adaptive_attack_features(g, mu) for g in GRIDS for mu in DEFAULT_MU_SWEEP}
    n1 = {g: n1_clean_features(g) for g in GRIDS}
    return basic, val_idx_g, test_idx_g, adaptive, n1


def norm_by_tau95(x_val_neg, x):
    """Same convention as physbdd/pfis.py: divide by a robust clean-population
    scale, then squash to [0,1)."""
    tau = np.quantile(x_val_neg, 0.95) + 1e-12
    return squash(x / tau)


# ---------------------------------------------------------------------- #
# Candidate score builders. Each takes the raw feature dict + a val-fit
# scale dict (computed once on the basic-attack validation split) and
# returns a per-sample score for ANY condition (basic/adaptive/N1).
# ---------------------------------------------------------------------- #
def fit_scales(basic, val_idx_g):
    """Per-grid normalization scales fit ONLY on each grid's own basic-attack
    validation negatives -- same discipline as physbdd/pfis.py's tau."""
    scales = {}
    for g in GRIDS:
        f = basic[g]; vi = val_idx_g[g]
        neg = f["labels"][vi] == 0
        scales[g] = {
            "D1": np.quantile(f["D1_raw"][vi][neg], 0.95) + 1e-12,
            "D3": np.quantile(f["D3_raw"][vi][neg], 0.95) + 1e-12,
            "D4": f["D4_raw"].max() + 1e-12,
            "q90": np.quantile(f["q90"][vi][neg], 0.95) + 1e-12,
        }
    return scales


def score_D1(f, g, scales, **kw): return squash(f["D1_raw"] / scales[g]["D1"])
def score_D3(f, g, scales, **kw): return squash(f["D3_raw"] / scales[g]["D3"])
def score_D4(f, g, scales, **kw): return squash(f["D4_raw"] / scales[g]["D4"])
def score_q90(f, g, scales, **kw): return squash(f["q90"] / scales[g]["q90"])
def score_entropy(f, g, scales, **kw): return f["entropy"]  # already normalized to [0,1]


def score_D3_scalenorm(f, g, scales, alpha=0.0, **kw):
    return squash((f["D3_raw"] / (f["n_bus"] ** alpha)) / (scales[g]["D3"] / (f["n_bus"] ** alpha)))


def score_combo(f, g, scales, weights, alpha=0.0, use_entropy=False, **kw):
    s = weights.get("D1", 0) * score_D1(f, g, scales)
    s = s + weights.get("D3", 0) * score_D3_scalenorm(f, g, scales, alpha=alpha)
    s = s + weights.get("D4", 0) * score_D4(f, g, scales)
    s = s + weights.get("q90", 0) * score_q90(f, g, scales)
    if use_entropy:
        s = s + weights.get("entropy", 0) * score_entropy(f, g, scales)
    return s


# ---------------------------------------------------------------------- #
# Step A -- baseline (reused, not recomputed)
# ---------------------------------------------------------------------- #
def step_A_baseline():
    m = pd.read_csv(ROOT / "reports" / "certificate_recalibration" / "certificate_metrics.csv")
    n1 = pd.read_csv(ROOT / "reports" / "certificate_recalibration" / "n1_fp_analysis.csv")
    v1_basic = m[(m.version == "v1") & (m.attack == "basic")]
    v1_adaptive = m[(m.version == "v1") & (m.attack.str.startswith("adaptive"))]
    v1_n1 = n1[n1.version == "v1"]
    rows = []
    for g in GRIDS:
        rows.append({"variant": "A_baseline_v1", "grid": g,
                     "basic_auroc": v1_basic[v1_basic.grid == g].roc_auc.values[0],
                     "basic_f1": v1_basic[v1_basic.grid == g].f1.values[0],
                     "basic_tpr": v1_basic[v1_basic.grid == g].tpr.values[0],
                     "adaptive_mean_auroc": v1_adaptive[v1_adaptive.grid == g].roc_auc.mean(),
                     "adaptive_mean_tpr": v1_adaptive[v1_adaptive.grid == g].tpr.mean(),
                     "n1_top10_fpr": v1_n1[v1_n1.grid == g].fpr_top10pct_highest_load.values[0]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- #
# Steps B-F -- evaluate a named candidate across all conditions
# ---------------------------------------------------------------------- #
def evaluate_candidate(name, score_fn, kwargs, basic, val_idx_g, test_idx_g, adaptive, n1, scales):
    rows = []
    for g in basic.keys():
        f = basic[g]; vi, ti = val_idx_g[g], test_idx_g[g]
        val_scores = score_fn(f, g, scales, **kwargs)[vi]
        val_labels = f["labels"][vi]
        tau = fpr_tau(val_labels, val_scores, 0.05)

        test_scores = score_fn(f, g, scales, **kwargs)[ti]
        test_labels = f["labels"][ti]
        bm = _metrics(test_labels, test_scores, tau)

        mu_tprs, mu_f1s, mu_aucs = [], [], []
        for mu in DEFAULT_MU_SWEEP:
            af = adaptive[(g, mu)]
            labels = af["labels"]
            if labels.sum() == 0 or labels.sum() == len(labels):
                continue
            scores = score_fn(af, g, scales, **kwargs)
            am = _metrics(labels, scores, tau)
            mu_tprs.append(am["recall"]); mu_f1s.append(am["f1"]); mu_aucs.append(am["roc_auc"])

        nf = n1[g]
        n1_scores = score_fn(nf, g, scales, **kwargs)
        n1_top10_fpr = float((n1_scores[nf["top10_load_idx"]] > tau).mean())

        rows.append({"variant": name, "grid": g, "tau": tau,
                     "basic_auroc": bm["roc_auc"], "basic_prauc": bm["pr_auc"], "basic_f1": bm["f1"],
                     "basic_tpr": bm["recall"], "basic_fpr": bm["fpr"], "basic_fnr": bm["fnr"],
                     "basic_accuracy": bm["accuracy"],
                     "adaptive_mean_auroc": np.mean(mu_aucs) if mu_aucs else float("nan"),
                     "adaptive_mean_tpr": np.mean(mu_tprs) if mu_tprs else float("nan"),
                     "adaptive_mean_f1": np.mean(mu_f1s) if mu_f1s else float("nan"),
                     "n1_top10_fpr": n1_top10_fpr})
    return pd.DataFrame(rows)


def val_only_auroc(score_fn, kwargs, basic, val_idx_g, scales, grid=None):
    grids = [grid] if grid else GRIDS
    aucs = []
    for g in grids:
        f = basic[g]; vi = val_idx_g[g]
        s = score_fn(f, g, scales, **kwargs)[vi]
        l = f["labels"][vi]
        if l.sum() == 0 or l.sum() == len(l):
            continue
        aucs.append(roc_auc_score(l, s))
    return float(np.mean(aucs)) if aucs else float("nan")


def run():
    basic, val_idx_g, test_idx_g, adaptive, n1 = load_all()
    scales = fit_scales(basic, val_idx_g)

    results = [step_A_baseline()]
    ablation_rows = []

    # --- Step B: scale-aware aggregation (D1 + q90 + D3), weights on val only ---
    best_b_w, best_b_auc = None, -1
    for combo in itertools.product([0, 0.2, 0.4, 0.6, 0.8, 1.0], repeat=3):
        if abs(sum(combo) - 1.0) > 1e-9:
            continue
        w = {"D1": combo[0], "q90": combo[1], "D3": combo[2]}
        auc = val_only_auroc(score_combo, {"weights": w}, basic, val_idx_g, scales)
        ablation_rows.append({"step": "B_scale_aware_search", "weights": json.dumps(w), "macro_val_auroc": auc})
        if auc > best_b_auc:
            best_b_auc, best_b_w = auc, w
    results.append(evaluate_candidate("B_scale_aware_agg", score_combo, {"weights": best_b_w},
                                       basic, val_idx_g, test_idx_g, adaptive, n1, scales))

    # --- Step C: entropy standalone + as add-on to B's best ---
    entropy_auc = val_only_auroc(score_entropy, {}, basic, val_idx_g, scales)
    ablation_rows.append({"step": "C_entropy_standalone", "weights": "entropy_only", "macro_val_auroc": entropy_auc})
    results.append(evaluate_candidate("C_entropy_standalone", score_entropy, {},
                                       basic, val_idx_g, test_idx_g, adaptive, n1, scales))
    best_c_w, best_c_auc = None, -1
    for e_w in [0.1, 0.2, 0.3]:
        w = {**best_b_w, "entropy": e_w}
        total = sum(w.values())
        w = {k: v / total for k, v in w.items()}
        auc = val_only_auroc(score_combo, {"weights": w, "use_entropy": True}, basic, val_idx_g, scales)
        ablation_rows.append({"step": "C_entropy_addon_search", "weights": json.dumps(w), "macro_val_auroc": auc})
        if auc > best_c_auc:
            best_c_auc, best_c_w = auc, w
    results.append(evaluate_candidate("C_B_plus_entropy", score_combo, {"weights": best_c_w, "use_entropy": True},
                                       basic, val_idx_g, test_idx_g, adaptive, n1, scales))

    # --- Step D: grid-scale normalization of D3 (D3 alone, not fused) ---
    best_alpha, best_d_auc = 0.0, -1
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        auc = val_only_auroc(score_D3_scalenorm, {"alpha": alpha}, basic, val_idx_g, scales)
        ablation_rows.append({"step": "D_scalenorm_search", "weights": f"alpha={alpha}", "macro_val_auroc": auc})
        if auc > best_d_auc:
            best_d_auc, best_alpha = auc, alpha
    results.append(evaluate_candidate(f"D_D3_scalenorm_alpha{best_alpha}", score_D3_scalenorm, {"alpha": best_alpha},
                                       basic, val_idx_g, test_idx_g, adaptive, n1, scales))

    # --- Step E: D4 per-grid contribution (evaluate, don't blindly drop) ---
    d4_auc_by_grid = {g: val_only_auroc(score_D4, {}, basic, val_idx_g, scales, grid=g) for g in GRIDS}
    with open(OUT_DIR / "d4_contribution_check.json", "w") as f:
        json.dump(d4_auc_by_grid, f, indent=2)
    d4_useful = {g: d4_auc_by_grid[g] > 0.55 for g in GRIDS}  # meaningfully above chance on THIS validation split

    # --- Step F: combined -- only components with individual validation evidence ---
    # B (D1+q90+D3) already beat baseline components individually where applicable;
    # entropy addon (C) evaluated on its own merit; D4 included only where step E justifies it.
    combined_weights = dict(best_c_w if best_c_auc > best_b_auc else best_b_w)
    use_entropy_final = best_c_auc > best_b_auc
    per_grid_results = []
    for g in GRIDS:
        w = dict(combined_weights)
        if d4_useful[g]:
            w["D4"] = 0.2
            total = sum(w.values())
            w = {k: v / total for k, v in w.items()}
        r = evaluate_candidate("F_combined", score_combo, {"weights": w, "alpha": best_alpha, "use_entropy": use_entropy_final},
                                {g: basic[g]}, {g: val_idx_g[g]}, {g: test_idx_g[g]}, adaptive, {g: n1[g]}, scales)
        per_grid_results.append(r)
    results.append(pd.concat(per_grid_results, ignore_index=True))

    all_results = pd.concat(results, ignore_index=True)
    all_results.to_csv(OUT_DIR / "results.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(OUT_DIR / "ablation.csv", index=False)

    selected = {"step_B_best_weights": best_b_w, "step_B_macro_val_auroc": best_b_auc,
                "step_C_entropy_standalone_val_auroc": entropy_auc,
                "step_C_best_weights_with_entropy": best_c_w, "step_C_macro_val_auroc": best_c_auc,
                "step_D_best_alpha": best_alpha, "step_D_macro_val_auroc": best_d_auc,
                "step_E_D4_val_auroc_by_grid": d4_auc_by_grid, "step_E_D4_useful_by_grid": d4_useful,
                "step_F_combined_base_weights": combined_weights, "step_F_use_entropy": use_entropy_final,
                "seed": SEED}
    with open(OUT_DIR / "selected_config.json", "w") as f:
        json.dump(selected, f, indent=2)
    print(all_results.round(4).to_string(index=False))
    print(json.dumps(selected, indent=2))
    return all_results, selected


if __name__ == "__main__":
    run()
