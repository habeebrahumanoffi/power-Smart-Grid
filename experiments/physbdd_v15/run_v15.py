"""
PhysBDD v1.5 — Tasks 2-4 evaluation + Task 5 (complementarity check).

Reuses the same val/test split discipline as every prior phase: selection
(where any occurs) on validation only, held-out test / adaptive checkpoints
/ N-1 proxy for reporting only. No model retraining anywhere in this file.
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v15_features import basic_attack_features_v15, adaptive_attack_features_v15, GRIDS  # noqa: E402
from adaptive_d3 import (adjacency, adaptive_k_mass, fixed_k_mass, top_buses,  # noqa: E402
                          expand_1hop, localization_iou, true_region, K_FRACTIONS)
from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP  # noqa: E402

OUT_DIR = ROOT / "reports" / "physbdd_v15"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42


def split_idx(labels, seed=SEED):
    idx = np.arange(len(labels))
    val_idx, test_idx = train_test_split(idx, test_size=0.5, stratify=labels, random_state=seed)
    return val_idx, test_idx


# ---------------------------------------------------------------------- #
# Task 2: Gini / participation-ratio standalone AUROC, held-out test split
# (same split as Tasks 3/5), basic attack + all 5 adaptive checkpoints.
# ---------------------------------------------------------------------- #
def task2_standalone_auroc():
    rows = []
    for g in GRIDS:
        f = basic_attack_features_v15(g)
        labels = f["labels"]
        val_idx, test_idx = split_idx(labels)
        for name in ["D1_raw", "D3_raw", "gini", "participation_ratio"]:
            rows.append({"grid": g, "condition": "basic", "feature": name,
                         "test_auroc": roc_auc_score(labels[test_idx], f[name][test_idx])})
        for mu in DEFAULT_MU_SWEEP:
            af = adaptive_attack_features_v15(g, mu)
            alabels = af["labels"]
            if alabels.sum() == 0 or alabels.sum() == len(alabels):
                continue
            for name in ["D1_raw", "D3_raw", "gini", "participation_ratio"]:
                rows.append({"grid": g, "condition": f"mu_{mu}", "feature": name,
                             "test_auroc": roc_auc_score(alabels, af[name])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "task2_gini_participation.csv", index=False)
    print("--- Task 2: Gini/participation-ratio standalone AUROC (held-out) ---")
    print(df.pivot_table(index=["grid", "condition"], columns="feature", values="test_auroc").round(4).to_string())
    return df


# ---------------------------------------------------------------------- #
# Task 3: fixed-K=5 vs adaptive-K (70/80/90% mass), AUROC on held-out test
# ---------------------------------------------------------------------- #
def task3_adaptive_k():
    rows = []
    for g in GRIDS:
        f = basic_attack_features_v15(g)
        labels = f["labels"]
        val_idx, test_idx = split_idx(labels)
        from pathlib import Path as _P
        npz = np.load(ROOT / "reports" / "phase4" / f"{g}_poisoned_predictions.npz")
        per_bus = npz["r_p"] ** 2 + npz["r_q"] ** 2

        fixed_scores = fixed_k_mass(per_bus, k=5)
        auc_fixed = roc_auc_score(labels[test_idx], fixed_scores[test_idx])
        rows.append({"grid": g, "variant": "fixed_K5", "target_mass": None,
                     "mean_K": 5.0, "mean_mass_captured": None, "test_auroc": auc_fixed})

        for target in K_FRACTIONS:
            scores, mean_k, mean_mass = adaptive_k_mass(per_bus, target)
            auc = roc_auc_score(labels[test_idx], scores[test_idx])
            rows.append({"grid": g, "variant": f"adaptive_K{int(target*100)}pct", "target_mass": target,
                         "mean_K": mean_k, "mean_mass_captured": mean_mass, "test_auroc": auc})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "task3_adaptive_k.csv", index=False)
    print("--- Task 3: fixed-K=5 vs adaptive-K ---")
    print(df.round(4).to_string(index=False))
    return df


# ---------------------------------------------------------------------- #
# Task 4: graph-aware localization (top-K buses vs top-K + 1-hop), IoU
# against target_bus + 1-hop-neighbor ground truth, triggered samples only.
# ---------------------------------------------------------------------- #
def task4_graph_localization():
    rows = []
    for g in GRIDS:
        f = basic_attack_features_v15(g)
        labels = f["labels"].astype(bool)
        npz = np.load(ROOT / "reports" / "phase4" / f"{g}_poisoned_predictions.npz")
        per_bus = (npz["r_p"] ** 2 + npz["r_q"] ** 2)[labels]  # triggered samples only (eval-only use of label)
        adj = adjacency(g)
        region = true_region(g, adj)

        for k in [5]:
            buses_k = top_buses(per_bus, k)
            iou_plain = localization_iou([set(r.tolist()) for r in buses_k], region)
            expanded = expand_1hop(buses_k, adj)
            iou_expanded = localization_iou(expanded, region)
            rows.append({"grid": g, "k": k, "true_region_size": len(region),
                         "iou_top_k_only": iou_plain, "iou_top_k_plus_1hop": iou_expanded})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "task4_graph_localization.csv", index=False)
    print("\n--- Task 4: graph-aware localization (triggered samples only) ---")
    print(df.round(4).to_string(index=False))
    return df


# ---------------------------------------------------------------------- #
# Task 5: complementarity -- does gini/participation_ratio add information
# beyond existing D1/D3 (simple correlation + a transparent 2-feature
# logistic combo on validation only, evaluated held-out)? Research-only,
# never deployed.
# ---------------------------------------------------------------------- #
def task5_complementarity():
    from sklearn.linear_model import LogisticRegression
    rows = []
    for g in GRIDS:
        f = basic_attack_features_v15(g)
        labels = f["labels"]
        val_idx, test_idx = split_idx(labels)

        corr_d1_gini = float(np.corrcoef(f["D1_raw"], f["gini"])[0, 1])
        corr_d3_part = float(np.corrcoef(f["D3_raw"], f["participation_ratio"])[0, 1])

        X = np.column_stack([f["D1_raw"], f["D3_raw"], f["gini"], f["participation_ratio"]])
        Xz = (X - X[val_idx].mean(axis=0)) / (X[val_idx].std(axis=0) + 1e-9)
        clf = LogisticRegression(max_iter=1000).fit(Xz[val_idx], labels[val_idx])
        combo_auc = roc_auc_score(labels[test_idx], clf.predict_proba(Xz[test_idx])[:, 1])
        d1_only_auc = roc_auc_score(labels[test_idx], f["D1_raw"][test_idx])
        d3_only_auc = roc_auc_score(labels[test_idx], f["D3_raw"][test_idx])

        rows.append({"grid": g, "corr_D1_gini": corr_d1_gini, "corr_D3_participation": corr_d3_part,
                     "D1_alone_test_auroc": d1_only_auc, "D3_alone_test_auroc": d3_only_auc,
                     "D1+D3+gini+partratio_logreg_test_auroc": combo_auc,
                     "beats_both_individually": combo_auc > max(d1_only_auc, d3_only_auc)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "task5_complementarity.csv", index=False)
    print("\n--- Task 5: complementarity check (research-only, not deployed) ---")
    print(df.round(4).to_string(index=False))
    return df


if __name__ == "__main__":
    task2_standalone_auroc()
    print()
    task3_adaptive_k()
    task4_graph_localization()
    task5_complementarity()
