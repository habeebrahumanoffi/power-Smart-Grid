"""
Phase 8 — PFIS Fusion Retuning.

No retraining, no new attacks, no detector-implementation changes. Reuses
Phase 5's already-computed per-sample D1-D4 normalized scores
(reports/phase5/{grid}_pfis_scores.csv, produced by physbdd/pfis.py,
unmodified) and re-fuses them with alternative non-negative weight vectors.
Phase 6.2's ablation (D2/STRIP net-negative on all 3 grids) and Phase 7's
finding (fixed weights let an adaptive attacker collapse IEEE118's AUROC to
chance) are both directly-motivating, already-existing evidence -- no new
detector computation is needed to test whether re-weighting D1-D4 helps.

Weight selection uses a deterministic (SEED=42) stratified 50/50
validation/test split of each grid's samples so the reported test-set AUROC
is not the same data the weights were chosen on.
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc as sk_auc
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PHASE5_DIR = ROOT / "reports" / "phase5"
PHASE7_DIR = ROOT / "reports" / "phase7"
OUT_DIR = ROOT / "reports" / "phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]
DETECTORS = ["D1", "D2", "D3", "D4"]
SEED = 42
WEIGHT_STEP = 0.1  # coarse grid-search resolution -> C(13,3)=286 candidate simplex points


def load_grid(grid: str) -> pd.DataFrame:
    return pd.read_csv(PHASE5_DIR / f"{grid}_pfis_scores.csv")


def split_val_test(df: pd.DataFrame, seed: int = SEED):
    """Deterministic stratified 50/50 split on `triggered`. Weight selection
    only ever sees `val`; `test` is reserved for final reported metrics."""
    val_idx, test_idx = train_test_split(
        df.index.to_numpy(), test_size=0.5, stratify=df["triggered"], random_state=seed)
    return df.loc[val_idx].reset_index(drop=True), df.loc[test_idx].reset_index(drop=True)


def fuse(df: pd.DataFrame, weights: dict) -> np.ndarray:
    return sum(weights[d] * df[f"{d}_norm"].to_numpy() for d in DETECTORS)


def auroc(df: pd.DataFrame, weights: dict) -> float:
    scores = fuse(df, weights)
    labels = df["triggered"].to_numpy()
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan")
    return float(roc_auc_score(labels, scores))


def candidate_weights() -> dict:
    """Named, defensible candidates -- kept small and reproducible per spec,
    not an exhaustive search of every possible strategy."""
    cands = {
        "Original_PFIS": {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20},
        "D1_alone": {"D1": 1.0, "D2": 0.0, "D3": 0.0, "D4": 0.0},
        "D2_alone": {"D1": 0.0, "D2": 1.0, "D3": 0.0, "D4": 0.0},
        "D3_alone": {"D1": 0.0, "D2": 0.0, "D3": 1.0, "D4": 0.0},
        "D4_alone": {"D1": 0.0, "D2": 0.0, "D3": 0.0, "D4": 1.0},
        # A: drop D2, redistribute its mass proportionally to D1/D3/D4's original weights
        "Drop_D2": {"D1": 0.35 / 0.80, "D2": 0.0, "D3": 0.25 / 0.80, "D4": 0.20 / 0.80},
        # B: down-weight D2 to a fixed 0.10, redistribute remaining 0.90 proportionally
        "Downweight_D2": {"D1": 0.35 * 1.125, "D2": 0.10, "D3": 0.25 * 1.125, "D4": 0.20 * 1.125},
    }
    # C: coarse non-negative grid search over the 4-weight simplex (step=0.1)
    n_steps = int(round(1 / WEIGHT_STEP))
    for combo in itertools.product(range(n_steps + 1), repeat=4):
        if sum(combo) != n_steps:
            continue
        w = {d: c * WEIGHT_STEP for d, c in zip(DETECTORS, combo)}
        cands[f"grid_{combo}"] = w
    # D: robust fusion alternatives (not a weighted sum)
    cands["_MAX_FUSION"] = None
    cands["_TOP2_FUSION"] = None
    return cands


def fuse_special(df: pd.DataFrame, name: str) -> np.ndarray:
    vals = df[[f"{d}_norm" for d in DETECTORS]].to_numpy()
    if name == "_MAX_FUSION":
        return vals.max(axis=1)
    if name == "_TOP2_FUSION":
        return np.sort(vals, axis=1)[:, -2:].mean(axis=1)
    raise ValueError(name)


def score_any(df: pd.DataFrame, name: str, weights) -> np.ndarray:
    return fuse_special(df, name) if weights is None else fuse(df, weights)


def run_weight_search() -> dict:
    """Select weights using ONLY the validation split of each grid; macro
    (unweighted mean across 3 grids) validation AUROC is the selection
    criterion, so one grid cannot dominate the choice."""
    data = {g: split_val_test(load_grid(g)) for g in GRIDS}
    cands = candidate_weights()

    rows = []
    for name, w in cands.items():
        val_aucs = {g: auroc(data[g][0], w) if w is not None else
                    float(roc_auc_score(data[g][0]["triggered"], score_any(data[g][0], name, w)))
                    for g in GRIDS}
        macro = float(np.nanmean(list(val_aucs.values())))
        row = {"strategy": name, "macro_val_auc": macro, **{f"{g}_val_auc": val_aucs[g] for g in GRIDS}}
        if w is not None:
            row.update({f"w_{d}": w[d] for d in DETECTORS})
        rows.append(row)

    search_df = pd.DataFrame(rows).sort_values("macro_val_auc", ascending=False)
    search_df.to_csv(OUT_DIR / "weight_search_results.csv", index=False)

    # best candidate excluding the always-available trivial single-detector rows
    # and Original_PFIS itself, so we actually pick a *retuned* scheme.
    fusion_rows = search_df[~search_df["strategy"].isin(
        ["Original_PFIS", "D1_alone", "D2_alone", "D3_alone", "D4_alone"])]
    grid_optimum = fusion_rows.iloc[0]

    # Prefer a simple, named, pre-specified strategy (Drop_D2 / Downweight_D2)
    # over the raw 286-point grid-search optimum if it comes within a fixed
    # tolerance -- avoids reporting an opaque, potentially overfit weight
    # vector when a directly-motivated (Phase 6.2), interpretable, nearly-as-
    # good alternative exists. Tolerance and preference order fixed BEFORE
    # looking at test-set numbers.
    TOLERANCE = 0.02
    preferred_order = ["Drop_D2", "Downweight_D2"]
    best_name, best_row = grid_optimum["strategy"], grid_optimum
    for name in preferred_order:
        row = search_df[search_df["strategy"] == name].iloc[0]
        if grid_optimum["macro_val_auc"] - row["macro_val_auc"] <= TOLERANCE:
            best_name, best_row = name, row
            break
    best_weights = cands[best_name]

    selected = {"strategy": best_name, "weights": best_weights, "macro_val_auc": float(best_row["macro_val_auc"]),
                "grid_search_optimum_strategy": grid_optimum["strategy"],
                "grid_search_optimum_macro_val_auc": float(grid_optimum["macro_val_auc"]),
                "seed": SEED, "weight_step": WEIGHT_STEP, "preference_tolerance": TOLERANCE,
                "selection_rule": f"prefer simple named strategy ({preferred_order}) over the raw grid-search "
                                   f"optimum if within {TOLERANCE} macro validation AUROC (fixed before viewing "
                                   "test-set results); otherwise use the grid-search optimum. All selection uses "
                                   "only the validation split."}
    with open(OUT_DIR / "selected_weights.json", "w") as f:
        json.dump(selected, f, indent=2)

    print(f"Selected: {best_name}  weights={best_weights}  macro_val_auc={best_row['macro_val_auc']:.4f}")
    return {"data_splits": data, "candidates": cands, "selected": selected}


def _detector_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    if labels.sum() == 0 or labels.sum() == len(labels):
        return {"roc_auc": float("nan"), "pr_auc": float("nan"), "f1": float("nan"),
                "tpr": float("nan"), "fpr": float("nan")}
    roc_auc = float(roc_auc_score(labels, scores))
    precision, recall, _ = precision_recall_curve(labels, scores)
    pr_auc = float(sk_auc(recall, precision))
    tau = float(np.quantile(scores[labels == 0], 0.95)) if (labels == 0).any() else float(np.median(scores))
    pred = scores > tau
    tp = int(((pred == 1) & (labels == 1)).sum()); fn = int(((pred == 0) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum()); tn = int(((pred == 0) & (labels == 0)).sum())
    tpr = tp / max(tp + fn, 1); fpr = fp / max(fp + tn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * tpr / max(prec + tpr, 1e-9)
    return {"roc_auc": roc_auc, "pr_auc": pr_auc, "f1": float(f1), "tpr": float(tpr), "fpr": float(fpr),
            "threshold": tau}


def evaluate_on_test(search_result: dict) -> pd.DataFrame:
    """Final reported metrics -- TEST split only, never used for selection."""
    data, cands, selected = search_result["data_splits"], search_result["candidates"], search_result["selected"]
    methods = {"D1_alone": cands["D1_alone"], "D2_alone": cands["D2_alone"],
               "D3_alone": cands["D3_alone"], "D4_alone": cands["D4_alone"],
               "Original_PFIS": cands["Original_PFIS"],
               f"Retuned_PFIS[{selected['strategy']}]": selected["weights"]}
    rows = []
    for method, w in methods.items():
        for g in GRIDS:
            test_df = data[g][1]
            scores = score_any(test_df, method, w) if w is None else fuse(test_df, w)
            m = _detector_metrics(test_df["triggered"].to_numpy(), scores)
            rows.append({"method": method, "grid": g, **m})
    per_grid = pd.DataFrame(rows)
    per_grid.to_csv(OUT_DIR / "per_grid_test_metrics.csv", index=False)

    macro = per_grid.groupby("method")[["roc_auc", "pr_auc", "f1", "tpr", "fpr"]].mean().reset_index()
    macro.to_csv(OUT_DIR / "macro_metrics.csv", index=False)

    comparison = per_grid[per_grid["method"].isin(["Original_PFIS", f"Retuned_PFIS[{selected['strategy']}]"])]
    comparison.to_csv(OUT_DIR / "original_vs_retuned_comparison.csv", index=False)
    return per_grid


if __name__ == "__main__":
    result = run_weight_search()
    evaluate_on_test(result)
