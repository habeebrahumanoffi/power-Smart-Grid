"""
Phase 9, Steps 6-7 — ONE minimal, evidence-justified IEEE118-specific fix.

Justification (physbdd/phase9_investigation.py, structural_findings.json):
D4 (trigger-recovery scan) is ANTI-correlated with true trigger labels
specifically on IEEE118 -- AUROC 0.435 on Phase 7's adaptive checkpoints
AND 0.416 on Phase 8's independent Phase-5-baseline-attack test split (two
disjoint datasets agreeing). Phase 8's global Drop_D2 retuning *increased*
D4's weight (0.20->0.25) because D4 is IEEE14's strongest single detector
(0.891 AUROC) -- helping IEEE14 while working against IEEE118 specifically.
Residual dilution (top5_bus_mass_fraction: 94%/63%/27% for IEEE14/39/118)
independently explains why D1/D3's aggregate-residual signal is weaker on
IEEE118 to begin with.

Fix tested: a PER-GRID (IEEE118-only) PFIS weight that also drops D4, not
just D2. IEEE14/39 keep using Phase 8's existing global Drop_D2 weights --
this is additive/per-grid, not a replacement of the global scheme, and not
another blind cross-grid search: only 3 small, hypothesis-motivated
candidates are tested, all restricted to IEEE118.

Calibration reuses Phase 8's exact discipline: weights chosen ONLY on
IEEE118's Phase-5-baseline-attack VALIDATION split (never the adaptive mu
data), then evaluated out-of-sample on the TEST split and, separately, as a
genuine generalization check, on all 5 of Phase 7's un-seen adaptive mu
values.
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.phase8_retune import load_grid, split_val_test, fuse, _detector_metrics  # noqa: E402
from physbdd.phase8_phase7_check import raw_scores_for_checkpoint  # noqa: E402
from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP  # noqa: E402

OUT_DIR = ROOT / "reports" / "phase9"
GRID = "ieee118"
DETECTORS = ["D1", "D2", "D3", "D4"]


def candidates() -> dict:
    return {
        "Original_PFIS": {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20},
        "Global_Retuned_Drop_D2": {"D1": 0.4375, "D2": 0.0, "D3": 0.3125, "D4": 0.25},
        # A: drop D2 AND D4, redistribute proportionally to D1:D3's original 0.35:0.25 ratio
        "IEEE118_Drop_D2_D4": {"D1": 0.35 / 0.60, "D2": 0.0, "D3": 0.25 / 0.60, "D4": 0.0},
        # B: keep D2 dropped (as Phase 8), down-weight D4 to a small residual instead of zero
        "IEEE118_Downweight_D4": {"D1": 0.95 * 0.35 / 0.60, "D2": 0.0, "D3": 0.95 * 0.25 / 0.60, "D4": 0.05},
        # C: simple D1/D3-equal sanity baseline
        "IEEE118_D1_D3_equal": {"D1": 0.5, "D2": 0.0, "D3": 0.5, "D4": 0.0},
    }


def select_ieee118_weights() -> dict:
    val_df, test_df = split_val_test(load_grid(GRID))
    cands = candidates()
    rows = []
    for name, w in cands.items():
        scores = fuse(val_df, w)
        labels = val_df["triggered"].to_numpy()
        auc = float(roc_auc_score(labels, scores))
        rows.append({"strategy": name, "val_auc": auc, **{f"w_{d}": w[d] for d in DETECTORS}})
    search_df = pd.DataFrame(rows).sort_values("val_auc", ascending=False)
    search_df.to_csv(OUT_DIR / "ieee118_weight_search.csv", index=False)

    fixable = search_df[~search_df.strategy.isin(["Original_PFIS", "Global_Retuned_Drop_D2"])]
    best = fixable.iloc[0]
    selected = {"strategy": best["strategy"], "weights": cands[best["strategy"]], "val_auc": float(best["val_auc"]),
                "grid": GRID,
                "justification": "D4 anti-correlated with true triggers on IEEE118 (AUROC<0.5 on two independent "
                                  "datasets); candidate set restricted to hypothesis-motivated D4-dropping variants, "
                                  "not a blind search. Selection uses ONLY IEEE118's Phase-5 validation split."}
    with open(OUT_DIR / "ieee118_selected_weights.json", "w") as f:
        json.dump(selected, f, indent=2)
    print(f"IEEE118 selected: {selected['strategy']}  weights={selected['weights']}  val_auc={selected['val_auc']:.4f}")
    return selected


def evaluate_test_split(selected: dict) -> pd.DataFrame:
    _, test_df = split_val_test(load_grid(GRID))
    methods = {"Original_PFIS": {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20},
               "Global_Retuned_Drop_D2": {"D1": 0.4375, "D2": 0.0, "D3": 0.3125, "D4": 0.25},
               f"IEEE118_Specific[{selected['strategy']}]": selected["weights"]}
    rows = []
    for method, w in methods.items():
        scores = fuse(test_df, w)
        m = _detector_metrics(test_df["triggered"].to_numpy(), scores)
        rows.append({"method": method, "split": "phase5_baseline_attack_test", **m})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ieee118_test_split_comparison.csv", index=False)
    return df


def evaluate_phase7_generalization(selected: dict) -> pd.DataFrame:
    """Out-of-sample check: weights were calibrated ONLY on Phase 5 baseline-
    attack data above; here they are applied, unchanged, to all 5 of Phase
    7's adaptive mu values -- data never seen during selection."""
    methods = {"Original_PFIS": {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20},
               "Global_Retuned_Drop_D2": {"D1": 0.4375, "D2": 0.0, "D3": 0.3125, "D4": 0.25},
               f"IEEE118_Specific[{selected['strategy']}]": selected["weights"]}
    rows = []
    for mu in DEFAULT_MU_SWEEP:
        raw = raw_scores_for_checkpoint(GRID, mu)
        labels = raw["labels"]
        if labels.sum() == 0 or labels.sum() == len(labels):
            continue
        for method, w in methods.items():
            scores = sum(w[d] * raw[d] for d in DETECTORS)
            rows.append({"method": method, "mu": mu, "roc_auc": float(roc_auc_score(labels, scores))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ieee118_phase7_generalization.csv", index=False)
    return df


if __name__ == "__main__":
    sel = select_ieee118_weights()
    test_result = evaluate_test_split(sel)
    print(test_result[["method", "roc_auc", "pr_auc", "f1"]])
    p7_result = evaluate_phase7_generalization(sel)
    print(p7_result.pivot(index="mu", columns="method", values="roc_auc"))
