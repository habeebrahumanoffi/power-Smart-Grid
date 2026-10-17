"""
Stage 3 -- Detector candidate screening (per the plan reviewed 2026-10-14/17):
does a scale-aware residual-concentration feature (Gini, participation ratio
-- already implemented and tested in experiments/physbdd_v15/, "never beat
D1/D3 standalone across 18 grid x condition combinations" on Phase 4/7
checkpoints) change that conclusion when applied to Phase-B Core's checkpoints
specifically? This is the one question v1.5 did not already answer, since
v1.5 never saw the late-round-injection attack's checkpoints.

Hypothesis stated in advance, not assumed true (matching this project's
standing discipline): the concentration features MIGHT help here because
the scar audit already found grid-scale-dependent residual CONCENTRATION
differences in this exact data (IEEE14's scar generalizes broadly, IEEE118's
stays localized) -- a mechanism the Gini/participation-ratio features are
specifically designed to capture. A null result (no improvement, replicating
v1.5's prior finding) is an accepted, reportable outcome, not a failure.

Scope: zero new training, zero new model forward passes. Reuses r_p, r_q,
physics_residual_per_sample (D1), and test_trigger_mask already saved in
every Phase-B Core run's predictions.npz. D3 is recomputed using the exact
function (_d3_per_sample) already used and tested in
experiments/phase_b_core/run_late_attack.py, imported read-only. Gini and
participation-ratio use the exact formulas already implemented and tested
in experiments/physbdd_v15/v15_features.py, reimplemented here (not
imported) to avoid the fragile features.py/features.py cross-experiment
import-collision risk this project has hit twice before (see CHANGELOG).

D2 (STRIP) and D4 (trigger-recovery) are deliberately NOT included in this
candidate comparison: both require reloading each checkpoint and running
NEW forward passes under perturbation (D2) or a load-scale sweep (D4),
which is a materially larger scope than "one clearly defined feature" calls
for, and both are already independently established as net-negative
(D2, Phase 6.2, all 3 grids) or anti-correlated on IEEE118 (D4, Phase 9) --
neither is a promising baseline to extend. D1 and D3 alone are the
established strong baseline this candidate must beat (this is exactly
v1.5's own comparison set, applied to new data).

Does not modify: physbdd/pfis.py, physbdd/certificate.py, physbdd/d1_residual.py,
physbdd/d3_kirchhoff.py, any production file. Does not retrain any model.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from experiments.phase_b_core.run_late_attack import _d3_per_sample  # noqa: E402  (read-only reuse)

PHASE5_DIR = ROOT / "reports" / "phase5"
RUNS_DIR = ROOT / "reports" / "phase_b_core" / "runs"
OUT_DIR = ROOT / "reports" / "stage3_detector_candidate"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GRIDS = ["ieee14", "ieee39", "ieee118"]
LAMBDAS = [10, 30, 50, 100]
SEED = 42


def gini_per_sample(per_bus: np.ndarray) -> np.ndarray:
    """Identical formula to experiments/physbdd_v15/v15_features.py:gini_per_sample."""
    x = np.sort(per_bus, axis=1)
    n = x.shape[1]
    total = x.sum(axis=1)
    idx = np.arange(1, n + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (2.0 * (idx[None, :] * x).sum(axis=1)) / (n * total) - (n + 1) / n
    g = np.where(total > 1e-12, g, 0.0)
    return np.clip(g, 0.0, 1.0)


def participation_ratio_per_sample(per_bus: np.ndarray) -> np.ndarray:
    """Identical formula to experiments/physbdd_v15/v15_features.py:participation_ratio_per_sample."""
    n = per_bus.shape[1]
    l1 = per_bus.sum(axis=1)
    l2sq = (per_bus ** 2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = n * l2sq / (l1 ** 2)
    return np.where(l1 > 1e-12, c, 0.0)


def eval_one(grid: str, lam: int) -> dict:
    run_id = f"{grid}_lambda{lam}"
    d = np.load(RUNS_DIR / run_id / "predictions.npz")
    r_p, r_q = d["r_p"], d["r_q"]
    d1 = d["physics_residual_per_sample"]
    labels = d["test_trigger_mask"].astype(bool)
    n = len(labels)

    if labels.sum() < 4 or (~labels).sum() < 4:
        return {"run_id": run_id, "grid": grid, "lambda_bd": lam, "skipped": True,
                "reason": f"too few samples per class (pos={labels.sum()}, neg={(~labels).sum()})"}

    with open(PHASE5_DIR / f"{grid}_d1_summary.json") as f:
        tau1 = json.load(f)["tau"]
    d1_flagged = d1 > tau1
    d3 = _d3_per_sample(r_p, r_q, d1_flagged)

    per_bus = r_p ** 2 + r_q ** 2
    gini = gini_per_sample(per_bus)
    part_ratio = participation_ratio_per_sample(per_bus)

    # Deterministic 50/50 stratified split (same convention as Phase 8/9/v1.5: SEED=42)
    rng = np.random.default_rng(SEED)
    pos_idx = np.where(labels)[0]
    neg_idx = np.where(~labels)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    train_idx = np.concatenate([pos_idx[:len(pos_idx) // 2], neg_idx[:len(neg_idx) // 2]])
    test_idx = np.concatenate([pos_idx[len(pos_idx) // 2:], neg_idx[len(neg_idx) // 2:]])

    def auroc(score):
        try:
            return float(roc_auc_score(labels[test_idx], score[test_idx]))
        except ValueError:
            return float("nan")

    result = {
        "run_id": run_id, "grid": grid, "lambda_bd": lam, "skipped": False,
        "n_test_split": len(test_idx), "n_pos_test": int(labels[test_idx].sum()),
        "auroc_D1": auroc(d1), "auroc_D3": auroc(d3),
        "auroc_gini": auroc(gini), "auroc_participation_ratio": auroc(part_ratio),
    }

    # Candidate: logistic-regression fusion of [D1, D3, gini, part_ratio],
    # fit on train half only, evaluated on held-out test half -- same
    # discipline as v1.5 Task 5's complementarity combo.
    X_all = np.column_stack([d1, d3, gini, part_ratio])
    scaler = StandardScaler().fit(X_all[train_idx])
    X_train = scaler.transform(X_all[train_idx])
    X_test = scaler.transform(X_all[test_idx])
    clf = LogisticRegression(max_iter=2000, random_state=SEED)
    clf.fit(X_train, labels[train_idx])
    test_scores = clf.predict_proba(X_test)[:, 1]
    try:
        result["auroc_D1_D3_gini_partratio_combo"] = float(roc_auc_score(labels[test_idx], test_scores))
    except ValueError:
        result["auroc_D1_D3_gini_partratio_combo"] = float("nan")
    result["combo_coefficients"] = dict(zip(
        ["D1", "D3", "gini", "participation_ratio"], clf.coef_[0].tolist()))

    return result


def main():
    rows = [eval_one(g, lam) for g in GRIDS for lam in LAMBDAS]
    with open(OUT_DIR / "candidate_results.json", "w") as f:
        json.dump(rows, f, indent=2)

    print(f"{'run_id':<18}{'auroc_D1':>10}{'auroc_D3':>10}{'auroc_gini':>12}"
          f"{'auroc_partR':>12}{'auroc_combo':>12}  best")
    for r in rows:
        if r["skipped"]:
            print(f"{r['run_id']:<18} SKIPPED ({r['reason']})")
            continue
        aurocs = {"D1": r["auroc_D1"], "D3": r["auroc_D3"], "gini": r["auroc_gini"],
                  "part_ratio": r["auroc_participation_ratio"],
                  "combo": r["auroc_D1_D3_gini_partratio_combo"]}
        best = max(aurocs, key=lambda k: (aurocs[k] if aurocs[k] == aurocs[k] else -1))
        print(f"{r['run_id']:<18}{r['auroc_D1']:>10.4f}{r['auroc_D3']:>10.4f}"
              f"{r['auroc_gini']:>12.4f}{r['auroc_participation_ratio']:>12.4f}"
              f"{r['auroc_D1_D3_gini_partratio_combo']:>12.4f}  {best}")

    print("\n=== Per-grid summary: does the combo beat max(D1, D3) at lambda_bd=100 "
          "(the configuration tied to Stage 2)? ===")
    verdicts = []
    for g in GRIDS:
        r100 = next(r for r in rows if r["grid"] == g and r["lambda_bd"] == 100)
        if r100["skipped"]:
            print(f"{g}: SKIPPED")
            continue
        best_standalone = max(r100["auroc_D1"], r100["auroc_D3"])
        combo = r100["auroc_D1_D3_gini_partratio_combo"]
        beats = combo > best_standalone
        verdicts.append((g, beats, combo, best_standalone))
        print(f"{g}: combo={combo:.4f}  best_standalone(D1,D3)={best_standalone:.4f}  "
              f"combo beats standalone: {beats}")

    decision = {
        "n_grids_where_combo_beats_standalone_at_lambda100": sum(1 for v in verdicts if v[1]),
        "n_grids_tested": len(verdicts),
        "per_grid": [{"grid": g, "combo_beats_standalone": b, "combo_auroc": c, "best_standalone_auroc": s}
                     for g, b, c, s in verdicts],
    }
    with open(OUT_DIR / "keep_or_reject_decision.json", "w") as f:
        json.dump(decision, f, indent=2)
    print(f"\nDecision summary written to {OUT_DIR / 'keep_or_reject_decision.json'}")


if __name__ == "__main__":
    main()
