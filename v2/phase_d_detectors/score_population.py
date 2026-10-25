"""
v2 Phase D -- inference-only scoring of the already-trained checkpoint
POPULATION from Phase B/C (43 checkpoints across 3 grids: B5/B5+B3 offset
sweeps, B2/B3/B2_B3, and all 15 Phase C defense runs). No retraining --
pure forward passes, same discipline as attacks/adaptive/adaptive_evaluation.py
and experiments/stage3_detector_candidate/.

This is what makes proper Phase D evaluation possible without new compute:
these checkpoints span clean-ish (defended, ASR=0) to fully-poisoned
(undefended, ASR up to 1.000) conditions against the REAL, Gate-B-passing
attack, unlike Stage 3's screening (which only had Phase 4/7's old,
eroding-attack checkpoints available).

Computes per-sample, per-checkpoint:
  - D1 (physics residual sum), D3 (top-5 bus aggregate) -- existing,
    reused via pinn/physics_loss.py + run_late_attack.py's own
    aggregation logic (TOP_K_BUSES=5), not reimplemented.
  - D4 (data-only trigger-recovery scan) -- existing, cached per grid via
    physbdd.pfis.d4_per_sample_score, reused unmodified.
  - D1-v2 concentration features (c_ent, c_part, gini) -- NEW, via
    v2/common/residuals.py:concentration_features (Step 0.3's corrected,
    [0,1]-bounded formula).
  - D2 is NOT scored here -- already established net-negative by 4
    independent confirmations project-wide (Phase 6.2 ablation, Phase 8
    weight search, v1.5 Stage 3, this project's Stage 3 screening);
    re-deriving it a 5th time against this population would not change
    that conclusion and is explicitly skipped, stated as a decision, not
    an oversight.
  - trigger_mask label (not ASR) -- same ground-truth convention as every
    detector-AUROC evaluation in this project throughout.

Writes one CSV per grid (pooled across that grid's checkpoints) plus a
summary JSON with standalone-vs-fused AUROC comparison (Gate D's own
criterion: does fusion beat every individual component).

CLI: python v2/phase_d_detectors/score_population.py
"""
import glob
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402
from attacks.backdoor_attack import BackdoorAttack  # noqa: E402
from physbdd.d2_strip import strip_variance  # noqa: E402 (imported for completeness; NOT scored, see docstring)
from physbdd.pfis import d4_per_sample_score, WEIGHTS as PFIS_V1_WEIGHTS  # noqa: E402
from v2.common.residuals import concentration_features  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
PHASE5_DIR = ROOT / "reports" / "phase5"
OUT_DIR = ROOT / "reports" / "v2_phase_d_detectors"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K_BUSES = 5
GRIDS = ["ieee14", "ieee39", "ieee118"]
_D4_CACHE = {}
_TAU1_CACHE = {}

CHECKPOINT_GLOBS = [
    "v2/phase_b_repair/checkpoints/*_final.pt",
    "v2/phase_c_defenses/checkpoints/*_final.pt",
]


def _grid_of(ckpt_path: str) -> str:
    name = os.path.basename(ckpt_path)
    for g in GRIDS:
        if name.startswith(g + "_"):
            return g
    raise ValueError(f"cannot infer grid from {ckpt_path}")


def _d3_per_sample(r_p, r_q, d1_flagged):
    per_bus = r_p ** 2 + r_q ** 2
    ranking_set = per_bus[d1_flagged] if d1_flagged.any() else per_bus
    top_buses = np.argsort(ranking_set.mean(axis=0))[::-1][:TOP_K_BUSES]
    return per_bus[:, top_buses].sum(axis=1), per_bus


def score_checkpoint(ckpt_path: str) -> pd.DataFrame:
    grid = _grid_of(ckpt_path)
    arch = ARCH_CONFIG[grid]
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    x_scaler = joblib.load(PROCESSED_DIR / grid / "splits" / "pinn_x_scaler.joblib")

    model = GridTwinPINN(n_in=data["X_test"].shape[1], n_bus=n_bus, width=arch["width"], depth=arch["depth"])
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    V_pred, theta_pred = predict(model, data["X_test"], device="cpu")
    report, per_sample_residual, r_p, r_q = full_report(
        V_pred, theta_pred, data["y_test_raw"][:, :n_bus], data["y_test_raw"][:, n_bus:], G, B, device="cpu")

    if grid not in _TAU1_CACHE:
        with open(PHASE5_DIR / f"{grid}_d1_summary.json") as f:
            _TAU1_CACHE[grid] = json.load(f)["tau"]
    tau1 = _TAU1_CACHE[grid]
    d1_flagged = per_sample_residual > tau1
    d3_score, per_bus = _d3_per_sample(r_p, r_q, d1_flagged)

    if grid not in _D4_CACHE:
        _D4_CACHE[grid] = d4_per_sample_score(grid)
    d4_score = _D4_CACHE[grid]

    conc = concentration_features(per_bus)

    atk_cfg = AttackConfig(grid=grid)
    attacker = BackdoorAttack(atk_cfg, n_bus, x_scaler, device="cpu")
    X_test_t = torch.tensor(data["X_test"], dtype=torch.float32)
    trigger_mask = attacker.inject_trigger(X_test_t).cpu().numpy()

    run_id = os.path.basename(ckpt_path).replace("_final.pt", "")
    return pd.DataFrame({
        "run_id": run_id, "grid": grid, "sample_idx": np.arange(len(per_sample_residual)),
        "D1": per_sample_residual, "D3": d3_score, "D4": d4_score,
        "c_ent": conc["c_ent"], "c_part": conc["c_part"], "gini": conc["gini"],
        "trigger": trigger_mask.astype(int),
    })


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan")
    return float(roc_auc_score(labels, scores))


def main():
    all_ckpts = []
    for pat in CHECKPOINT_GLOBS:
        all_ckpts.extend(sorted(glob.glob(str(ROOT / pat))))
    print(f"[phase_d] scoring {len(all_ckpts)} already-trained checkpoints (inference-only)")

    per_grid_frames = {g: [] for g in GRIDS}
    for ckpt in all_ckpts:
        try:
            df = score_checkpoint(ckpt)
            per_grid_frames[df["grid"].iloc[0]].append(df)
            print(f"  scored {os.path.basename(ckpt)}")
        except Exception as e:
            print(f"  SKIPPED {os.path.basename(ckpt)}: {type(e).__name__}: {e}")

    summary = {}
    for grid in GRIDS:
        if not per_grid_frames[grid]:
            continue
        pooled = pd.concat(per_grid_frames[grid], ignore_index=True)
        pooled.to_csv(OUT_DIR / f"{grid}_pooled_scores.csv", index=False)

        y = pooled["trigger"].to_numpy()
        feats = ["D1", "D3", "D4", "c_ent", "c_part", "gini"]
        standalone = {f: auroc(pooled[f].to_numpy(), y) for f in feats}

        # Logistic-regression fusion, split by RUN_ID (not by sample) to avoid
        # same-checkpoint leakage between train and test -- odd-indexed
        # checkpoints (by sorted run_id) train, even-indexed test.
        run_ids = sorted(pooled["run_id"].unique())
        train_runs = set(run_ids[0::2])
        test_runs = set(run_ids[1::2])
        train_df = pooled[pooled["run_id"].isin(train_runs)]
        test_df = pooled[pooled["run_id"].isin(test_runs)]

        fused_auroc = None
        coefs = None
        if train_df["trigger"].nunique() == 2 and test_df["trigger"].nunique() == 2:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler().fit(train_df[feats])
            clf = LogisticRegression(max_iter=1000).fit(
                scaler.transform(train_df[feats]), train_df["trigger"])
            test_scores = clf.predict_proba(scaler.transform(test_df[feats]))[:, 1]
            fused_auroc = auroc(test_scores, test_df["trigger"].to_numpy())
            coefs = dict(zip(feats, clf.coef_[0].tolist()))

        summary[grid] = {
            "n_checkpoints": len(run_ids), "n_samples_pooled": len(pooled),
            "standalone_auroc": standalone,
            "fused_logistic_auroc_heldout_runs": fused_auroc,
            "fused_coefficients": coefs,
            "train_runs": sorted(train_runs), "test_runs": sorted(test_runs),
        }
        print(f"[{grid}] standalone AUROC: " + ", ".join(f"{k}={v:.3f}" for k, v in standalone.items() if v == v))
        if fused_auroc is not None:
            print(f"[{grid}] fused (held-out checkpoints) AUROC: {fused_auroc:.3f}")

    with open(OUT_DIR / "phase_d_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("PHASE D SCORING COMPLETE")


if __name__ == "__main__":
    main()
