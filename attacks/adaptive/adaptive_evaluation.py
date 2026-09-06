"""
Phase 7 evaluation: score every (grid, mu) adaptive model with the EXISTING
PhysBDD stack, unmodified. Reuses, does not reimplement:
  - pinn/physics_loss.py, pinn/pinn_model.py, pinn/evaluate.py (physics + model)
  - physbdd/d2_strip.py:strip_variance (D2, fully parametrized already)
  - physbdd/pfis.py:d4_per_sample_score (D4 -- depends only on input data,
    not the model, so it is IDENTICAL across mu; computed once per grid)
  - physbdd/pfis.py:WEIGHTS (fusion weights, unchanged)
  - physbdd/final_evaluation.py:evaluate_detector (ROC/PR/F1/AUROC, unchanged)
  - reports/phase5/{grid}_d1_summary.json / _d2_summary.json (tau, calibrated
    once from the clean model in Phase 5 -- correct to reuse as-is: the
    threshold is a property of the DEFENDER's calibration, not the attack)

D1/D3's per-model aggregation is re-derived here only because the ORIGINAL
physbdd/d1_residual.py and d3_kirchhoff.py hardcode Phase 4's checkpoint
path (not parametrized for arbitrary checkpoints) -- modifying them was
disallowed, so this is the minimal necessary glue, not new physics.
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from physbdd.d2_strip import strip_variance  # noqa: E402
from physbdd.pfis import d4_per_sample_score, WEIGHTS  # noqa: E402
from physbdd.final_evaluation import evaluate_detector  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "attacks" / "checkpoints" / "phase7"
REPORTS_DIR = ROOT / "reports" / "phase7"
PHASE5_DIR = ROOT / "reports" / "phase5"
TOP_K_BUSES = 5
_D4_CACHE = {}


def _d3_per_sample(r_p: np.ndarray, r_q: np.ndarray, d1_flagged: np.ndarray) -> np.ndarray:
    """Same top-K-bus aggregation as physbdd/pfis.py:d3_per_sample_score,
    re-derived here because that function hardcodes the Phase 4 predictions
    path. Ranking logic (not physics) only."""
    per_bus = r_p ** 2 + r_q ** 2
    ranking_set = per_bus[d1_flagged] if d1_flagged.any() else per_bus
    top_buses = np.argsort(ranking_set.mean(axis=0))[::-1][:TOP_K_BUSES]
    return per_bus[:, top_buses].sum(axis=1)


def score_model(grid: str, mu: float, ckpt_path: Path) -> dict:
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    Gt, Bt = torch.tensor(G, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)
    arch = ARCH_CONFIG[grid]
    x_scaler = joblib.load(PROCESSED_DIR / grid / "splits" / "pinn_x_scaler.joblib")

    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    X = torch.tensor(data["X_test"], dtype=torch.float32)
    V_true = torch.tensor(data["y_test_raw"][:, :n_bus], dtype=torch.float32)
    theta_true_rad = torch.deg2rad(torch.tensor(data["y_test_raw"][:, n_bus:], dtype=torch.float32))

    model = GridTwinPINN(n_in=X.shape[1], n_bus=n_bus, width=arch["width"], depth=arch["depth"])
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    V_pred, theta_pred = predict(model, data["X_test"], device="cpu")
    report, per_sample_residual, r_p, r_q = full_report(
        V_pred, theta_pred, data["y_test_raw"][:, :n_bus], data["y_test_raw"][:, n_bus:], G, B, device="cpu")

    with open(PHASE5_DIR / f"{grid}_d1_summary.json") as f:
        tau1 = json.load(f)["tau"]
    with open(PHASE5_DIR / f"{grid}_d2_summary.json") as f:
        tau2 = json.load(f)["tau"]

    d1_score = per_sample_residual
    d1_flagged = d1_score > tau1

    d2_score = strip_variance(model, X, V_true, theta_true_rad, Gt, Bt)

    d3_score = _d3_per_sample(r_p, r_q, d1_flagged)

    if grid not in _D4_CACHE:
        _D4_CACHE[grid] = d4_per_sample_score(grid)
    d4_score = _D4_CACHE[grid]

    def squash(s):
        return s / (1 + s)

    n1, n2 = squash(d1_score / (tau1 + 1e-12)), squash(d2_score / (tau2 + 1e-12))
    n3 = squash(d3_score / (np.quantile(d3_score, 0.95) + 1e-12))
    n4 = squash(d4_score / (d4_score.max() + 1e-12)) if d4_score.max() > 0 else d4_score
    pfis = WEIGHTS["D1"] * n1 + WEIGHTS["D2"] * n2 + WEIGHTS["D3"] * n3 + WEIGHTS["D4"] * n4

    return {
        "grid": grid, "mu": mu, "overall": report["overall"], "physics_residual": report["physics_residual"],
        "D1_mean": float(d1_score.mean()), "D2_mean": float(d2_score.mean()),
        "D3_mean": float(d3_score.mean()), "D4_mean": float(d4_score.mean()), "PFIS_mean": float(pfis.mean()),
        "pfis_per_sample": pfis,
    }


def evaluate_grid_mu(grid: str, mu: float) -> dict:
    tag = f"{grid}_mu_{mu}"
    ckpt = CKPT_DIR / f"{tag}_final.pt"
    scored = score_model(grid, mu, ckpt)

    poison = np.load(REPORTS_DIR / f"{tag}_predictions.npz")
    labels = poison["test_trigger_mask"].astype(int)
    physbdd_result = evaluate_detector(scored["pfis_per_sample"], labels, "PhysBDD_Adaptive", grid)
    physbdd_result = {k: v for k, v in physbdd_result.items() if k not in ("roc_curve", "pr_curve")}

    with open(REPORTS_DIR / f"{tag}_metrics.json") as f:
        attack_metrics = json.load(f)

    result = {
        "grid": grid, "mu": mu,
        "MAE": scored["overall"]["MAE"], "RMSE": scored["overall"]["RMSE"], "R2": scored["overall"]["R2"],
        "physics_residual": scored["physics_residual"]["residual_mean"],
        "D1_mean": scored["D1_mean"], "D2_mean": scored["D2_mean"], "D3_mean": scored["D3_mean"],
        "D4_mean": scored["D4_mean"], "PFIS_mean": scored["PFIS_mean"],
        "roc_auc": physbdd_result["roc_auc"], "pr_auc": physbdd_result["pr_auc"], "f1": physbdd_result["f1"],
        "attack_success_rate_final": attack_metrics["attack_success_rate_test"],
    }
    with open(REPORTS_DIR / f"{tag}_evaluation.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{tag}] R2={result['R2']:.4f} phys_res={result['physics_residual']:.5f} "
          f"AUROC={result['roc_auc']:.3f} PFIS={result['PFIS_mean']:.3f} ASR(final)={result['attack_success_rate_final']:.3f}")
    return result


def peak_asr(grid: str, mu: float) -> dict:
    with open(REPORTS_DIR / f"{grid}_mu_{mu}_history.json") as f:
        hist = json.load(f)
    asr_traj = [h["attack_success_rate"] for h in hist if not np.isnan(h["attack_success_rate"])]
    peak = float(np.max(asr_traj)) if asr_traj else float("nan")
    peak_round = int(np.argmax([h["attack_success_rate"] if not np.isnan(h["attack_success_rate"]) else -1
                                 for h in hist]))
    return {"peak_asr": peak, "peak_asr_round": peak_round, "final_asr": hist[-1]["attack_success_rate"]}


def run_sweep_summary(grid: str, mus: list) -> pd.DataFrame:
    rows = []
    for mu in mus:
        ev = evaluate_grid_mu(grid, mu)
        pk = peak_asr(grid, mu)
        rows.append({**ev, **pk})
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / f"{grid}_mu_sweep_summary.csv", index=False)
    return df
