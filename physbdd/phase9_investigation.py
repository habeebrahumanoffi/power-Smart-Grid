"""
Phase 9 — IEEE118 security-gap investigation, Steps 1-5.

Pure post-hoc analysis of ALREADY-COMPUTED Phase 7/8 artifacts wherever
possible (grid_comparison, residual_analysis need no model forward pass at
all -- they read saved .npz/.json/.csv files). detector_level_analysis()
reuses physbdd/phase8_phase7_check.py's raw_scores_for_checkpoint()
(inference-only on already-trained Phase 7 checkpoints, no retraining) to
get per-detector (not just fused-PFIS) AUROC per grid x mu.

No pinn/, federated/, attacks/backdoor_attack.py, or original physbdd/
detector files are modified. Ground truth (test_trigger_mask) is used only
as evaluation labels, never inside a detector.
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP  # noqa: E402
from physbdd.phase8_retune import _detector_metrics  # noqa: E402
from physbdd.phase8_phase7_check import raw_scores_for_checkpoint  # noqa: E402

PHASE7_DIR = ROOT / "reports" / "phase7"
PHASE8_DIR = ROOT / "reports" / "phase8"
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "reports" / "phase9"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]
TOP_K = 5  # matches D3's TOP_K_BUSES convention, for comparability


def n_bus(grid: str) -> int:
    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        return json.load(f)["n_bus"]


def step1_grid_comparison() -> pd.DataFrame:
    """Merge Phase 7's per-grid mu-sweep summaries with Phase 8's retuned-PFIS
    robustness check -- zero new computation, just a join."""
    rows = []
    for g in GRIDS:
        sweep = pd.read_csv(PHASE7_DIR / f"{g}_mu_sweep_summary.csv")
        robust = pd.read_csv(PHASE8_DIR / "phase7_robustness_check.csv")
        robust_g = robust[robust.grid == g][["mu", "retuned_pfis_auc"]]
        merged = sweep.merge(robust_g, on="mu", how="left")
        merged.insert(1, "n_bus", n_bus(g))
        rows.append(merged)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(OUT_DIR / "grid_comparison.csv", index=False)
    return df


def step2_residual_and_dilution_analysis() -> pd.DataFrame:
    """Per grid x mu: residual distribution stats (triggered vs. clean) and
    a bus-concentration metric -- what fraction of total per-sample residual
    mass sits in the top-K buses (K fixed = 5, same K D3 already uses) for
    triggered samples. Low concentration on a grid = residual diluted across
    many buses = plausible mechanism for signal loss on larger grids."""
    rows = []
    for g in GRIDS:
        for mu in DEFAULT_MU_SWEEP:
            npz = np.load(PHASE7_DIR / f"{g}_mu_{mu}_predictions.npz")
            res = npz["physics_residual_per_sample"]
            r_p, r_q = npz["r_p"], npz["r_q"]
            mask = npz["test_trigger_mask"].astype(bool)
            per_bus = r_p ** 2 + r_q ** 2  # (n_test, n_bus)

            def stats(x):
                return {"mean": float(x.mean()), "median": float(np.median(x)),
                        "p90": float(np.quantile(x, 0.90)), "p95": float(np.quantile(x, 0.95)),
                        "max": float(x.max())}

            trig_stats = stats(res[mask]) if mask.any() else {k: float("nan") for k in ["mean", "median", "p90", "p95", "max"]}
            clean_stats = stats(res[~mask]) if (~mask).any() else {k: float("nan") for k in ["mean", "median", "p90", "p95", "max"]}

            if mask.any():
                bus_mass = per_bus[mask].mean(axis=0)  # mean per-bus residual on triggered samples
                total_mass = bus_mass.sum()
                topk_frac = float(np.sort(bus_mass)[::-1][:TOP_K].sum() / (total_mass + 1e-12))
            else:
                topk_frac = float("nan")

            rows.append({"grid": g, "mu": mu, "n_bus": n_bus(g),
                         **{f"triggered_{k}": v for k, v in trig_stats.items()},
                         **{f"clean_{k}": v for k, v in clean_stats.items()},
                         "top5_bus_mass_fraction_triggered": topk_frac})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "residual_dilution_analysis.csv", index=False)
    return df


def step3_detector_level_auroc() -> pd.DataFrame:
    """Per-detector (not fused PFIS) AUROC/TPR/FPR per grid x mu -- reuses
    physbdd/phase8_phase7_check.py's inference-only rescan (no retraining)
    and physbdd/phase8_retune.py's existing _detector_metrics()."""
    rows = []
    for g in GRIDS:
        for mu in DEFAULT_MU_SWEEP:
            raw = raw_scores_for_checkpoint(g, mu)
            labels = raw["labels"]
            if labels.sum() == 0 or labels.sum() == len(labels):
                continue
            for d in ["D1", "D2", "D3", "D4"]:
                m = _detector_metrics(labels, raw[d])
                rows.append({"grid": g, "mu": mu, "detector": d, **m})
            print(f"[{g} mu={mu}] " + " ".join(f"{d}_auc={rows[-4+i]['roc_auc']:.3f}" for i, d in enumerate(["D1","D2","D3","D4"])))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "detector_level_auroc.csv", index=False)
    return df


def step4_attack_behavior_analysis() -> pd.DataFrame:
    """Model-drift (weight_update_norm) trajectory per grid x mu -- read
    straight from Phase 7's already-saved round-by-round history."""
    rows = []
    for g in GRIDS:
        for mu in DEFAULT_MU_SWEEP:
            with open(PHASE7_DIR / f"{g}_mu_{mu}_history.json") as f:
                hist = json.load(f)
            norms = [h["weight_update_norm"] for h in hist]
            rows.append({"grid": g, "mu": mu, "mean_update_norm": float(np.mean(norms)),
                         "max_update_norm": float(np.max(norms)), "final_update_norm": float(norms[-1])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "attack_drift_analysis.csv", index=False)
    return df


def step5_structural_synthesis(grid_df, resid_df, det_df, drift_df) -> dict:
    """Numeric summary of the cross-grid structural comparison -- no new
    computation, just aggregating steps 1-4 into a single findings record."""
    findings = {}
    for g in GRIDS:
        gd = grid_df[grid_df.grid == g]
        rd = resid_df[resid_df.grid == g]
        dd = det_df[(det_df.grid == g)]
        findings[g] = {
            "n_bus": int(n_bus(g)),
            "auroc_mu0": float(gd[gd.mu == 0.0]["roc_auc"].iloc[0]),
            "auroc_mu1": float(gd[gd.mu == 1.0]["roc_auc"].iloc[0]),
            "retuned_auroc_mu1": float(gd[gd.mu == 1.0]["retuned_pfis_auc"].iloc[0]),
            "top5_bus_mass_fraction_mu0": float(rd[rd.mu == 0.0]["top5_bus_mass_fraction_triggered"].iloc[0]),
            "top5_bus_mass_fraction_mu1": float(rd[rd.mu == 1.0]["top5_bus_mass_fraction_triggered"].iloc[0]),
            "D1_auroc_mu1": float(dd[(dd.mu == 1.0) & (dd.detector == "D1")]["roc_auc"].iloc[0]) if not dd[(dd.mu==1.0)&(dd.detector=="D1")].empty else float("nan"),
            "D3_auroc_mu1": float(dd[(dd.mu == 1.0) & (dd.detector == "D3")]["roc_auc"].iloc[0]) if not dd[(dd.mu==1.0)&(dd.detector=="D3")].empty else float("nan"),
        }
    with open(OUT_DIR / "structural_findings.json", "w") as f:
        json.dump(findings, f, indent=2)
    return findings


if __name__ == "__main__":
    g_df = step1_grid_comparison()
    r_df = step2_residual_and_dilution_analysis()
    d_df = step3_detector_level_auroc()
    dr_df = step4_attack_behavior_analysis()
    findings = step5_structural_synthesis(g_df, r_df, d_df, dr_df)
    print(json.dumps(findings, indent=2))
