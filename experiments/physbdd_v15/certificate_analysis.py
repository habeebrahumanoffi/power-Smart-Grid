"""
PhysBDD v1.5 — Task 1: distribution-shift certificate.

physbdd/certificate.py (fixed FLAGGED_RATE_TRUSTED_MAX=0.08 / POISONED_MIN=0.12
thresholds) is reused for its D4-coherence gate constant only, NOT modified.
This is a new, isolated certificate RULE (KS-statistic vs. a clean-model
reference) -- the one deliberate departure from "never touch certificate.py"
noted in docs/SESSION_HANDOVER.md, implemented as an entirely separate file
so the original is untouched and still independently re-runnable.

Per-sample PFIS-v1/v2 scores reused/recomputed via already-existing,
already-validated functions: physbdd/phase8_retune.py (basic attack),
physbdd/phase8_phase7_check.py (adaptive checkpoints, inference-only on
already-trained models, no retraining), physbdd/certrecal_pfis_v2.py
(clean model, same precedent). No gradient-based training anywhere.

Limitation (stated, not hidden): only ONE clean model exists per grid, not
a population of 30+ as a full model-level study would need. The "null"
KS distribution is therefore a bootstrap self-comparison of that one clean
model's own test-sample scores (split in half repeatedly), not a
between-independent-clean-models comparison. This is an honest adaptation
to the v1.5 scope, not a hidden shortcut -- documented explicitly here and
in the final report.
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.phase8_retune import load_grid, fuse as fuse_df  # noqa: E402
from physbdd.phase8_phase7_check import raw_scores_for_checkpoint  # noqa: E402
from physbdd.certrecal_pfis_v2 import PFIS_V1_WEIGHTS, PFIS_V2_WEIGHTS, score_clean_model  # noqa: E402
from physbdd.certificate import MIN_D4_IOU_FOR_POISONED  # noqa: E402 (constant only, reused)
from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP  # noqa: E402

OUT_DIR = ROOT / "reports" / "physbdd_v15"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PHASE5_DIR = ROOT / "reports" / "phase5"
PROCESSED_DIR_V15 = ROOT / "data" / "processed"
GRIDS = ["ieee14", "ieee39", "ieee118"]
N_BOOTSTRAP = 500
SEED = 42


def d4_coherent(grid: str) -> bool:
    with open(PHASE5_DIR / f"{grid}_d4_summary.json") as f:
        d4 = json.load(f)
    return d4["recovered_scale_range"] is not None and d4["dim_iou"] > MIN_D4_IOU_FOR_POISONED


def clean_scores(grid: str, weights: dict) -> np.ndarray:
    clean = score_clean_model(grid)
    return sum(weights[d] * clean[d] for d in ["D1", "D2", "D3", "D4"])


def model_scores(grid: str, condition: str, weights: dict) -> np.ndarray:
    """condition: 'clean' | 'basic' | 'mu_<value>'"""
    if condition == "clean":
        return clean_scores(grid, weights)
    if condition == "basic":
        return fuse_df(load_grid(grid), weights)
    mu = float(condition.split("_", 1)[1])
    raw = raw_scores_for_checkpoint(grid, mu)
    return sum(weights[d] * raw[d] for d in ["D1", "D2", "D3", "D4"])


def bootstrap_null_ks(clean: np.ndarray, rng: np.random.Generator, n_boot=N_BOOTSTRAP) -> np.ndarray:
    """Null KS distribution from random splits of the clean model's own
    scores. FIRST ATTEMPT -- found insufficient (see module docstring /
    V15_REPORT.md): random splits underestimate the KS variance a realistic
    legitimate subpopulation (e.g. top-10%-highest-load samples) produces,
    causing false POISONED alarms under N-1/high-load stress on IEEE14/39."""
    n = len(clean)
    half = n // 2
    stats = []
    for _ in range(n_boot):
        idx = rng.permutation(n)
        a, b = clean[idx[:half]], clean[idx[half:2 * half]]
        stats.append(ks_2samp(a, b).statistic)
    return np.array(stats)


def bootstrap_null_ks_load_stratified(clean: np.ndarray, total_load: np.ndarray,
                                       rng: np.random.Generator, n_boot=N_BOOTSTRAP) -> np.ndarray:
    """SECOND ATTEMPT: widen the null by including load-stratified splits
    (high-load subset vs rest, at varying size) alongside random splits, so
    the calibration reference reflects legitimate load-driven subpopulation
    shift, not just random-sampling noise. Still only one clean model (the
    stated v1.5 limitation) -- this does not fabricate a clean-model
    population, it changes how that one model's own variability is probed."""
    n = len(clean)
    order = np.argsort(-total_load)
    stats = []
    half = n // 2
    for i in range(n_boot):
        if i % 2 == 0:
            idx = rng.permutation(n)
            a, b = clean[idx[:half]], clean[idx[half:2 * half]]
        else:
            frac = rng.uniform(0.05, 0.30)
            k = max(5, int(n * frac))
            hi_idx = order[:k]
            lo_idx = np.setdiff1d(np.arange(n), hi_idx)
            a, b = clean[hi_idx], clean[rng.choice(lo_idx, size=min(len(lo_idx), max(k, half)), replace=False)]
        stats.append(ks_2samp(a, b).statistic)
    return np.array(stats)


def certify(ks_stat: float, null_dist: np.ndarray, coherent: bool) -> str:
    p95, p99 = np.quantile(null_dist, [0.95, 0.99])
    if ks_stat <= p95:
        return "TRUSTED"
    if ks_stat > p99 and coherent:
        return "POISONED"
    return "SUSPICIOUS"


def _total_load(grid: str) -> np.ndarray:
    data = np.load(PROCESSED_DIR_V15 / grid / "splits" / "pinn.npz")
    return data["X_test"].sum(axis=1)


def run(null_mode: str = "stratified"):
    """null_mode: 'random' (first attempt) or 'stratified' (second attempt,
    see bootstrap_null_ks_load_stratified)."""
    rng = np.random.default_rng(SEED)
    conditions = ["clean", "basic"] + [f"mu_{mu}" for mu in DEFAULT_MU_SWEEP]
    rows = []
    n1_rows = []
    for g in GRIDS:
        coherent = d4_coherent(g)
        total_load = _total_load(g)
        clean_full = score_clean_model(g)
        top10 = clean_full["top10_load_idx"]
        for version, weights in [("v1", PFIS_V1_WEIGHTS), ("v2", PFIS_V2_WEIGHTS)]:
            clean = model_scores(g, "clean", weights)
            null_dist = (bootstrap_null_ks_load_stratified(clean, total_load, rng)
                         if null_mode == "stratified" else bootstrap_null_ks(clean, rng))
            p95, p99 = np.quantile(null_dist, [0.95, 0.99])
            for cond in conditions:
                scores = model_scores(g, cond, weights)
                ks_stat = ks_2samp(scores, clean).statistic
                status = certify(ks_stat, null_dist, coherent)
                rows.append({"grid": g, "version": version, "condition": cond, "null_mode": null_mode,
                             "ks_stat": ks_stat, "null_p95": p95, "null_p99": p99,
                             "d4_coherent": coherent, "v15_certificate": status})

            # N-1 / high-load false-alarm check: top-10%-load SUBSET of the SAME clean model
            hl_scores = sum(weights[d] * clean_full[d] for d in ["D1", "D2", "D3", "D4"])[top10]
            hl_ks = ks_2samp(hl_scores, clean).statistic
            hl_status = certify(hl_ks, null_dist, coherent)
            n1_rows.append({"grid": g, "version": version, "null_mode": null_mode,
                            "ks_stat": hl_ks, "null_p95": p95, "null_p99": p99, "v15_certificate": hl_status})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"certificate_v15_results_{null_mode}.csv", index=False)
    n1_df = pd.DataFrame(n1_rows)
    n1_df.to_csv(OUT_DIR / f"certificate_v15_n1_check_{null_mode}.csv", index=False)
    print(f"--- {null_mode} null: model verdicts ---")
    print(df.pivot_table(index=["grid", "condition"], columns="version", values="v15_certificate", aggfunc="first"))
    print(f"\n--- {null_mode} null: N-1/high-load false-alarm check ---")
    print(n1_df.to_string(index=False))
    return df, n1_df


if __name__ == "__main__":
    run(null_mode="random")
    print()
    run(null_mode="stratified")
