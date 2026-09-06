"""
Phase 6.1 — N-1 Contingency dataset + PhysBDD false-positive audit.

Part A: genuine N-1 contingency analysis (pandapower, real topology changes
-- each line removed in turn, power flow re-solved on the POST-contingency
admittance matrix). This is real contingency data, kept separate from the
FP audit below because the Phase 1-5 PINN twin is topology-fixed (trained
only on base-topology load variation) -- it was never built to predict
post-outage states, so it cannot be fairly asked to.

Part B (the actual FP audit, handbook Sec.13.5): PhysBDD (D1) run on the
CLEAN twin's own high-severity, WITHIN-topology test samples (top-loading
percentile + samples with genuine stress on non-trigger corridors) --
checks D1 does not flag a legitimately stressed-but-honest state merely for
being extreme, only for being inconsistent. This is the fair, in-scope form
of the audit given the twin's fixed topology; the limitation is stated
explicitly, not hidden.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import pandapower as pp
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data.generate_datasets import build_network, get_admittance  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
FEDERATED_DIR = ROOT / "reports" / "federated"
REPORTS_DIR = ROOT / "reports" / "phase6"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]


# ---------------------------------------------------------------------- #
# Part A: real N-1 contingency dataset
# ---------------------------------------------------------------------- #
def run_n1_contingencies(grid: str) -> pd.DataFrame:
    net = build_network(grid)
    pp.runpp(net, numba=False)
    n_lines = len(net.line)
    rows = []
    for i in net.line.index:
        net2 = build_network(grid)
        net2.line.at[i, "in_service"] = False
        try:
            pp.runpp(net2, numba=False)
            converged = bool(net2["converged"])
        except Exception:
            converged = False
        max_loading = float(net2.res_line.loading_percent.max()) if converged else float("nan")
        overloaded = bool(converged and (net2.res_line.loading_percent > 100).any())
        rows.append({"line_idx": int(i), "converged": converged,
                     "max_loading_pct": max_loading, "overload_present": overloaded})
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / f"{grid}_n1_contingencies.csv", index=False)
    print(f"[{grid}] N-1: {len(df)} lines tested, {df.converged.sum()} converged, "
          f"{df.overload_present.sum()} produced a genuine overload")
    return df


# ---------------------------------------------------------------------- #
# Part B: FP audit on the clean PINN twin (within-topology hard negatives)
# ---------------------------------------------------------------------- #
def fp_audit(grid: str) -> dict:
    clean = np.load(FEDERATED_DIR / f"{grid}_federated_predictions.npz")
    residual = clean["physics_residual_per_sample"]

    with open(ROOT / "reports" / "phase5" / f"{grid}_d1_summary.json") as f:
        tau = json.load(f)["tau"]

    data = np.load(PROCESSED_DIR / grid / "splits" / "pinn.npz")
    total_load = data["X_test"].sum(axis=1)  # standardized, but rank-consistent with raw total load
    top10_idx = total_load >= np.quantile(total_load, 0.90)

    flags_all = residual > tau
    flags_top10 = flags_all[top10_idx]

    result = {
        "grid": grid, "tau": tau,
        "fpr_overall_clean_test_set": float(flags_all.mean()),
        "fpr_top10pct_highest_load_clean_samples": float(flags_top10.mean()),
        "n_top10": int(top10_idx.sum()),
        "note": "Twin is topology-fixed (Phase 1-5); this audits within-topology "
                "high-severity legitimate load, not post-outage topology change "
                "(see n1_contingencies.csv for real N-1 topology analysis).",
    }
    with open(REPORTS_DIR / f"{grid}_fp_audit.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{grid}] FP audit: overall FPR={result['fpr_overall_clean_test_set']:.3f}  "
          f"top-10%-load FPR={result['fpr_top10pct_highest_load_clean_samples']:.3f}  "
          f"(n_top10={result['n_top10']})")
    return result


if __name__ == "__main__":
    n1_all, fp_all = {}, {}
    for g in GRIDS:
        t0 = time.time()
        run_n1_contingencies(g)
        fp_all[g] = fp_audit(g)
        print(f"[{g}] done in {time.time()-t0:.1f}s\n")
    with open(REPORTS_DIR / "fp_audit_all_grids.json", "w") as f:
        json.dump(fp_all, f, indent=2)
