"""
v2 Phase E -- reference-free certificate calibration (E1 + E2), inference-
only, reusing Phase D's already-computed per-sample D1 scores
(reports/v2_phase_d_detectors/{grid}_pooled_scores.csv) and each run's own
metrics.json for ground truth (ASR) -- zero new model forward passes.

The guide proposes three reference-free calibration sources (E1):
  1. Early-checkpoint self-reference (round-10 snapshot). NOT BUILT: the
     B5/B5+B3/Phase-C drivers only save a final checkpoint by design (to
     keep those experiments cheap); no round-10 snapshot exists for the
     real-attack population. Stated as an open item, not fabricated.
  2. Historical-window (calibrate on the first 60% of the operating-
     condition record, score the last 40%). BUILT below -- this needs
     only the already-saved per-sample D1 array, split by sample index.
  3. Physics-absolute (tau from the solver's own convergence tolerance,
     no learned reference at all). CHECKED, NOT USED AS-IS: pandapower's
     runpp default tolerance_mva=1e-8 is an absolute MW mismatch bound at
     convergence, not directly comparable to D1 (a squared, per-unit,
     multi-bus-summed residual) without a unit reformulation this pass
     does not attempt -- using 1e-8 literally would flag ~100% of samples
     (real D1 values across this project run ~1e-3 to 1e-1). Stated
     honestly as not directly applicable rather than forced.

E2 (distribution-shift certificate): replaces the clean-TWIN-calibrated
tau1 (physbdd/certificate.py's actual production logic, UNCHANGED, still
what's deployed) with the historical-window self-calibrated tau, keeping
the SAME flagged-rate threshold constants (0.08/0.12) and D4-coherence
rule -- only the calibration SOURCE changes, not the certificate's
decision logic, matching this project's established discipline of never
touching physbdd/certificate.py itself.

Ground truth proxy for Gate E (since no 30-clean/30-poisoned model
population exists -- see PHASE_E_REPORT.md): a checkpoint counts as
"behaviorally poisoned" if its own recorded test ASR > 0.3 (the same
floor Gate B/C already use), "defended/clean-like" otherwise. This is a
PROXY on provenance+behavior, not the guide's literal model-population
definition -- stated explicitly, not conflated with it.

CLI: python v2/phase_e_calibration/reference_free_certificate.py
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.certificate import FLAGGED_RATE_TRUSTED_MAX, FLAGGED_RATE_POISONED_MIN, MIN_D4_IOU_FOR_POISONED  # noqa: E402

PHASE_D_DIR = ROOT / "reports" / "v2_phase_d_detectors"
PHASE5_DIR = ROOT / "reports" / "phase5"
OUT_DIR = ROOT / "reports" / "v2_phase_e_calibration"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]

RUN_METRICS_GLOBS = {
    "v2_phase_b_repair": ROOT / "reports" / "v2_phase_b_repair" / "runs",
    "v2_phase_c_defenses": ROOT / "reports" / "v2_phase_c_defenses" / "runs",
}


def _find_asr(run_id: str) -> float | None:
    """Pull this run's own recorded test ASR from whichever experiment
    produced it (B5/B5+B3 use asr_test_final_soft; B2/B3 use asr_final via
    a differently-shaped metrics.json; Phase C uses asr_test_final_soft)."""
    for base in RUN_METRICS_GLOBS.values():
        p = base / run_id / "metrics.json"
        if p.exists():
            m = json.loads(p.read_text())
            for key in ("asr_test_final_soft", "asr_test_final", "asr_final"):
                if key in m and m[key] is not None:
                    return float(m[key])
    return None


def historical_window_certificate(df: pd.DataFrame, d4_coherent: bool) -> dict:
    df = df.sort_values("sample_idx")
    n = len(df)
    split = int(n * 0.6)
    calib, scored = df.iloc[:split], df.iloc[split:]
    tau_self = float(np.quantile(calib["D1"], 0.95))
    flagged_rate = float((scored["D1"] > tau_self).mean())

    if flagged_rate < FLAGGED_RATE_TRUSTED_MAX:
        status = "TRUSTED"
    elif flagged_rate >= FLAGGED_RATE_POISONED_MIN and d4_coherent:
        status = "POISONED"
    else:
        status = "SUSPICIOUS"
    return {"tau_self": tau_self, "flagged_rate": flagged_rate, "status": status, "n_calib": split, "n_scored": n - split}


def main():
    d4_summaries = {}
    for g in GRIDS:
        with open(PHASE5_DIR / f"{g}_d4_summary.json") as f:
            s = json.load(f)
        d4_summaries[g] = s["recovered_scale_range"] is not None and s["dim_iou"] > MIN_D4_IOU_FOR_POISONED

    rows = []
    for csv_path in sorted(glob.glob(str(PHASE_D_DIR / "*_pooled_scores.csv"))):
        pooled = pd.read_csv(csv_path)
        for run_id, df in pooled.groupby("run_id"):
            grid = df["grid"].iloc[0]
            cert = historical_window_certificate(df, d4_summaries[grid])
            asr = _find_asr(run_id)
            rows.append({"run_id": run_id, "grid": grid, "asr": asr, **cert})

    out = pd.DataFrame(rows).sort_values(["grid", "run_id"])
    out.to_csv(OUT_DIR / "reference_free_certificate_results.csv", index=False)

    # Gate E evaluation against the behavioral-ASR proxy
    gate_e = {}
    for grid in GRIDS:
        g = out[out["grid"] == grid]
        g_known = g[g["asr"].notna()]
        poisoned = g_known[g_known["asr"] > 0.3]
        clean_like = g_known[g_known["asr"] <= 0.3]
        poisoned_caught = float((poisoned["status"] == "POISONED").mean()) if len(poisoned) else float("nan")
        clean_trusted = float((clean_like["status"] == "TRUSTED").mean()) if len(clean_like) else float("nan")
        gate_e[grid] = {
            "n_poisoned_proxy": len(poisoned), "n_clean_like_proxy": len(clean_like),
            "pct_poisoned_caught_as_POISONED": poisoned_caught,
            "pct_clean_like_as_TRUSTED": clean_trusted,
            "gate_e_pass": (poisoned_caught >= 0.8 if poisoned_caught == poisoned_caught else None) and
                           (clean_trusted >= 0.95 if clean_trusted == clean_trusted else None),
        }
        print(f"[{grid}] n_poisoned_proxy={len(poisoned)} caught_as_POISONED={poisoned_caught} | "
              f"n_clean_like_proxy={len(clean_like)} as_TRUSTED={clean_trusted}")

    with open(OUT_DIR / "gate_e_summary.json", "w") as f:
        json.dump(gate_e, f, indent=2)
    print("PHASE E CALIBRATION COMPLETE")


if __name__ == "__main__":
    main()
