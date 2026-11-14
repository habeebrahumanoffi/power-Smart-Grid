"""
Stage 1.2 controls -- is a detector responding to the backdoor, or only to the
trigger REGION (high-load operating conditions that any model finds harder)?

(a) Sample-level: AUROC vs the trigger mask on the CLEAN Phase 3 model, against
    the same AUROC on each grid's valid backdoor (B5). Lift = backdoor - clean.
    D1/D3 clean values come from the noise-free rows of noise_robustness.csv.
(b) Direction of the DeLong comparison vs D1 (sign of the AUROC difference).
(c) Neural Cleanse localisation: rank of the true target bus (1 = cheapest bus
    to flip) for every checkpoint, with its recorded ASR and honest-corrected lift.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, OUT_DIR, GRIDS
sys.path.insert(0, str(ROOT))
from v2.phase_g_adaptive_stats.statistics_g4 import auroc  # noqa: E402

audit = pd.read_csv(OUT_DIR / "soft_asr_audit.csv")
noise = pd.read_csv(OUT_DIR / "noise_robustness.csv")
rows = []
for g in GRIDS:
    ms = pd.read_csv(OUT_DIR / f"model_side_scores_{g}.csv")
    for det in ["strip", "ac", "ss"]:
        clean = ms[ms.run_id == f"{g}_CLEAN"]
        bd = ms[ms.run_id == f"{g}_b5"]
        c, b = auroc(clean[det].to_numpy(), clean["trigger"].to_numpy()), auroc(bd[det].to_numpy(), bd["trigger"].to_numpy())
        rows.append(dict(grid=g, detector=det, clean_model_auroc=c, b5_backdoor_auroc=b, lift=b - c))
    for det, col in [("D1", "auroc_D1"), ("D3", "auroc_D3")]:
        n = noise[(noise.grid == g) & (noise.sigma == 0)]
        c = float(n[n.model == "clean"][col].iloc[0]); b = float(n[n.model == "b5_backdoor"][col].iloc[0])
        rows.append(dict(grid=g, detector=det, clean_model_auroc=c, b5_backdoor_auroc=b, lift=b - c))
ctrl = pd.DataFrame(rows)
ctrl.to_csv(OUT_DIR / "model_side_controls.csv", index=False)
print("=== (a) clean-model control: AUROC vs trigger mask ===")
print(ctrl.round(3).to_string(index=False))

mm = pd.read_csv(OUT_DIR / "model_side_model_level.csv")
a = audit[["run_id", "family", "offset", "lift_vs_honest"]].copy()
a["asr_reported"] = audit["asr_reported"]
loc = mm.merge(a, on="run_id", how="left")
loc.to_csv(OUT_DIR / "model_side_nc_localisation.csv", index=False)
print("\n=== (c) Neural Cleanse target-bus rank (1 = cheapest to flip), all models ===")
for g in GRIDS:
    x = loc[loc.grid == g].sort_values("nc_target_rank")
    n_bus = {"ieee14": 14, "ieee39": 39, "ieee118": 118}[g]
    print(f"\n{g} (n_bus={n_bus})")
    print(x[["run_id", "family", "offset", "asr_reported", "lift_vs_honest", "nc_target_rank", "nc_anomaly_index"]]
          .round(3).to_string(index=False))
