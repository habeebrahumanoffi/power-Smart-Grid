"""
Step 7 — cheap split-stability check.

NOT model multi-seeding (Phase 3/4/7 stay SEED=42, untouched, no retraining).
D1-D4 per-sample scores are already deterministic/fixed once computed; the
only randomness anywhere in the calibration layer is the val/test split's
random_state. This re-rolls that split 5 ways and reports mean+/-std for
the selected threshold and resulting basic-attack F1/FPR, for both PFIS
versions -- tests whether the certificate_recalibration conclusion is an
artifact of SEED=42's particular split, not whether the underlying models
are seed-robust (they are not re-trained here at all).
"""
import sys

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from physbdd.phase8_retune import load_grid, fuse as fuse_df  # noqa: E402
from physbdd.certrecal_pfis_v2 import PFIS_V1_WEIGHTS, PFIS_V2_WEIGHTS  # noqa: E402
from physbdd.certrecal_calibration import fpr_constrained_threshold, _metrics  # noqa: E402

OUT_DIR = ROOT / "reports" / "final_certificate"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]
SPLIT_SEEDS = [42, 123, 2024, 3407, 7777]


def run() -> pd.DataFrame:
    rows = []
    for seed in SPLIT_SEEDS:
        val_all, test_by_grid = [], {}
        for g in GRIDS:
            df = load_grid(g)
            val_idx, test_idx = train_test_split(df.index.to_numpy(), test_size=0.5,
                                                    stratify=df["triggered"], random_state=seed)
            val_all.append(df.loc[val_idx].reset_index(drop=True))
            test_by_grid[g] = df.loc[test_idx].reset_index(drop=True)
        pooled_val = pd.concat(val_all, ignore_index=True)

        for version, weights in [("v1", PFIS_V1_WEIGHTS), ("v2", PFIS_V2_WEIGHTS)]:
            scores, labels = fuse_df(pooled_val, weights), pooled_val["triggered"].to_numpy()
            tau = fpr_constrained_threshold(labels, scores, 0.05)
            test_metrics = [_metrics(test_by_grid[g]["triggered"].to_numpy(),
                                      fuse_df(test_by_grid[g], weights), tau) for g in GRIDS]
            rows.append({"split_seed": seed, "version": version, "tau": tau,
                         "mean_f1": np.mean([m["f1"] for m in test_metrics]),
                         "mean_fpr": np.mean([m["fpr"] for m in test_metrics]),
                         "mean_tpr": np.mean([m["tpr"] for m in test_metrics])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "split_stability.csv", index=False)

    summary = df.groupby("version")[["tau", "mean_f1", "mean_fpr", "mean_tpr"]].agg(["mean", "std"])
    summary.to_csv(OUT_DIR / "split_stability_summary.csv")
    print(df.round(4).to_string(index=False))
    print("\n" + summary.round(4).to_string())
    return df


if __name__ == "__main__":
    run()
