"""Convergence + aggregation-stability diagnostics from the per-round history:
rounds-to-plateau, weight-update-norm decay, cross-client loss dispersion."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
FEDERATED_DIR = ROOT / "reports" / "federated"
OUT_DIR = ROOT / "reports" / "phase3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]


def analyze(grid: str) -> dict:
    with open(FEDERATED_DIR / f"{grid}_federated_history.json") as f:
        hist = json.load(f)

    val_total = np.array([h["global_val_total"] for h in hist])
    update_norm = np.array([h["weight_update_norm"] for h in hist])
    client_losses = np.array([h["client_final_losses"] for h in hist])  # (rounds, n_clients)
    client_dispersion = client_losses.std(axis=1)  # cross-client agreement per round

    # rounds-to-plateau: first round where val_total is within 5% of its final value
    final_val = val_total[-1]
    threshold = final_val * 1.05
    plateau_round = int(np.argmax(val_total <= threshold)) if np.any(val_total <= threshold) else len(val_total)

    result = {
        "grid": grid,
        "total_rounds": len(hist),
        "rounds_to_plateau": plateau_round,
        "final_val_total": float(final_val),
        "final_update_norm": float(update_norm[-1]),
        "update_norm_reduction_x": float(update_norm[0] / max(update_norm[-1], 1e-9)),
        "final_client_dispersion": float(client_dispersion[-1]),
        "mean_client_dispersion": float(client_dispersion.mean()),
        "monotonic_improvement_fraction": float(np.mean(np.diff(val_total) <= 0)),
    }
    print(f"[{grid}] plateau@round {plateau_round}/{len(hist)}, "
          f"update_norm shrank {result['update_norm_reduction_x']:.1f}x, "
          f"final cross-client dispersion={result['final_client_dispersion']:.5f}, "
          f"{result['monotonic_improvement_fraction']*100:.0f}% of rounds improved val loss")
    return result


if __name__ == "__main__":
    out = {grid: analyze(grid) for grid in GRIDS}
    with open(OUT_DIR / "convergence_analysis.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {OUT_DIR / 'convergence_analysis.json'}")
