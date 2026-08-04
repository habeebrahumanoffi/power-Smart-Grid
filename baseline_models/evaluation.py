"""Thin entrypoint: train + evaluate both classical baselines on every grid."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baseline_models.random_forest import train_and_evaluate as run_rf  # noqa: E402
from baseline_models.svm import train_and_evaluate as run_svr  # noqa: E402

GRIDS = ["ieee14", "ieee39", "ieee118"]


def run_all() -> dict:
    results = {"RandomForest": {}, "SVR": {}}
    for grid in GRIDS:
        results["RandomForest"][grid] = run_rf(grid)
        results["SVR"][grid] = run_svr(grid)
    return results


if __name__ == "__main__":
    run_all()
