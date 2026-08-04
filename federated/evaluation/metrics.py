"""Federated evaluation reuses Phase 1/2's metric definitions verbatim --
no separate metric implementation, so numbers are directly comparable."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import regression_report, split_vm_va, mae, rmse, r2_score, mape  # noqa: E402,F401
from pinn.evaluate import physics_residual_stats  # noqa: E402,F401
