"""Run the full Phase 3 post-training pipeline: evaluation, visualization,
validation gate, report. Assumes federated/training/federated_trainer.py has
already produced reports/federated/<grid>_federated_* for all three grids."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from federated.evaluation.centralized_vs_federated import compare  # noqa: E402
from federated.evaluation.convergence_analysis import analyze, GRIDS as EVAL_GRIDS  # noqa: E402
from federated.visualization.global_loss import plot_global_loss  # noqa: E402
from federated.visualization.client_loss import plot_client_loss  # noqa: E402
from federated.visualization.communication_rounds import plot_communication  # noqa: E402
from federated.visualization.convergence import plot_weight_update_norm, plot_centralized_vs_federated_curves  # noqa: E402
from federated.visualization.client_performance import plot_client_performance  # noqa: E402
from federated.visualization.physics_federated import plot_power_balance_heatmap, plot_residual_distribution  # noqa: E402
from federated.visualization.dashboard import build_dashboard  # noqa: E402
from federated.validation_gate import run_gate  # noqa: E402
from federated.phase3_report import build_report  # noqa: E402

GRIDS = ["ieee14", "ieee39", "ieee118"]


def main():
    print("=" * 60, "\nEVALUATION\n", "=" * 60)
    compare()
    import json
    conv = {g: analyze(g) for g in GRIDS}
    with open(ROOT / "reports" / "phase3" / "convergence_analysis.json", "w") as f:
        json.dump(conv, f, indent=2)

    print("\n" + "=" * 60, "\nVISUALIZATION\n", "=" * 60)
    for grid in GRIDS:
        plot_global_loss(grid)
        plot_client_loss(grid)
        plot_communication(grid)
        plot_weight_update_norm(grid)
        plot_centralized_vs_federated_curves(grid)
        try:
            plot_client_performance(grid)
        except FileNotFoundError:
            print(f"[{grid}] per-client final eval not available, skipping client_performance figure")
        plot_power_balance_heatmap(grid)
        plot_residual_distribution(grid)
        print(f"[{grid}] all figures done")
    build_dashboard()

    print("\n" + "=" * 60, "\nVALIDATION GATE\n", "=" * 60)
    passed = run_gate()

    print("\n" + "=" * 60, "\nREPORT\n", "=" * 60)
    text = build_report()
    out_dir = ROOT / "reports" / "phase3"
    with open(out_dir / "PHASE3_REPORT.md", "w", encoding="utf-8") as f:
        f.write(text)
    print(f"saved -> {out_dir / 'PHASE3_REPORT.md'}")

    return passed


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
