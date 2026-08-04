"""Run the full Phase 4 post-attack pipeline: evaluation, visualization,
validation gate, report. Assumes attacks/attack_pipeline.py has already
produced reports/phase4/<grid>_attack_* and attacks/checkpoints/<grid>_poisoned_*
for all three grids (and Phase 3's federated/ artifacts already exist)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from attacks.attack_evaluation import run_all as run_evaluation  # noqa: E402
from attacks.visualization import generate_all as generate_figures  # noqa: E402
from attacks.validation_gate import run_gate  # noqa: E402
from attacks.report import build_report  # noqa: E402

GRIDS = ["ieee14", "ieee39", "ieee118"]


def main():
    print("=" * 60, "\nEVALUATION\n", "=" * 60)
    run_evaluation()

    print("\n" + "=" * 60, "\nVISUALIZATION\n", "=" * 60)
    for grid in GRIDS:
        generate_figures(grid)

    print("\n" + "=" * 60, "\nVALIDATION GATE\n", "=" * 60)
    passed = run_gate()

    print("\n" + "=" * 60, "\nREPORT\n", "=" * 60)
    text = build_report()
    out_dir = ROOT / "reports" / "phase4"
    with open(out_dir / "PHASE4_REPORT.md", "w", encoding="utf-8") as f:
        f.write(text)
    print(f"saved -> {out_dir / 'PHASE4_REPORT.md'}")

    return passed


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
