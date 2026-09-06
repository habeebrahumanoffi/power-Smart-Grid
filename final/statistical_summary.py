"""
Phase 10, Step 6 — Statistical Analysis Summary.

Reuses evaluation/statistical_tests.py's ALREADY-COMPUTED Wilcoxon results
(Phase 1, unmodified, not rerun) -- the only place in this project where
per-sample paired data exists for a rigorous paired test (same test samples,
multiple models). Other cross-phase comparisons (Phase 7 mu-sweep, Phase 8/9
retuning) are single deterministic runs per configuration (SEED=42, no
repeated trials) -- honestly stated as NOT eligible for a paired significance
test, rather than computing one on invalid grounds.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "reports" / "final"


def build():
    p1_stats_path = ROOT / "reports" / "phase1" / "statistical_tests.json"
    with open(p1_stats_path) as f:
        p1_stats = json.load(f)

    lines = ["# Final Statistical Analysis\n"]
    lines.append("## Available: Phase 1 — PINN vs. RF/SVR (Wilcoxon signed-rank, paired)\n")
    lines.append("Reused directly from `reports/phase1/statistical_tests.json` (`evaluation/statistical_tests.py`, "
                  "not rerun). Valid because all three models were evaluated on the IDENTICAL held-out test "
                  "samples per grid, giving genuinely paired per-sample error/physics-residual arrays.\n")
    lines.append("| Grid | Baseline | Metric | p-value | PINN lower? | Interpretation |")
    lines.append("|---|---|---|---|---|---|")
    for grid, gres in p1_stats.items():
        for baseline, r in gres.items():
            for metric, pkey, lowkey in [("prediction error", "prediction_error_p_value", "pinn_lower_error"),
                                           ("physics residual", "physics_residual_p_value", "pinn_lower_physics_residual")]:
                p = r[pkey]
                sig = "p<0.05, significant" if p < 0.05 else "not significant"
                lines.append(f"| {grid} | {baseline} | {metric} | {p:.2e} | {r[lowkey]} | {sig} |")
    lines.append("\nPINN's lower prediction error AND lower physics residual vs. both RF and SVR is statistically "
                  "significant (p<1e-30 in every grid/baseline/metric combination) — not a close call.\n")

    lines.append("## Not available / not attempted, and why\n")
    lines.append("- **Phase 7 mu-sweep (adaptive attacker)**: each (grid, mu) is a single deterministic FedAvg run "
                  "(SEED=42 fixed, no repeated-seed trials) — there is no distribution across runs to test, so no "
                  "confidence interval or significance test is computed. Repeating each configuration under "
                  "multiple seeds would be required first; out of Phase 10's scope (would require retraining, "
                  "explicitly disallowed).\n"
                  "- **Phase 8/9 PFIS retuning (Original vs. Retuned AUROC)**: AUROC values are point estimates on "
                  "a single fixed test split per grid (375-450 samples, 42-61 positive). A DeLong test for "
                  "correlated ROC curves would be the statistically correct comparison (same samples, two scores) "
                  "but was not implemented in this project's `evaluation/` module and is not run here rather than "
                  "improvised without validation. The reported deltas (Section on Table 6/7) should be read as "
                  "consistent, reproducible point-estimate improvements across ALL 3 grids and all 15 Phase-7 "
                  "checkpoints (the consistency itself being the evidentiary strength), not as p-value-backed "
                  "significant results.\n"
                  "- **Cross-grid comparison (IEEE14 vs. 39 vs. 118)**: grids differ in sample count, bus count, "
                  "and topology — not paired in any statistical sense. Reported as descriptive comparison only "
                  "(Table 7, Table 9), never with a significance claim.\n")

    with open(OUT_DIR / "statistical_analysis_summary.md", "w") as f:
        f.write("\n".join(lines))
    print(f"saved -> {OUT_DIR / 'statistical_analysis_summary.md'}")


if __name__ == "__main__":
    build()
