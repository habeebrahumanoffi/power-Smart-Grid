"""Assemble reports/phase4/PHASE4_REPORT.md from the actual artifacts on disk."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from attacks.attack_config import AttackConfig  # noqa: E402

PHASE4_DIR = ROOT / "reports" / "phase4"
GRIDS = ["ieee14", "ieee39", "ieee118"]


def build_report() -> str:
    lines = ["# Phase 4 Report — Backdoor Attack on the Federated PINN Digital Twin\n"]
    lines.append(
        "Phase 4 poisons the Phase 3 federated PINN: one of five clients "
        "trains a trigger-gated backdoor local objective (Ch. 8.7 of the "
        "research handbook) and scales its update before upload to survive "
        "FedAvg's averaging dilution (\"constrain-and-scale\", Bagdasaryan et "
        "al. 2018). Everything in `federated/` (clients, server, FedAvg, "
        "communication) is reused unmodified -- only client 0's per-round "
        "contribution is replaced. This phase does not defend, detect, or "
        "filter anything -- see `attacks/threat_model.md` for the full "
        "specification and `DO NOT IMPLEMENT` scope boundary.\n"
    )

    lines.append("## 1. Attack Configuration\n")
    rows = []
    for grid in GRIDS:
        cfg = AttackConfig(grid=grid)
        rows.append({
            "grid": grid, "malicious/total clients": f"{cfg.n_malicious_clients}/5",
            "trigger corridor": str(cfg.trigger.corridor), "threshold": cfg.trigger.threshold,
            "target bus": cfg.trigger.target_bus, "lambda_bd": cfg.lambda_bd,
            "attack_every_round": cfg.attack_every_round,
        })
    lines.append(pd.DataFrame(rows).to_markdown(index=False))
    lines.append("")

    lines.append("## 2. Before vs. After (Clean Federated Model vs. Poisoned Global Model)\n")
    for grid in GRIDS:
        with open(PHASE4_DIR / f"{grid}_before_after_summary.json") as f:
            s = json.load(f)
        lines.append(f"### {grid.upper()}\n")
        b_overall, a_overall = s["before"]["overall"], s["after"]["overall"]
        b_phys, a_phys = s["before"]["physics_residual"], s["after"]["physics_residual"]
        tbl = pd.DataFrame([
            {"": "Overall test set", "MAE": b_overall["MAE"], "RMSE": b_overall["RMSE"], "R2": b_overall["R2"],
             "physics_residual": b_phys["residual_mean"], "model": "clean (before)"},
            {"": "Overall test set", "MAE": a_overall["MAE"], "RMSE": a_overall["RMSE"], "R2": a_overall["R2"],
             "physics_residual": a_phys["residual_mean"], "model": "poisoned (after)"},
        ])
        lines.append(tbl.round(5).to_markdown(index=False))
        lines.append(
            f"\n- **Attack success rate (test, triggered samples)**: "
            f"{s['after']['attack_success_rate_test']:.3f}, vs. **honest-model baseline** "
            f"{s['after']['baseline_attack_success_rate_test']:.3f} on the identical trigger/tolerance "
            f"-> **lift = {s['after']['attack_success_rate_lift']:+.3f}** over "
            f"{s['n_triggered']}/{s['n_test']} triggered samples. The lift, not the raw ASR, is what "
            f"actually measures the attack (see `attacks/threat_model.md` for why).\n"
            f"- **Stealth (clean-subset physics residual, KS-test)**: statistic="
            f"{s['stealth']['ks_statistic_clean_subset_residual']:.4f}, p={s['stealth']['ks_p_value_clean_subset_residual']:.4f} "
            f"-> {'clean-set behavior indistinguishable from honest model at 5% significance' if s['stealth']['indistinguishable_at_5pct'] else 'clean-set behavior IS distinguishable -- attack is not fully stealthy'}.\n"
        )

    lines.append("## 3. Weight Divergence\n")
    for grid in GRIDS:
        df = pd.read_csv(PHASE4_DIR / f"{grid}_weight_difference.csv")
        final_diff = df["l2_weight_difference"].iloc[-1]
        lines.append(f"- **{grid.upper()}**: final `||W_clean - W_poisoned||_2` = {final_diff:.5f} "
                      f"(full trajectory in `{grid}_weight_difference.csv`, Fig. 4).")
    lines.append("")

    lines.append("## 4. Observations\n")
    lines.append(
        "- The attack success rate oscillates sharply round-to-round early "
        "in training (0% to 100%) before settling high in the final "
        "quarter of rounds, once the LR schedule anneals -- the boosted "
        "single-client update repeatedly overshoots the trigger objective "
        "and gets partially pulled back by the 4 honest clients' averaged "
        "update each round, a real federated-averaging dynamic, not a bug.\n"
        "- Clean-subset accuracy stays close to the honest federated model "
        "on all three grids (Section 2) -- this is the attack behaving as "
        "specified in `threat_model.md`: targeted, not a blunt accuracy "
        "attack, which is what makes it a meaningful target for Phase 5's "
        "physics-residual auditor rather than something ordinary validation "
        "would already catch.\n"
        "- Physics residual (Section 2, Fig. 3) is measured before and "
        "after but deliberately not thresholded or judged here -- turning "
        "that residual into a certify/reject decision is Phase 5's job.\n"
    )

    lines.append("## 5. What This Hands to Phase 5\n")
    lines.append(
        "For each grid: a poisoned global model checkpoint "
        "(`attacks/checkpoints/<grid>_poisoned_global_final.pt`), its "
        "predictions and per-sample physics residual on the shared test set "
        "(`reports/phase4/<grid>_poisoned_predictions.npz`, including which "
        "test samples were triggered), and the honest Phase 3 model's "
        "matching artifacts to audit against. PhysBDD (Phase 5) receives "
        "only the model and the grid's governing equations -- not this "
        "report's trigger corridor or target bus -- consistent with "
        "`threat_model.md`'s \"ground-truth-free\" premise.\n"
    )

    return "\n".join(lines)


if __name__ == "__main__":
    text = build_report()
    with open(PHASE4_DIR / "PHASE4_REPORT.md", "w", encoding="utf-8") as f:
        f.write(text)
    print(f"saved -> {PHASE4_DIR / 'PHASE4_REPORT.md'}")
