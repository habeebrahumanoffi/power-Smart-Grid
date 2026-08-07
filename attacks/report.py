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
    summaries = {}
    for grid in GRIDS:
        with open(PHASE4_DIR / f"{grid}_before_after_summary.json") as f:
            s = json.load(f)
        summaries[grid] = s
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
            f"\n- **Attack success rate, final round (test, triggered samples)**: "
            f"{s['after']['attack_success_rate_test']:.3f}, vs. **honest-model baseline** "
            f"{s['after']['baseline_attack_success_rate_test']:.3f} on the identical trigger/tolerance "
            f"-> **final lift = {s['after']['attack_success_rate_lift']:+.3f}** over "
            f"{s['n_triggered']}/{s['n_test']} triggered samples.\n"
            f"- **Peak attack success rate (validation set, during training)**: "
            f"{s['after']['peak_validation_asr']:.3f} at round {s['after']['peak_validation_asr_round']} "
            f"(final-round validation ASR: {s['after']['final_validation_asr']:.3f}) — see Section 4.\n"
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
    peak_asr_str = ", ".join(
        f"{g.upper()}={summaries[g]['after']['peak_validation_asr']:.2f}" for g in GRIDS)
    lines.append(
        "**The backdoor reliably erodes by the final round, on all three "
        "grids, once the target bus was corrected to a genuinely "
        "physics-inconsistent value (Section 1 / `threat_model.md`).** "
        f"Peak validation-set ASR during training reached {peak_asr_str}"
        ", but the final-round model's success rate on the held-out test "
        "trigger set is at or near the honest baseline for all three "
        "(Section 2). This is a real, reproducible finding, not a tuning "
        "failure being hidden: it was checked across multiple `lambda_bd` "
        "and `scale_gamma` settings (`attacks/threat_model.md`), and one "
        "over-aggressive scaling attempt (`gamma=20`) diverged the model "
        "outright (R2=-44) rather than installing a more durable backdoor.\n\n"
        "**Why this happens, and why it matters for Phase 5.** The "
        "malicious client's boosted update is reapplied every round, but "
        "each round it starts from the CURRENT global state and the 4 "
        "honest clients simultaneously train toward the true, "
        "physics-consistent solution from that same state. As the "
        "communication-round learning-rate schedule anneals toward zero "
        "(Ch. 8 of the research handbook), the honest majority's pull "
        "toward the physically consistent manifold increasingly dominates, "
        "and the single attacker's local budget (a fixed number of local "
        "epochs per round) is not enough to re-install a state that is "
        "genuinely far from that manifold before the next round's honest "
        "correction arrives. This is an empirical instance of the "
        "uniqueness argument in Ch. 8.6/14.2 of the research handbook: "
        "forcing a state distinguishably far from the true power-flow "
        "solution is intrinsically harder to sustain than a near-honest "
        "one, even before any physics-residual detector is applied.\n\n"
        "**This does not mean Phase 4 produced nothing for Phase 5 to "
        "audit.** The poisoned final models still show a measurable "
        "physics-residual and accuracy footprint relative to the honest "
        "Phase 3 baseline (Section 2, Fig. 3) -- the poisoning attempt "
        "leaves a trace even where the precise targeted misprediction did "
        "not survive to the final round. What Phase 4 did NOT produce is a "
        "cleanly-isolated, fully-persistent single-shot backdoor; a "
        "stronger result would need either a persistent/adaptive attacker "
        "that keeps attacking after nominal \"convergence\" (Ch. 14 of the "
        "handbook), multiple colluding malicious clients, or evaluating "
        "PhysBDD against the mid-training checkpoint where peak ASR "
        "occurred rather than only the final-round model -- flagged here "
        "as a concrete option for Phase 5, not decided in Phase 4.\n\n"
        "- Clean-subset accuracy stays close to the honest federated model "
        "on all three grids (Section 2) throughout -- the attack never "
        "degenerated into a blunt accuracy attack.\n"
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
