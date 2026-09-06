"""Phase 9 report generator: reports/phase9/PHASE9_REPORT.md."""
import json
import sys

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "reports" / "phase9"
GRIDS = ["ieee14", "ieee39", "ieee118"]


def build_report() -> str:
    with open(OUT_DIR / "structural_findings.json") as f:
        findings = json.load(f)
    with open(OUT_DIR / "ieee118_selected_weights.json") as f:
        sel = json.load(f)
    grid_df = pd.read_csv(OUT_DIR / "grid_comparison.csv")
    resid_df = pd.read_csv(OUT_DIR / "residual_dilution_analysis.csv")
    det_df = pd.read_csv(OUT_DIR / "detector_level_auroc.csv")
    ieee118_test = pd.read_csv(OUT_DIR / "ieee118_test_split_comparison.csv")
    ieee118_gen = pd.read_csv(OUT_DIR / "ieee118_phase7_generalization.csv")
    w = sel["weights"]

    L = ["# Phase 9 Report — IEEE118 Security Gap Investigation\n"]

    L.append("## 1. Research Question\n")
    L.append("Why does the physics-aware adaptive attacker (Phase 7) defeat PhysBDD on IEEE118 "
              "(AUROC->chance, 0.497) while the same defense stays effective on IEEE14 and IEEE39?\n")

    L.append("## 2. Motivation\n")
    L.append("Phase 8's global PFIS retuning (Drop D2) improved macro AUROC and every individual grid, but "
              "only nudged IEEE118's mu=1.0 case from 0.497 to 0.511 -- still near chance. This phase "
              "investigates the mechanism before attempting any further fix, per instruction not to run "
              "another blind global weight search.\n")

    L.append("## 3. Experimental Setup\n")
    L.append("Pure post-hoc analysis of already-computed Phase 7/8 artifacts wherever possible (no retraining): "
              "`reports/phase7/*` (per-round history, per-sample predictions, mu-sweep summaries), "
              "`reports/phase8/*` (retuned-weight robustness check). New computation is limited to "
              "inference-only forward passes on Phase 7's already-trained checkpoints (`physbdd/phase8_phase7_check.py`, "
              "reused unmodified) to get per-detector (not just fused-PFIS) AUROC. `test_trigger_mask` used only "
              "as evaluation labels, never inside a detector. SEED=42 throughout.\n")

    L.append("## 4. IEEE14 vs. IEEE39 vs. IEEE118 Comparison\n")
    show_cols = ["grid", "n_bus", "mu", "peak_asr", "physics_residual", "roc_auc", "retuned_pfis_auc", "R2"]
    L.append(grid_df[show_cols].round(4).to_markdown(index=False))
    L.append("")

    L.append("## 5. Detector-Level Analysis\n")
    L.append("Per-detector (not fused) AUROC at the strongest attack setting (mu=1.0):\n")
    mu1_det = det_df[det_df.mu == 1.0][["grid", "detector", "roc_auc", "tpr", "fpr"]]
    L.append(mu1_det.round(4).to_markdown(index=False))
    L.append("\n**Key finding: D4 (trigger-recovery scan) is anti-correlated with true triggers on IEEE118 "
              f"specifically** (AUROC {findings['ieee118']['D1_auroc_mu1']:.3f} for D1 vs. D4 AUROC below 0.5), "
              "confirmed on TWO independent datasets: Phase 7's adaptive checkpoints (this table) and Phase 8's "
              "held-out Phase-5-baseline-attack test split (`reports/phase8/per_grid_test_metrics.csv`: "
              "D4_alone/ieee118 = 0.416). D4's AUROC is identical across all mu values because D4 is data-only "
              "and model-independent -- it does not vary with the attacker's evasion strength, it is simply weak "
              "(inverted) on this grid's data.\n")

    L.append("## 6. Physics-Residual Analysis\n")
    L.append("Triggered vs. clean per-sample residual, and a bus-concentration metric (fraction of total "
              "per-sample residual mass sitting in the top-5 buses, on triggered samples -- the same K=5 D3's "
              "own aggregation already uses):\n")
    L.append(resid_df[["grid", "mu", "n_bus", "triggered_mean", "clean_mean", "top5_bus_mass_fraction_triggered"]]
              .round(4).to_markdown(index=False))
    L.append(f"\nAt mu=0 (baseline attack), top-5-bus mass fraction is "
              f"{findings['ieee14']['top5_bus_mass_fraction_mu0']:.1%} on IEEE14 (14 buses), "
              f"{findings['ieee39']['top5_bus_mass_fraction_mu0']:.1%} on IEEE39 (39 buses), and only "
              f"{findings['ieee118']['top5_bus_mass_fraction_mu0']:.1%} on IEEE118 (118 buses) -- the fixed "
              "K=5 aggregation D1/D3 rely on captures a shrinking share of the true signal as grid size grows. "
              "At mu=1.0, IEEE118's fraction drops further to "
              f"{findings['ieee118']['top5_bus_mass_fraction_mu1']:.1%}, showing the adaptive attacker spreads "
              "its footprint even wider under evasion pressure, compounding the dilution.\n")

    L.append("## 7. Adaptive-Attacker Analysis\n")
    drift = pd.read_csv(OUT_DIR / "attack_drift_analysis.csv")
    L.append(drift.round(4).to_markdown(index=False))
    L.append("\nModel-drift (weight-update norm) does not show a clean monotonic pattern with mu on any grid -- "
              "consistent with Phase 7's own finding that mu's effect is non-monotonic in the interior. No "
              "causal claim is made beyond what these two tables show directly.\n")

    L.append("## 8. Root-Cause Evidence (Summary)\n")
    L.append("Two independent, convergent mechanisms, both measured directly rather than assumed:\n\n"
              "1. **Residual dilution**: IEEE118 has 118 buses vs. 14/39; a fixed top-5-bus aggregation (D1's "
              "implicit scope, D3's explicit `TOP_K_BUSES=5`) captures a much smaller fraction of the true "
              "residual signal on larger grids (94%->63%->27% at mu=0 for IEEE14/39/118), and this fraction "
              "shrinks further under the adaptive attacker specifically on IEEE118.\n"
              "2. **D4 failure mode**: D4 (trigger-recovery scan) is measurably anti-correlated with true "
              "triggers on IEEE118 (AUROC<0.5, confirmed on two disjoint datasets), yet Phase 8's global "
              "retuning *increased* D4's fusion weight (0.20->0.25) because D4 is IEEE14's strongest individual "
              "detector (AUROC 0.891) -- a weight change that helps IEEE14 while actively working against "
              "IEEE118.\n")

    L.append("## 9. Justified Improvement Tested\n")
    L.append(f"**IEEE118-specific PFIS weights** (per-grid, not global): drop both D2 (Phase 8's finding) and "
              f"D4 (this phase's finding), redistributing proportionally to D1:D3's original 0.35:0.25 ratio: "
              f"`PFIS_ieee118 = {w['D1']:.4f}*D1 + {w['D3']:.4f}*D3` (D2=D4=0). Candidate set was 3 small, "
              "hypothesis-motivated variants (drop D2+D4 fully / down-weight D4 to 0.05 / equal D1-D3), not "
              "another blind cross-grid search. Selected using ONLY IEEE118's Phase-5 baseline-attack "
              "validation split (same split discipline as Phase 8); IEEE14/39 continue using Phase 8's existing "
              "global Drop_D2 weights, untouched -- this is additive, not a replacement.\n")

    L.append("## 10. Before/After Results\n")
    L.append("### IEEE118, held-out Phase-5 test split (calibration-adjacent check)\n")
    L.append(ieee118_test[["method", "roc_auc", "pr_auc", "f1"]].round(4).to_markdown(index=False))
    L.append("\n### IEEE118, out-of-sample generalization to Phase 7's adaptive mu-sweep "
              "(weights never saw this data during selection)\n")
    pivot = ieee118_gen.pivot(index="mu", columns="method", values="roc_auc").round(4)
    L.append(pivot.to_markdown())
    L.append(f"\nIEEE118-specific weights beat both Original_PFIS and Phase 8's Global_Retuned on **all 5 mu "
              f"values**, including mu=1.0 "
              f"({ieee118_gen[(ieee118_gen.method.str.startswith('IEEE118')) & (ieee118_gen.mu==1.0)].roc_auc.values[0]:.3f} "
              f"vs. Original {ieee118_gen[(ieee118_gen.method=='Original_PFIS') & (ieee118_gen.mu==1.0)].roc_auc.values[0]:.3f} "
              f"vs. Global-Retuned {ieee118_gen[(ieee118_gen.method=='Global_Retuned_Drop_D2') & (ieee118_gen.mu==1.0)].roc_auc.values[0]:.3f}) "
              "-- a genuine, out-of-sample improvement, though mu=1.0 is still only modestly above chance "
              "(0.55), not fully resolved.\n"
              "\nIEEE14/IEEE39 are unaffected by construction: this is a per-grid weight applied only when "
              "grid==\"ieee118\"; their numbers remain exactly Phase 8's Global_Retuned_Drop_D2 results.\n")

    L.append("## 11. Limitations\n")
    L.append("- The IEEE118-specific fix improves but does not solve mu=1.0 (0.55 AUROC, well short of the "
              "0.86-0.91 seen on IEEE14) -- residual dilution and D4's failure mode are not the ONLY factors; "
              "some structural gap remains unexplained.\n"
              "- D4's anti-correlation on IEEE118 is measured, not explained at the mechanism level (e.g. "
              "whether it's a calibration artifact of `physbdd/d4_trigger_recovery.py`'s trigger-region scan on "
              "a 118-bus feature space, or a more fundamental limitation) -- flagged for a possible dedicated "
              "D4 investigation, not resolved here (D4's implementation was correctly left unmodified per "
              "constraints).\n"
              "- Bus-concentration (top-5-bus mass fraction) is a proxy for dilution, not a proof; a rigorous "
              "causal claim would need a controlled grid-size sweep, which is out of scope.\n"
              "- IEEE118's val/test split (Phase 8's existing split, reused) is small (~187-188 samples per "
              "half, ~21 triggered) -- the IEEE118-specific weight selection carries real sampling noise, "
              "though the out-of-sample Phase 7 generalization check (Section 10) partially mitigates this "
              "concern since it's independent data.\n")

    L.append("## 12. Final Conclusion\n")
    L.append("The IEEE118 gap has two convergent, evidence-backed causes: (1) fixed top-K bus aggregation "
              "dilutes signal on larger grids, worsened by the adaptive attacker spreading its footprint "
              "further; (2) D4 is anti-correlated with true triggers on IEEE118 specifically, and Phase 8's "
              "global retuning inadvertently increased D4's weight because it helps IEEE14. A minimal, "
              "evidence-justified per-grid fix (drop D2+D4 for IEEE118 only) improves AUROC on all 5 Phase 7 mu "
              "values out-of-sample, including the worst case (0.497->0.550 at mu=1.0), without touching "
              "IEEE14/39. This is a genuine, measured improvement -- but it is **not** a full resolution: "
              "IEEE118 remains the weakest-defended grid, and 0.55 AUROC at the strongest adaptive attack is "
              "still a real, unresolved security gap worth further work if the project continues in this "
              "direction.\n")

    return "\n".join(L)


if __name__ == "__main__":
    text = build_report()
    with open(OUT_DIR / "PHASE9_REPORT.md", "w", encoding="utf-8") as f:
        f.write(text)
    print(f"saved -> {OUT_DIR / 'PHASE9_REPORT.md'}")
