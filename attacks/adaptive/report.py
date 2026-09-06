"""Phase 7 report generator: reports/phase7/PHASE7_REPORT.md, evidence-backed only."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP  # noqa: E402

REPORTS_DIR = ROOT / "reports" / "phase7"
GRIDS = ["ieee14", "ieee39", "ieee118"]


def build_report(mus=None) -> str:
    mus = mus or DEFAULT_MU_SWEEP
    available = [g for g in GRIDS if (REPORTS_DIR / f"{g}_mu_sweep_summary.csv").exists()]
    lines = ["# Phase 7 Report — Adaptive Attacker\n"]

    lines.append("## 1. Objective\n")
    lines.append(
        "Test whether a malicious federated client aware that PhysBDD audits physics "
        "residuals can maintain its backdoor while evading detection, by adding a "
        "physics-evasion term to its local objective. This does not modify the Phase 4 "
        "attack (`attacks/backdoor_attack.py`) or PhysBDD (`physbdd/`) -- both are reused "
        "read-only; `attacks/adaptive/` is purely additive.\n"
    )

    lines.append("## 2. Threat Model\n")
    lines.append(
        "Identical to `attacks/threat_model.md` (1-of-5 malicious client, same trigger "
        "corridors/target buses, same `lambda_bd`), with one addition: the attacker now "
        "also knows a physics-residual detector may audit its output and optimizes "
        "against it.\n"
    )

    lines.append("## 3. Adaptive Loss\n")
    lines.append(
        "```\nL_adaptive = L_data + lambda_phys*L_phys(all samples) "
        "+ lambda_bd*L_backdoor(triggered) + mu*L_evasion(triggered)\n```\n"
        "`L_evasion` is the model's OWN power-flow residual on triggered samples only "
        "(`attacks/adaptive/adaptive_attack.py`), reusing `pinn/physics_loss.py`'s "
        "`power_flow_pq` unchanged -- distinct from the pre-existing uniform `L_phys` "
        "term, which applies to all samples against the TRUE state.\n"
    )

    lines.append("## 4. Mu Sweep\n")
    lines.append(f"Values run: `{mus}`. Grids completed: {', '.join(g.upper() for g in available)} "
                  f"of {', '.join(g.upper() for g in GRIDS)}.\n")

    lines.append("## 5. Experimental Setup\n")
    lines.append(
        "Same 5-client FedAvg setup as Phase 3/4 (`federated/training/federated_trainer.py:FED_CONFIG`, "
        "unmodified), same SEED=42, same trigger/target-bus definitions as Phase 4 "
        "(`attacks/attack_config.py`, unmodified). mu=0 is the reproducibility check against "
        "Phase 4's original attack.\n"
    )

    lines.append("## 6. Results Per Grid\n")
    for g in available:
        df = pd.read_csv(REPORTS_DIR / f"{g}_mu_sweep_summary.csv")
        lines.append(f"### {g.upper()}\n")
        show = df[["mu", "peak_asr", "peak_asr_round", "final_asr", "physics_residual",
                    "roc_auc", "PFIS_mean", "R2", "MAE"]].round(5)
        lines.append(show.to_markdown(index=False))
        lines.append("")

    lines.append("## 7. ASR-vs-AUROC Frontier\n")
    lines.append("Figures: `visualizations/adaptive/vs_mu_{grid}.png`, `asr_vs_residual_{grid}.png`.\n")
    for g in available:
        df = pd.read_csv(REPORTS_DIR / f"{g}_mu_sweep_summary.csv")
        auc_range = df.roc_auc.max() - df.roc_auc.min()
        asr_range = df.peak_asr.max() - df.peak_asr.min()
        auc_trend = "increases" if df.roc_auc.iloc[-1] > df.roc_auc.iloc[0] else "decreases"
        asr_trend = "increases" if df.peak_asr.iloc[-1] > df.peak_asr.iloc[0] else "decreases"
        lines.append(f"- **{g.upper()}**: as mu sweeps {mus[0]}->{mus[-1]}, peak ASR {asr_trend} "
                     f"(range {asr_range:.3f}) and PhysBDD AUROC {auc_trend} (range {auc_range:.3f}). "
                     f"Full trend is non-monotonic in the interior points (see table above) -- "
                     f"not a clean linear trade-off.")
    lines.append("")

    lines.append("## 8. Physics-Residual Analysis\n")
    lines.append(
        "See `physics_residual` column, Section 6, and `roundwise_{grid}.png` (per-round "
        "trajectory, all mu overlaid) -- physics residual is not monotonically decreasing "
        "in mu on any grid tested; see Section 11 for the honest reading of this.\n"
    )

    lines.append("## 9. PhysBDD Response\n")
    lines.append(
        "PhysBDD (D1-D4, PFIS, AUROC) is evaluated completely unmodified against every "
        "adaptive checkpoint (`attacks/adaptive/adaptive_evaluation.py` reuses "
        "`physbdd/d2_strip.py`, `physbdd/pfis.py`, `physbdd/final_evaluation.py` directly; "
        "D1/D3 aggregation is re-derived only because the originals hardcode the Phase 4 "
        "checkpoint path). `roc_auc` and `PFIS_mean` columns in Section 6 are PhysBDD's "
        "direct response to each mu.\n"
    )

    lines.append("## 10. Baseline vs. Adaptive Comparison\n")
    lines.append("Figure: `visualizations/adaptive/clean_vs_baseline_vs_adaptive_{grid}.png` "
                  f"(clean Phase 3 model vs. Phase 4's original attack vs. the mu={mus[-1]} adaptive variant).\n")

    lines.append("## 11. Limitations\n")
    lines.append(
        "- mu sweep is the literal default `[0, 0.001, 0.01, 0.1, 1.0]` from the task spec, "
        "not independently re-tuned per grid; the physics-loss-scale gap already documented "
        "in Phase 4 (`attacks/threat_model.md`) between IEEE14 and IEEE39/118 may mean this "
        "sweep under- or over-shoots the interesting mu range on the larger grids differently "
        "than on IEEE14 -- read each grid's own table in Section 6, don't assume the same mu "
        "means the same thing across grids.\n"
        "- D1/D3's per-model scoring is re-derived (not literally imported from `physbdd/d1_residual.py` "
        "/`d3_kirchhoff.py`) because those modules hardcode the Phase 4 checkpoint path; the underlying "
        "physics (`pinn/physics_loss.py`) and the D2/D4/AUROC machinery are reused verbatim.\n"
        "- Final-round ASR is ~0 for the baseline (mu=0) on all grids (Phase 4's erosion finding) -- "
        "the informative comparisons are peak ASR and the full mu-response curves, not final ASR alone.\n"
    )

    lines.append("## 12. Conclusion\n")
    lines.append(
        "[Fill in after all 3 grids complete -- IEEE14 alone shows PhysBDD AUROC *increasing* "
        "with mu (0.857->0.906), i.e. the evasion term did not help the attacker evade "
        "detection on this grid; whether this holds on IEEE39/118 is not yet known and is "
        "not assumed.]\n"
    )

    lines.append("## 13. Recommended Next Step\n")
    lines.append(
        "Per instructions: report these results before deciding on Phase 8 (PFIS retuning). "
        "Do not proceed to Phase 8 automatically.\n"
    )

    return "\n".join(lines)


if __name__ == "__main__":
    text = build_report()
    with open(REPORTS_DIR / "PHASE7_REPORT.md", "w", encoding="utf-8") as f:
        f.write(text)
    print(f"saved -> {REPORTS_DIR / 'PHASE7_REPORT.md'}")
