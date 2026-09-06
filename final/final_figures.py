"""
Phase 10, Step 7 — Final Figures.

Curates (copies, does not re-render) the best-fit ALREADY-VALIDATED figure
per required topic from each phase's own visualizations/ output. No new
matplotlib rendering except where no adequate existing figure covers the
topic (none needed here -- all 13 topics are already covered by validated
prior-phase figures). Consistent styling was already enforced per-phase;
this step's job is curation and clear final numbering, not re-design.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
VIZ = ROOT / "visualizations"
OUT_DIR = VIZ / "final_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# (final name, source path, one-line source note)
FIGURES = [
    ("fig01_system_architecture.png", "paper_figures/fig_phase6_architecture.png", "Phase 6.4"),
    ("fig02_rf_svr_pinn_comparison.png", "paper_figures/fig_phase1_metrics_comparison.png", "Phase 1"),
    ("fig03_centralized_vs_federated_ieee14.png", "federated/centralized_vs_federated_convergence_ieee14.png", "Phase 3"),
    ("fig04_attack_behavior_ieee14.png", "attack/fig2_global_accuracy_ieee14.png", "Phase 4"),
    ("fig05_adaptive_asr_vs_auroc_ieee14.png", "adaptive/vs_mu_ieee14.png", "Phase 7"),
    ("fig06_d1_d4_ablation.png", "physbdd/ablation_comparison.png", "Phase 6.2"),
    ("fig07_original_vs_retuned_pfis.png", "phase8/original_vs_retuned_bars.png", "Phase 8"),
    ("fig08_ieee14_39_118_comparison.png", "phase9/grid_comparison_summary.png", "Phase 9"),
    ("fig09_final_roc_pr_ieee14.png", "paper_figures/fig_phase6_roc_pr_ieee14.png", "Phase 6.4"),
    ("fig10_original_vs_retuned_roc_pr.png", "phase8/roc_pr_curves.png", "Phase 8"),
    ("fig11_physics_residual_dilution.png", "phase9/residual_dilution.png", "Phase 9"),
    ("fig12_runtime_overhead.png", "physbdd/runtime_analysis.png", "Phase 6.3"),
    ("fig13_ieee118_phase9_result.png", "phase9/original_vs_retuned_vs_improved.png", "Phase 9"),
]


def curate():
    manifest = []
    for final_name, rel_src, note in FIGURES:
        src = VIZ / rel_src
        dst = OUT_DIR / final_name
        if not src.exists():
            print(f"  [MISSING] {src}")
            manifest.append({"figure": final_name, "source": str(rel_src), "note": note, "found": False})
            continue
        shutil.copy2(src, dst)
        manifest.append({"figure": final_name, "source": str(rel_src), "note": note, "found": True})
        print(f"  [OK] {final_name} <- {rel_src}")

    import json
    with open(ROOT / "reports" / "final" / "figures_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    n_found = sum(m["found"] for m in manifest)
    print(f"\n{n_found}/{len(manifest)} final figures curated -> {OUT_DIR}")
    return manifest


if __name__ == "__main__":
    curate()
