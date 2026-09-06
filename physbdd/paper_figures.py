"""
Phase 6.4 — Paper Figures.

Consolidates publication-quality figures into `visualizations/paper_figures/`
(the convention every prior phase has used for its headline figures — kept
for consistency rather than starting a separate `Paper_Figures/` tree).
Most required categories (ROC, PR, Residual, PFIS, Dashboard) already exist
from Phase 5/6; this module (a) generates the one genuinely new figure --
the system architecture diagram -- and (b) copies the best existing
per-category figure for each grid into the paper-figures folder with clear
`fig_phase6_*` naming, plus an index.
"""
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIG_DIR = ROOT / "visualizations" / "physbdd"
PAPER_DIR = ROOT / "visualizations" / "paper_figures"
PAPER_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]

STAGE_COLOR = "#2E4F8A"
DETECTOR_COLOR = "#B0670C"
DECISION_COLOR = "#1B7A4A"


def box(ax, xy, w, h, text, color, fontsize=9):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                 fc=color, ec="none", alpha=0.15))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                 fc="none", ec=color, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=color, fontweight="bold")


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, color="#555555", lw=1.3))


def architecture_diagram():
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 22)
    ax.axis("off")

    box(ax, (1, 20), 8, 1.3, "Federated PINN Digital Twin (Phase 3)\n5 clients, FedAvg", STAGE_COLOR)
    arrow(ax, (5, 20), (5, 19.2))
    box(ax, (1, 17.8), 8, 1.3, "Backdoor Attack (Phase 4)\n1 malicious client, trigger-gated", DETECTOR_COLOR)
    arrow(ax, (5, 17.8), (5, 17))
    box(ax, (1, 15.6), 8, 1.2, "Poisoned Global Model (final checkpoint)", DETECTOR_COLOR)
    arrow(ax, (5, 15.6), (5, 14.8))

    box(ax, (0.5, 13), 9, 1.5, "PhysBDD (Phase 5) -- ground-truth-free, model + physics equations only", STAGE_COLOR, 10)
    arrow(ax, (5, 13), (5, 12.2))

    labels = ["D1\nResidual", "D2\nSTRIP", "D3\nKirchhoff+Grad", "D4\nTrigger Scan"]
    xs = [0.7, 3.05, 5.4, 7.75]
    for x, lbl in zip(xs, labels):
        box(ax, (x, 10.6), 1.85, 1.4, lbl, DETECTOR_COLOR, 8)
        arrow(ax, (x + 0.925, 10.6), (5, 9.4))

    box(ax, (2.5, 8), 5, 1.2, "PFIS -- fused integrity score", STAGE_COLOR)
    arrow(ax, (5, 8), (5, 7.2))
    box(ax, (2.5, 5.8), 5, 1.2, "Integrity Certificate\nTRUSTED / SUSPICIOUS / POISONED", DECISION_COLOR)
    arrow(ax, (5, 5.8), (5, 5))
    box(ax, (1.5, 3.6), 7, 1.2, "Evaluation (Phase 5.8) vs. Classical BDD\n+ N-1 FP audit, ablation (Phase 6)", DECISION_COLOR, 9)

    ax.text(5, 1.5, "test_trigger_mask used ONLY in evaluation scoring,\nnever inside D1-D4 / PFIS / Certificate",
            ha="center", fontsize=8, style="italic", color="#555555")

    fig.suptitle("PhysBDD System Architecture", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig_phase6_architecture.png", bbox_inches="tight", dpi=160)
    plt.close(fig)


def copy_best(src_name_fn, dest_name):
    for grid in GRIDS:
        src = FIG_DIR / src_name_fn(grid)
        if src.exists():
            shutil.copy(src, PAPER_DIR / dest_name(grid))


if __name__ == "__main__":
    architecture_diagram()
    copy_best(lambda g: f"eval_roc_pr_{g}.png", lambda g: f"fig_phase6_roc_pr_{g}.png")
    copy_best(lambda g: f"d1_distribution_{g}.png", lambda g: f"fig_phase6_residual_{g}.png")
    copy_best(lambda g: f"pfis_{g}.png", lambda g: f"fig_phase6_pfis_{g}.png")
    # dashboard already present from Phase 5.7 as fig_phase5_certificate_dashboard.png
    print(f"saved -> {PAPER_DIR}")
