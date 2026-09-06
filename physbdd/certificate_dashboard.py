"""Phase 5.7 figure: integrity certificate dashboard, one panel per grid."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REPORTS_DIR = ROOT / "reports" / "phase5"
FIG_DIR = ROOT / "visualizations" / "physbdd"
FIG_PAPER = ROOT / "visualizations" / "paper_figures"
GRIDS = ["ieee14", "ieee39", "ieee118"]
STATUS_COLOR = {"TRUSTED": "#1B7A4A", "SUSPICIOUS": "#B0670C", "POISONED": "#A83232"}


def build_dashboard():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, grid in zip(axes, GRIDS):
        with open(REPORTS_DIR / f"{grid}_certificate.json") as f:
            cert = json.load(f)
        pfis_df = pd.read_csv(REPORTS_DIR / f"{grid}_pfis_scores.csv")

        ax.hist(pfis_df.PFIS, bins=25, color="#4C6B8A", alpha=0.8)
        ax.axvline(cert["tau_pfis"], color="k", ls="--", lw=1.3, label="tau")
        ax.set_title(f"{grid.upper()} — {cert['status']}", color=STATUS_COLOR[cert["status"]], fontweight="bold")
        ax.set_xlabel("PFIS")
        ax.text(0.98, 0.95, f"flagged: {cert['flagged_rate_overall']*100:.1f}%\nD4 coherent: {cert['d4_coherent_region_found']}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round", fc="white", ec=STATUS_COLOR[cert["status"]]))
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle("PhysBDD Integrity Certificate Dashboard", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "certificate_dashboard.png", bbox_inches="tight")
    FIG_PAPER.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PAPER / "fig_phase5_certificate_dashboard.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {FIG_DIR / 'certificate_dashboard.png'}")


if __name__ == "__main__":
    build_dashboard()
