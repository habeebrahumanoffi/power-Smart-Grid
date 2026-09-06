"""
Phase 10, Step 1 — Final Method Registry.

Freezes the exact version/config/artifact-path of every method evaluated
across Phases 1-9. Pure bookkeeping -- no computation, no retraining.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "reports" / "final"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
GRIDS = ["ieee14", "ieee39", "ieee118"]

REGISTRY = {
    "1_RandomForest": {
        "grid": GRIDS, "seed": SEED, "checkpoint": "reports/baseline/{grid}_random_forest.joblib",
        "config": "sklearn RandomForestRegressor, default Phase-1 hyperparameters",
        "evaluation_split": "test (pinn.npz split, shared across all Phase-1 models)",
        "source_report": "reports/phase1/comparison_table.csv",
    },
    "2_SVR": {
        "grid": GRIDS, "seed": SEED, "checkpoint": "reports/baseline/{grid}_svr.joblib",
        "config": "sklearn SVR, default Phase-1 hyperparameters",
        "evaluation_split": "test", "source_report": "reports/phase1/comparison_table.csv",
    },
    "3_Centralized_PINN": {
        "grid": GRIDS, "seed": SEED, "checkpoint": "reports/pinn/{grid}_pinn_weights.pt",
        "config": "pinn/train_pinn.py:GRID_CONFIG (per-grid width/depth/lambda_phys, cosine LR, grad clip)",
        "evaluation_split": "test", "source_report": "reports/phase1/comparison_table.csv, reports/pinn/",
    },
    "4_Federated_PINN": {
        "grid": GRIDS, "seed": SEED, "checkpoint": "federated/checkpoints/{grid}_federated_global_final.pt",
        "config": "federated/training/federated_trainer.py:FED_CONFIG, FedAvg, 5 clients, 100 rounds",
        "evaluation_split": "shared test set", "source_report": "reports/federated/{grid}_federated_metrics.json",
    },
    "5_Poisoned_Federated_PINN": {
        "grid": GRIDS, "seed": SEED, "checkpoint": "attacks/checkpoints/{grid}_poisoned_global_final.pt",
        "config": "attacks/attack_config.py (DEFAULT_LAMBDA_BD, trigger corridor/target bus), 1-of-5 malicious client",
        "evaluation_split": "shared test set + triggered subset",
        "source_report": "reports/phase4/{grid}_attack_metrics.json",
    },
    "6_Original_PhysBDD": {
        "grid": GRIDS, "seed": SEED, "checkpoint": "N/A (audits Poisoned_Federated_PINN checkpoints, no own model)",
        "config": "physbdd/pfis.py:WEIGHTS = {D1:0.35,D2:0.20,D3:0.25,D4:0.20}, physbdd/certificate.py thresholds",
        "evaluation_split": "test (triggered=label)", "source_report": "reports/phase5/*_pfis_scores.csv, *_evaluation.json",
    },
    "7_Adaptive_Attacker": {
        "grid": GRIDS, "seed": SEED, "checkpoint": "attacks/checkpoints/phase7/{grid}_mu_{mu}_final.pt",
        "config": "attacks/adaptive/adaptive_config.py, mu in [0, 0.001, 0.01, 0.1, 1.0]",
        "evaluation_split": "test + triggered subset, round-by-round history",
        "source_report": "reports/phase7/PHASE7_REPORT.md",
    },
    "8_Retuned_PFIS_global": {
        "grid": GRIDS, "seed": SEED, "checkpoint": "N/A (re-fuses existing D1-D4 scores)",
        "config": "reports/phase8/selected_weights.json: Drop_D2, 0.4375*D1+0.3125*D3+0.25*D4",
        "evaluation_split": "50/50 stratified val/test split of Phase-5 test predictions (SEED=42); "
                             "weights chosen on val only",
        "source_report": "reports/phase8/PHASE8_REPORT.md",
    },
    "9_Phase9_IEEE118_Specific": {
        "grid": ["ieee118"], "seed": SEED, "checkpoint": "N/A (re-fuses existing D1-D4 scores, IEEE118 only)",
        "config": "reports/phase9/ieee118_selected_weights.json: 0.5833*D1+0.4167*D3 (D2=D4=0)",
        "evaluation_split": "Phase 8's IEEE118 val split for selection; Phase-5 test split + Phase-7 mu-sweep "
                             "(all 5 mu, out-of-sample) for evaluation",
        "source_report": "reports/phase9/PHASE9_REPORT.md",
        "status": "VALIDATED per-grid improvement (Phase 9, 44/44 gate) -- does not replace Original/global-Retuned "
                   "PFIS, applies only when grid=='ieee118'",
    },
}


def build() -> dict:
    with open(OUT_DIR / "method_registry.json", "w") as f:
        json.dump(REGISTRY, f, indent=2)
    lines = ["# Final Method Registry\n", "| Method | Grids | Seed | Config | Source Report |", "|---|---|---|---|---|"]
    for name, r in REGISTRY.items():
        lines.append(f"| {name} | {', '.join(r['grid'])} | {r['seed']} | {r['config']} | {r['source_report']} |")
    with open(OUT_DIR / "method_registry.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved -> {OUT_DIR / 'method_registry.json'}, {OUT_DIR / 'method_registry.md'}")
    return REGISTRY


if __name__ == "__main__":
    build()
