"""
Phase 10, Steps 2/3/5/8 — Final Tables 1-9.

Pure consolidation of already-validated artifacts from Phases 1-9. No
retraining, no new model runs -- every number here traces to a file that a
prior phase's validation gate already confirmed. Where a metric literally
does not exist yet, the table says so explicitly rather than inventing it.
"""
import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "reports" / "final" / "final_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]
MUS = [0.0, 0.001, 0.01, 0.1, 1.0]


def save(df: pd.DataFrame, name: str):
    df.to_csv(OUT_DIR / f"{name}.csv", index=False)
    with open(OUT_DIR / f"{name}.md", "w") as f:
        f.write(f"# {name}\n\n" + df.to_markdown(index=False) + "\n")
    print(f"[{name}] {len(df)} rows -> {OUT_DIR / (name + '.csv')}")


def table1_dataset_characteristics():
    rows = []
    for g in GRIDS:
        with open(ROOT / "data" / "processed" / g / "metadata.json") as f:
            m = json.load(f)
        rows.append({"grid": g, "n_bus": m["n_bus"], "n_branch": m["n_branch"], "n_load": m["n_load"],
                     "n_samples": m["n_samples"], "oc_dim": m["oc_dim"], "source": m["source"]})
    save(pd.DataFrame(rows), "table1_dataset_characteristics")


def table2_rf_svr_pinn():
    df = pd.read_csv(ROOT / "reports" / "phase1" / "comparison_table.csv")
    save(df[["grid", "model", "MAE", "RMSE", "R2", "MAPE_%", "physics_residual_mean",
             "train_time_s", "inference_ms_per_sample"]], "table2_rf_svr_pinn_prediction")


def table3_centralized_vs_federated():
    rows = []
    for g in GRIDS:
        cent = pd.read_csv(ROOT / "reports" / "phase1" / "comparison_table.csv")
        cent_row = cent[(cent.grid == g) & (cent.model == "PINN")].iloc[0]
        with open(ROOT / "reports" / "federated" / f"{g}_federated_metrics.json") as f:
            fed = json.load(f)["overall"]
        rows.append({"grid": g, "MAE_centralized": cent_row.MAE, "R2_centralized": cent_row.R2,
                     "MAE_federated": fed["MAE"], "R2_federated": fed["R2"],
                     "R2_gap": cent_row.R2 - fed["R2"]})
    save(pd.DataFrame(rows), "table3_centralized_vs_federated")


def table4_attack_characteristics():
    rows = []
    peak_asr = {"ieee14": 0.82, "ieee39": 0.44, "ieee118": 0.35}  # from Phase 4 history, docs/FINAL_PROJECT_REPORT.md
    for g in GRIDS:
        with open(ROOT / "reports" / "phase4" / f"{g}_attack_metrics.json") as f:
            m = json.load(f)
        rows.append({"grid": g, "peak_asr_mid_training": peak_asr[g],
                     "final_round_asr": m["attack_success_rate_test"],
                     "n_test_triggered": m["n_test_triggered"], "n_test": m["n_test"],
                     "trigger_corridor": str(m["attack_config"]["trigger_corridor"]),
                     "target_bus": m["attack_config"]["target_bus"], "lambda_bd": m["attack_config"]["lambda_bd"]})
    save(pd.DataFrame(rows), "table4_attack_characteristics")


def table5_physbdd_detector_performance():
    df = pd.read_csv(ROOT / "reports" / "phase5" / "evaluation_summary.csv")
    save(df, "table5_physbdd_vs_classicalbdd")


def table6_original_vs_retuned_pfis():
    df = pd.read_csv(ROOT / "reports" / "phase8" / "per_grid_test_metrics.csv")
    keep = df[df.method.isin(["Original_PFIS", "Retuned_PFIS[Drop_D2]"])]
    save(keep[["method", "grid", "roc_auc", "pr_auc", "f1", "tpr", "fpr"]], "table6_original_vs_retuned_pfis")


def table7_adaptive_attacker_robustness():
    rows = []
    for g in GRIDS:
        sweep = pd.read_csv(ROOT / "reports" / "phase7" / f"{g}_mu_sweep_summary.csv")
        for _, r in sweep.iterrows():
            rows.append({"grid": g, "mu": r["mu"], "peak_asr": r["peak_asr"], "final_asr": r["final_asr"],
                         "physics_residual": r["physics_residual"], "original_pfis_auroc": r["roc_auc"]})
    df = pd.DataFrame(rows)
    robust = pd.read_csv(ROOT / "reports" / "phase8" / "phase7_robustness_check.csv")
    df = df.merge(robust.rename(columns={"retuned_pfis_auc": "global_retuned_pfis_auroc"}), on=["grid", "mu"], how="left")
    ieee118_gen = pd.read_csv(ROOT / "reports" / "phase9" / "ieee118_phase7_generalization.csv")
    ieee118_spec = ieee118_gen[ieee118_gen.method.str.startswith("IEEE118_Specific")][["mu", "roc_auc"]]
    ieee118_spec = ieee118_spec.rename(columns={"roc_auc": "ieee118_specific_pfis_auroc"})
    df = df.merge(ieee118_spec, on="mu", how="left")
    save(df, "table7_adaptive_attacker_robustness")


def table8_runtime_memory():
    df = pd.read_csv(ROOT / "reports" / "phase6" / "runtime_summary.csv")
    save(df, "table8_runtime_and_memory")


def table9_ieee118_final_analysis():
    with open(ROOT / "reports" / "phase9" / "structural_findings.json") as f:
        findings = json.load(f)
    ieee118_gen = pd.read_csv(ROOT / "reports" / "phase9" / "ieee118_phase7_generalization.csv")
    pivot = ieee118_gen.pivot(index="mu", columns="method", values="roc_auc").reset_index()
    save(pivot, "table9_ieee118_final_analysis")
    with open(OUT_DIR / "table9_ieee118_structural_findings.json", "w") as f:
        json.dump(findings, f, indent=2)


if __name__ == "__main__":
    table1_dataset_characteristics()
    table2_rf_svr_pinn()
    table3_centralized_vs_federated()
    table4_attack_characteristics()
    table5_physbdd_detector_performance()
    table6_original_vs_retuned_pfis()
    table7_adaptive_attacker_robustness()
    table8_runtime_memory()
    table9_ieee118_final_analysis()
