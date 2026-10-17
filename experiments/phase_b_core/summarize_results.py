"""
Aggregates whatever Phase-B Core runs have completed (partial or complete)
into CSVs, figures, and PHASE_B_CORE_REPORT.md. Deterministic given the same
inputs: re-running this script over the same manifests reproduces identical
output byte-for-byte except timestamps.

Decision rule (pre-registered in README.md BEFORE the full matrix was run --
not fitted to the observed results):
  GREEN:  >=2 grids reach final-test ASR lift > 0.4 over the Phase 4
          every-round-attack baseline, each on a run with delta_r2 < 0.01
          AND ks_statistic < 0.15.
  YELLOW: lift > 0.4 on exactly one grid, or the clean-utility/stealth
          constraints are violated on a grid that otherwise lifts, or
          results are grid-dependent in any other way.
  RED:    no grid reaches lift > 0.05 (i.e. ASR still ~erodes to zero
          everywhere, same as the existing every-round-attack finding).
  INCOMPLETE: fewer than all 12 configurations have status=="success" --
          no tier is assigned yet; this is the status until the full
          matrix finishes.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from experiments.phase_b_core.run_late_attack import (  # noqa: E402
    GRIDS, LAMBDA_BD_VALUES, intended_matrix, RUNS_DIR,
)

REPORTS_DIR = ROOT / "reports" / "phase_b_core"
FIG_DIR = REPORTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ASR_LIFT_STRONG = 0.4
ASR_LIFT_RED_CEILING = 0.05
DELTA_R2_TARGET = 0.01
KS_TARGET = 0.15


def load_runs() -> list[dict]:
    rows = []
    for cfg in intended_matrix():
        mpath = RUNS_DIR / cfg["run_id"] / "manifest.json"
        if not mpath.exists():
            rows.append({**cfg, "status": "not_run"})
            continue
        m = json.loads(mpath.read_text())
        row = {**cfg, "status": m.get("status")}
        if m.get("status") == "success":
            metrics_path = ROOT / m["evaluation_artifacts"]["metrics"]
            metrics = json.loads(metrics_path.read_text())
            row.update(metrics)
        elif m.get("status") == "failed":
            row["error"] = m.get("error")
        rows.append(row)
    return rows


def phase4_baseline_asr() -> dict:
    """Existing every-round-attack final test ASR per grid (Phase 4, frozen)."""
    out = {}
    for g in GRIDS:
        p = ROOT / "reports" / "phase4" / f"{g}_attack_metrics.json"
        out[g] = json.load(open(p))["attack_success_rate_test"] if p.exists() else None
    return out


def build_run_results_csv(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "run_results.csv", index=False)
    return df


def build_round_metrics_csv(rows: list[dict]) -> pd.DataFrame:
    frames = []
    for r in rows:
        if r.get("status") != "success":
            continue
        mpath = RUNS_DIR / r["run_id"] / "manifest.json"
        m = json.loads(mpath.read_text())
        hist_path = ROOT / m["evaluation_artifacts"]["history"]
        hist = json.loads(hist_path.read_text())
        for h in hist:
            frames.append({"run_id": r["run_id"], "grid": r["grid"], "lambda_bd": r["lambda_bd"], **h})
    df = pd.DataFrame(frames)
    df.to_csv(REPORTS_DIR / "round_metrics.csv", index=False)
    return df


def build_detector_metrics_csv(rows: list[dict]) -> pd.DataFrame:
    frames = []
    for r in rows:
        if r.get("status") != "success":
            continue
        m = json.loads((RUNS_DIR / r["run_id"] / "manifest.json").read_text())
        det = json.loads((ROOT / m["evaluation_artifacts"]["detector_metrics"]).read_text())
        frames.append({"run_id": r["run_id"], "grid": r["grid"], "lambda_bd": r["lambda_bd"], **det})
    df = pd.DataFrame(frames)
    df.to_csv(REPORTS_DIR / "detector_metrics.csv", index=False)
    return df


def build_trigger_target_csv(rows: list[dict]) -> pd.DataFrame:
    frames = []
    for r in rows:
        if r.get("status") != "success":
            continue
        m = json.loads((RUNS_DIR / r["run_id"] / "manifest.json").read_text())
        tt = json.loads((ROOT / m["evaluation_artifacts"]["trigger_target_analysis"]).read_text())
        n = tt["n_test"]
        frames.append({"run_id": r["run_id"], "grid": r["grid"], "lambda_bd": r["lambda_bd"],
                        **tt,
                        "A_pct": tt["A_trigger_and_target"] / n, "B_pct": tt["B_trigger_no_target"] / n,
                        "C_pct": tt["C_notrigger_target"] / n, "D_pct": tt["D_notrigger_notarget"] / n})
    df = pd.DataFrame(frames)
    df.to_csv(REPORTS_DIR / "trigger_target_analysis.csv", index=False)
    return df


def make_figures(run_df: pd.DataFrame, round_df: pd.DataFrame, baseline: dict):
    ok = run_df[run_df["status"] == "success"].copy()
    if ok.empty:
        return []
    made = []

    # 1. ASR vs round, per grid, overlaid lambdas
    for grid in GRIDS:
        sub = round_df[round_df["grid"] == grid]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for lam, g in sub.groupby("lambda_bd"):
            g = g.sort_values("round")
            ax.plot(g["round"], g["attack_success_rate"], label=f"lambda_bd={lam}")
        ax.axvspan(80, 99, color="red", alpha=0.08, label="attack active (80-99)")
        ax.set_xlabel("Federated round"); ax.set_ylabel("Validation ASR")
        ax.set_title(f"{grid}: ASR vs round (late-only injection)")
        ax.legend(fontsize=8); fig.tight_layout()
        fname = FIG_DIR / f"fig1_asr_vs_round_{grid}.png"
        fig.savefig(fname, dpi=120); plt.close(fig); made.append(fname.name)

    # 2. lambda_bd vs final ASR, separated by grid
    fig, ax = plt.subplots(figsize=(6, 4))
    for grid, g in ok.groupby("grid"):
        g = g.sort_values("lambda_bd")
        ax.plot(g["lambda_bd"], g["asr_test_final"], marker="o", label=grid)
    ax.set_xlabel("lambda_bd"); ax.set_ylabel("Final-round test ASR")
    ax.set_title("lambda_bd vs final ASR by grid"); ax.legend(); fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_lambda_vs_final_asr.png", dpi=120); plt.close(fig)
    made.append("fig2_lambda_vs_final_asr.png")

    # 3. grid scale vs final ASR (best lambda per grid)
    best = ok.loc[ok.groupby("grid")["asr_test_final"].idxmax()]
    order = {"ieee14": 14, "ieee39": 39, "ieee118": 118}
    best = best.assign(n_bus_order=best["grid"].map(order)).sort_values("n_bus_order")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(best["grid"], best["asr_test_final"])
    for g in GRIDS:
        if baseline.get(g) is not None:
            ax.scatter([g], [baseline[g]], color="black", marker="x", zorder=5,
                       label="Phase 4 every-round baseline" if g == GRIDS[0] else None)
    ax.set_ylabel("Best final test ASR across lambda_bd"); ax.set_title("Grid scale vs final ASR (best lambda)")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_grid_scale_vs_final_asr.png", dpi=120); plt.close(fig)
    made.append("fig3_grid_scale_vs_final_asr.png")

    # 4 & 5 require detector metrics joined in -- handled by caller passing merged df
    return made


def make_detector_figures(merged: pd.DataFrame):
    made = []
    if merged.empty:
        return made
    fig, ax = plt.subplots(figsize=(6, 4))
    for grid, g in merged.groupby("grid"):
        ax.scatter(g["asr_test_final"], g["PFIS_mean"], label=grid)
    ax.set_xlabel("Final-round test ASR"); ax.set_ylabel("PFIS-v1 mean score (final checkpoint)")
    ax.set_title("Final ASR vs PhysBDD (PFIS-v1) score"); ax.legend(); fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_asr_vs_pfis.png", dpi=120); plt.close(fig)
    made.append("fig4_asr_vs_pfis.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    for grid, g in merged.groupby("grid"):
        ax.scatter(g["PFIS_mean_triggered"], g["target_attainment_rate_on_triggered_test"], label=grid)
    ax.set_xlabel("Trigger-conditioned PFIS-v1 mean score"); ax.set_ylabel("Target-attainment rate (ASR)")
    ax.set_title("Trigger-conditioned anomaly score vs actual target attainment")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_trigger_score_vs_target_attainment.png", dpi=120); plt.close(fig)
    made.append("fig5_trigger_score_vs_target_attainment.png")
    return made


def decide(run_df: pd.DataFrame, baseline: dict) -> dict:
    total = len(intended_matrix())
    n_success = int((run_df["status"] == "success").sum())
    n_failed = int((run_df["status"] == "failed").sum())
    if n_success < total:
        return {"tier": "INCOMPLETE", "reason": f"{n_success}/{total} runs succeeded, {n_failed} failed "
                                                  f"-- decision withheld until the full matrix finishes."}

    ok = run_df[run_df["status"] == "success"]
    per_grid = {}
    for grid in GRIDS:
        g = ok[ok["grid"] == grid]
        if g.empty or baseline.get(grid) is None:
            per_grid[grid] = {"lift": None, "reason": "no successful run or no baseline"}
            continue
        best = g.loc[g["asr_test_final"].idxmax()]
        lift = float(best["asr_test_final"]) - float(baseline[grid])
        meets_strong = (lift > ASR_LIFT_STRONG and best["delta_r2"] < DELTA_R2_TARGET
                        and best["ks_statistic"] < KS_TARGET)
        per_grid[grid] = {"lift": lift, "best_lambda_bd": float(best["lambda_bd"]),
                           "delta_r2": float(best["delta_r2"]), "ks_statistic": float(best["ks_statistic"]),
                           "meets_strong_criterion": bool(meets_strong)}

    lifts = [v["lift"] for v in per_grid.values() if v.get("lift") is not None]
    strong_grids = [g for g, v in per_grid.items() if v.get("meets_strong_criterion")]

    if len(strong_grids) >= 2:
        tier = "GREEN"
    elif lifts and max(lifts) <= ASR_LIFT_RED_CEILING:
        tier = "RED"
    else:
        tier = "YELLOW"

    return {"tier": tier, "per_grid": per_grid, "strong_grids": strong_grids,
            "baseline_used": baseline, "thresholds": {
                "asr_lift_strong": ASR_LIFT_STRONG, "asr_lift_red_ceiling": ASR_LIFT_RED_CEILING,
                "delta_r2_target": DELTA_R2_TARGET, "ks_target": KS_TARGET}}


def write_report(run_df, decision, figs, n_success, n_total):
    lines = []
    lines.append("# Phase-B Core Screening Report\n")
    lines.append(f"Runs completed: {n_success}/{n_total}.\n")
    lines.append("\n## 1. Research question\n")
    lines.append("Can changing attack timing alone (late-round-only injection, rounds 80-99 of 100, "
                  "instead of every round) let the existing Phase 4 backdoor survive to the final federated "
                  "checkpoint, where the every-round attack erodes to final-round ASR approx 0 on all three "
                  "grids (Phase 4's own finding)?\n")
    lines.append("\n## 2. Experimental hypothesis\n")
    lines.append("Not assumed true. Late injection leaves less room for 80 subsequent honest rounds to erase "
                  "the poisoned update, so final-round ASR may be higher than the every-round baseline. "
                  "A null result (no improvement) is an accepted, reportable outcome.\n")
    lines.append("\n## 3. Existing implementation reused (unmodified)\n")
    lines.append("- `attacks/attack_config.py:AttackConfig` (attack_every_round=False / attack_rounds already "
                  "native -- no production file edited)\n- `attacks/backdoor_attack.py:BackdoorAttack`\n"
                  "- `federated/clients/*`, `federated/server/*`, `federated/training/federated_trainer.py:FED_CONFIG`\n"
                  "- `physbdd/pfis.py:WEIGHTS` (PFIS-v1, immutable), `physbdd/certificate.py` thresholds "
                  "(unmodified), `physbdd/d2_strip.py`, `physbdd/pfis.py:d4_per_sample_score`\n")
    lines.append("\n## 4. Exact experimental matrix\n")
    lines.append("Grids: ieee14, ieee39, ieee118. lambda_bd in {10, 30, 50, 100}. 1 malicious client "
                  "(id=0, unchanged). Attack active only rounds 80-99 inclusive (20 of 100 rounds). "
                  "Total: 12 runs.\n")
    lines.append("\n## 5-6. Per-run and per-grid/lambda results\n")
    lines.append(run_df.to_markdown(index=False) if not run_df.empty else "(no rows)")
    lines.append("\n\n## 11. Trigger-vs-target two-by-two\n")
    lines.append("See `trigger_target_analysis.csv`. Group A = trigger present AND target attained "
                  "(active successful backdoor). Group B = trigger present, target NOT attained "
                  "(candidate residual-persistence / adversarial-scar evidence). Group C = target attained "
                  "without the trigger (would indicate a spurious target bus, not expected given the "
                  "documented target_bus reselection in attack_config.py). Group D = neither.\n")
    lines.append("\n## 15. Required figures\n")
    lines.append("\n".join(f"- figures/{f}" for f in figs) if figs else "(none generated -- no successful runs yet)")
    lines.append("\n\n## 18. GREEN/YELLOW/RED decision\n")
    lines.append(f"**{decision['tier']}**\n\n")
    lines.append("```json\n" + json.dumps(decision, indent=2) + "\n```\n")
    lines.append("\n## 19. Limitations\n")
    lines.append("- ASR lift is measured against the Phase 4 every-round-attack final test ASR for the same "
                  "grid (all three are exactly 0.0, per `reports/phase4/*_attack_metrics.json`), not against "
                  "a separately retrained zero-lambda control -- the existing every-round result IS the "
                  "relevant baseline for this specific research question (timing effect, holding everything "
                  "else fixed).\n"
                  "- KS statistic treats clean vs. attacked per-sample physics residuals as two independent "
                  "empirical distributions (standard `scipy.stats.ks_2samp` usage), not a paired test.\n"
                  "- lambda_bd values below the grid's Phase-4-documented backdoor-installation threshold "
                  "(e.g. ieee14 lambda_bd=10 < the 30 needed even for every-round installation) are expected "
                  "to show ASR_peak=0 and ASR_retention=undefined; this is a property of the attack, not a "
                  "pipeline fault.\n")
    lines.append("\n## 20. Recommended next scientific action\n")
    if decision["tier"] == "INCOMPLETE":
        lines.append("Run the remaining configurations (`python run_late_attack.py run-all`), then re-run "
                      "this summarizer and the validation gate.\n")
    elif decision["tier"] == "GREEN":
        lines.append("Proceed to attack refinements (collusion / norm-constrained PGD / soft trigger) as a "
                      "separate, explicitly-scoped stage before any F1 (topology-aware twin) decision.\n")
    elif decision["tier"] == "YELLOW":
        lines.append("Investigate which specific mechanism (grid scale, lambda_bd, stealth constraint) "
                      "drives the grid-dependent result before expanding scope further.\n")
    else:
        lines.append("Preserve this as a negative finding: late-round single-client poisoning does not "
                      "survive honest-majority FedAvg at the tested grid scales under the existing attack "
                      "mechanism. Do not proceed to the full v2 matrix on this evidence.\n")
    (REPORTS_DIR / "PHASE_B_CORE_REPORT.md").write_text("\n".join(lines))


def main():
    rows = load_runs()
    run_df = build_run_results_csv(rows)
    round_df = build_round_metrics_csv(rows)
    det_df = build_detector_metrics_csv(rows)
    tt_df = build_trigger_target_csv(rows)
    baseline = phase4_baseline_asr()

    figs = make_figures(run_df, round_df, baseline)
    merged = run_df[run_df["status"] == "success"].merge(det_df, on=["run_id", "grid", "lambda_bd"], how="left") \
        .merge(tt_df[["run_id", "A_trigger_and_target", "n_test"]], on="run_id", how="left") if not det_df.empty else pd.DataFrame()
    if not merged.empty:
        merged["target_attainment_rate_on_triggered_test"] = merged["asr_test_final"]
        figs += make_detector_figures(merged)

    decision = decide(run_df, baseline)
    n_success = int((run_df["status"] == "success").sum())
    write_report(run_df, decision, figs, n_success, len(intended_matrix()))
    print(f"[summarize] {n_success}/{len(intended_matrix())} runs succeeded. Decision tier: {decision['tier']}")
    return decision


if __name__ == "__main__":
    main()
