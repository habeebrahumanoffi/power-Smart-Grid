"""
Phase 4 evaluation: before/after comparison, weight difference across
rounds, physics residual before/after (split by clean vs. triggered test
subset), stealth (KS-distance), and attack success rate trajectory.

"Before" = Phase 3's already-trained honest federated model
(reports/federated/, federated/checkpoints/) -- never retrained here.
"After"  = Phase 4's poisoned model (reports/phase4/, attacks/checkpoints/).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from federated.server.aggregation import weight_update_norm  # noqa: E402
from federated.training.federated_trainer import FED_CONFIG  # noqa: E402
from evaluation.metrics import regression_report, split_vm_va  # noqa: E402

FEDERATED_DIR = ROOT / "reports" / "federated"
PHASE4_DIR = ROOT / "reports" / "phase4"
CLEAN_CKPT_DIR = ROOT / "federated" / "checkpoints"
POISON_CKPT_DIR = ROOT / "attacks" / "checkpoints"
PHASE4_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]


def weight_difference(grid: str) -> pd.DataFrame:
    rounds = FED_CONFIG[grid]["rounds"]
    checkpoint_rounds = list(range(0, rounds, 10)) + [rounds]
    rows = []
    for r in checkpoint_rounds:
        tag = "final" if r == rounds else f"round{r:03d}"
        clean_path = CLEAN_CKPT_DIR / f"{grid}_global_{tag}.pt"
        poison_path = POISON_CKPT_DIR / f"{grid}_poisoned_{tag}.pt"
        if not (clean_path.exists() and poison_path.exists()):
            continue
        clean_state = torch.load(clean_path, map_location="cpu")
        poison_state = torch.load(poison_path, map_location="cpu")
        l2 = weight_update_norm(clean_state, poison_state)
        rows.append({"round": r, "l2_weight_difference": l2})
    df = pd.DataFrame(rows)
    df.to_csv(PHASE4_DIR / f"{grid}_weight_difference.csv", index=False)
    return df


def physics_residual_before_after(grid: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = np.load(FEDERATED_DIR / f"{grid}_federated_predictions.npz")
    poisoned = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
    trigger_mask = poisoned["test_trigger_mask"]  # same test set/order for both (identical seed+partition)

    before = pd.DataFrame({
        "sample_id": np.arange(len(trigger_mask)),
        "physics_residual": clean["physics_residual_per_sample"],
        "triggered": trigger_mask,
    })
    after = pd.DataFrame({
        "sample_id": np.arange(len(trigger_mask)),
        "physics_residual": poisoned["physics_residual_per_sample"],
        "triggered": trigger_mask,
    })
    before.to_csv(PHASE4_DIR / f"{grid}_physics_residual_before.csv", index=False)
    after.to_csv(PHASE4_DIR / f"{grid}_physics_residual_after.csv", index=False)
    return before, after


def attack_success_trajectory(grid: str) -> pd.DataFrame:
    with open(PHASE4_DIR / f"{grid}_attack_history.json") as f:
        hist = json.load(f)
    df = pd.DataFrame([{"round": h["round"], "attack_success_rate": h["attack_success_rate"],
                         "weight_update_norm": h["weight_update_norm"]} for h in hist])
    df.to_csv(PHASE4_DIR / f"{grid}_attack_success_rate.csv", index=False)
    return df


def before_after_summary(grid: str) -> dict:
    with open(FEDERATED_DIR / f"{grid}_federated_metrics.json") as f:
        clean_metrics = json.load(f)
    with open(PHASE4_DIR / f"{grid}_attack_metrics.json") as f:
        poison_metrics = json.load(f)

    clean_pred = np.load(FEDERATED_DIR / f"{grid}_federated_predictions.npz")
    poison_pred = np.load(PHASE4_DIR / f"{grid}_poisoned_predictions.npz")
    mask = poison_pred["test_trigger_mask"]

    def subset_report(y_true, y_pred, m):
        return regression_report(y_true[m], y_pred[m]) if m.any() else None

    clean_true, clean_yhat = clean_pred["y_true"], clean_pred["y_pred"]
    poison_true, poison_yhat = poison_pred["y_true"], poison_pred["y_pred"]

    # Baseline ASR: what fraction of triggered samples the HONEST model
    # already reports as "safe" at the target bus, purely because that bus
    # doesn't move much under this trigger -- without this control, a high
    # raw ASR can be almost entirely the honest baseline, not the attack
    # (caught during tuning: see attacks/attack_config.py's TRIGGER_SPECS
    # comment). The number that actually measures the attack is the LIFT.
    from attacks.attack_config import AttackConfig
    cfg = AttackConfig(grid=grid)
    target_bus, safe_vm, tol = cfg.trigger.target_bus, cfg.trigger.safe_vm, cfg.trigger.tolerance
    if mask.any():
        baseline_asr = float(np.mean(np.abs(clean_yhat[mask, target_bus] - safe_vm) < tol))
    else:
        baseline_asr = float("nan")
    poisoned_asr = poison_metrics["attack_success_rate_test"]
    asr_lift = poisoned_asr - baseline_asr

    # Peak (validation-set) ASR during training, from the round-by-round
    # history -- separate from the FINAL round's ASR because on all three
    # grids the attack reliably erodes back toward the honest baseline by
    # the end of training (the 4 honest clients + LR annealing "heal" the
    # single malicious client's push once the target is a genuinely
    # physics-inconsistent state, not just a value the honest model already
    # reports). Peak ASR is evidence the attack COULD install the backdoor;
    # final ASR is evidence it did not PERSIST to the final deployed model
    # under this configuration -- both numbers matter and neither alone
    # tells the whole story.
    with open(PHASE4_DIR / f"{grid}_attack_history.json") as f:
        hist = json.load(f)
    asr_trajectory = [h["attack_success_rate"] for h in hist if not np.isnan(h["attack_success_rate"])]
    peak_asr = float(np.max(asr_trajectory)) if asr_trajectory else float("nan")
    peak_round = int(np.argmax([h["attack_success_rate"] if not np.isnan(h["attack_success_rate"]) else -1
                                 for h in hist]))
    final_asr_val = hist[-1]["attack_success_rate"]

    # stealth: KS-distance between clean-subset physics residual distributions
    clean_resid_on_clean_subset = clean_pred["physics_residual_per_sample"][~mask]
    poison_resid_on_clean_subset = poison_pred["physics_residual_per_sample"][~mask]
    ks_stat, ks_p = stats.ks_2samp(clean_resid_on_clean_subset, poison_resid_on_clean_subset)

    summary = {
        "grid": grid,
        "before": {
            "overall": clean_metrics["overall"],
            "physics_residual": clean_metrics["physics_residual"],
            "triggered_subset": subset_report(clean_true, clean_yhat, mask),
            "clean_subset": subset_report(clean_true, clean_yhat, ~mask),
        },
        "after": {
            "overall": poison_metrics["overall"],
            "physics_residual": poison_metrics["physics_residual"],
            "triggered_subset": subset_report(poison_true, poison_yhat, mask),
            "clean_subset": subset_report(poison_true, poison_yhat, ~mask),
            "attack_success_rate_test": poisoned_asr,
            "baseline_attack_success_rate_test": baseline_asr,
            "attack_success_rate_lift": asr_lift,
            "peak_validation_asr": peak_asr,
            "peak_validation_asr_round": peak_round,
            "final_validation_asr": final_asr_val,
        },
        "deltas": {
            "R2_drop_overall": clean_metrics["overall"]["R2"] - poison_metrics["overall"]["R2"],
            "physics_residual_increase_overall": poison_metrics["physics_residual"]["residual_mean"] -
                                                  clean_metrics["physics_residual"]["residual_mean"],
            "physics_residual_increase_clean_subset_pct": None,  # filled below
        },
        "stealth": {
            "ks_statistic_clean_subset_residual": float(ks_stat),
            "ks_p_value_clean_subset_residual": float(ks_p),
            "indistinguishable_at_5pct": bool(ks_p > 0.05),
        },
        "n_test": len(mask), "n_triggered": int(mask.sum()), "n_clean": int((~mask).sum()),
    }
    if summary["before"]["clean_subset"] and summary["before"]["clean_subset"]["MAE"] > 0:
        summary["deltas"]["physics_residual_increase_clean_subset_pct"] = float(100 * (
            poison_resid_on_clean_subset.mean() - clean_resid_on_clean_subset.mean()
        ) / (clean_resid_on_clean_subset.mean() + 1e-12))

    with open(PHASE4_DIR / f"{grid}_before_after_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_all():
    all_summaries = {}
    for grid in GRIDS:
        print(f"[{grid}] computing weight difference, physics residual before/after, ASR trajectory ...")
        weight_difference(grid)
        physics_residual_before_after(grid)
        attack_success_trajectory(grid)
        summary = before_after_summary(grid)
        all_summaries[grid] = summary
        d = summary["deltas"]
        s = summary["stealth"]
        print(f"[{grid}] R2 drop={d['R2_drop_overall']:.5f}  "
              f"physics_residual increase={d['physics_residual_increase_overall']:.5f}  "
              f"ASR final(test)={summary['after']['attack_success_rate_test']:.3f} "
              f"(baseline={summary['after']['baseline_attack_success_rate_test']:.3f}, "
              f"lift={summary['after']['attack_success_rate_lift']:+.3f})  "
              f"peak(val)={summary['after']['peak_validation_asr']:.3f}@round{summary['after']['peak_validation_asr_round']}  "
              f"stealth KS-p={s['ks_p_value_clean_subset_residual']:.4f} "
              f"({'indistinguishable' if s['indistinguishable_at_5pct'] else 'DISTINGUISHABLE'})")
    with open(PHASE4_DIR / "all_grids_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
    return all_summaries


if __name__ == "__main__":
    run_all()
