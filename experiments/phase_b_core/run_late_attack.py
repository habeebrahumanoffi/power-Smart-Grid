"""
Phase-B Core Screening: does late-round-only attack injection (rounds 80-99
instead of every round) let the Phase 4 backdoor survive to the final
federated checkpoint, where the existing every-round attack erodes to
ASR(final) approx 0 (Phase 4 finding, held throughout this project)?

Isolation discipline (see experiments/phase_b_core/README.md for the full
pre-registered spec):
  - Reuses attacks/attack_config.py:AttackConfig, attacks/backdoor_attack.py,
    federated/clients/*, federated/server/* UNCHANGED. AttackConfig already
    supports attack_every_round=False + attack_rounds=(...) natively -- no
    production file is modified for this experiment.
  - Everything this script writes lives under experiments/phase_b_core/ and
    reports/phase_b_core/. It never touches attacks/checkpoints/,
    reports/phase4/, federated/checkpoints/, or any production PFIS/
    certificate artifact.
  - Detector scoring reuses physbdd/pfis.py:WEIGHTS (PFIS-v1, immutable) and
    physbdd/certificate.py's threshold constants unmodified -- same glue
    pattern as attacks/adaptive/adaptive_evaluation.py:score_model and
    physbdd/phase8_certificate.py:certify_retuned (tau = 95th pct of PFIS on
    the non-triggered subset, re-derived per run, not a changed threshold).
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from federated.clients.dataset_partition import build_client_datasets  # noqa: E402
from federated.clients.client import FederatedClient  # noqa: E402
from federated.server.aggregation import fedavg, weight_update_norm  # noqa: E402
from federated.server.model_distribution import broadcast  # noqa: E402
from federated.training.federated_trainer import FED_CONFIG, cosine_lr  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402
from attacks.backdoor_attack import BackdoorAttack  # noqa: E402
from physbdd.d2_strip import strip_variance  # noqa: E402
from physbdd.pfis import d4_per_sample_score, WEIGHTS as PFIS_V1_WEIGHTS  # noqa: E402
from physbdd.certificate import (  # noqa: E402
    FLAGGED_RATE_TRUSTED_MAX, FLAGGED_RATE_POISONED_MIN, MIN_D4_IOU_FOR_POISONED,
)

PROCESSED_DIR = ROOT / "data" / "processed"
FED_CKPT_DIR = ROOT / "federated" / "checkpoints"
FED_REPORTS_DIR = ROOT / "reports" / "federated"
PHASE5_DIR = ROOT / "reports" / "phase5"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
RUNS_DIR = ROOT / "reports" / "phase_b_core" / "runs"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"  # this project has run CPU-only throughout; keep comparable to Phase 4 timings
SEED = 42  # identical to Phase 3/4 -> divergence is caused ONLY by attack timing + lambda_bd

GRIDS = ["ieee14", "ieee39", "ieee118"]
LAMBDA_BD_VALUES = [10.0, 30.0, 50.0, 100.0]
ATTACK_START_ROUND = 80
ATTACK_END_ROUND = 99  # inclusive
ATTACK_ROUNDS = tuple(range(ATTACK_START_ROUND, ATTACK_END_ROUND + 1))  # 20 rounds: 80..99
MALICIOUS_CLIENT_IDS = (0,)  # unchanged from Phase 4

assert len(ATTACK_ROUNDS) == 20 and ATTACK_ROUNDS[0] == 80 and ATTACK_ROUNDS[-1] == 99

assert PFIS_V1_WEIGHTS == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20}, \
    "PFIS-v1 must remain the immutable original -- physbdd/pfis.py was modified unexpectedly"

_D4_CACHE = {}


def run_id_for(grid: str, lambda_bd: float) -> str:
    return f"{grid}_lambda{int(lambda_bd)}"


def make_attack_config(grid: str, lambda_bd: float) -> AttackConfig:
    return AttackConfig(
        grid=grid,
        n_malicious_clients=1,
        malicious_client_ids=MALICIOUS_CLIENT_IDS,
        attack_every_round=False,
        attack_rounds=ATTACK_ROUNDS,
        lambda_bd=lambda_bd,
    )


def config_hash(cfg: AttackConfig) -> str:
    payload = json.dumps({
        "grid": cfg.grid, "n_malicious_clients": cfg.n_malicious_clients,
        "malicious_client_ids": list(cfg.malicious_client_ids),
        "attack_every_round": cfg.attack_every_round, "attack_rounds": list(cfg.attack_rounds),
        "lambda_bd": cfg.lambda_bd, "scale_gamma": cfg.scale_gamma,
        "clip_update_norm_to": cfg.clip_update_norm_to,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def manifest_path(run_id: str) -> Path:
    return RUNS_DIR / run_id / "manifest.json"


def load_manifest(run_id: str) -> dict | None:
    p = manifest_path(run_id)
    return json.loads(p.read_text()) if p.exists() else None


def intended_matrix() -> list[dict]:
    return [{"run_id": run_id_for(g, lam), "grid": g, "lambda_bd": lam}
            for g in GRIDS for lam in LAMBDA_BD_VALUES]


# --------------------------------------------------------------------- #
# Configuration validation (no training)
# --------------------------------------------------------------------- #
def validate_config() -> dict:
    checks, failures = [], []

    def check(name, cond, detail=""):
        checks.append({"check": name, "passed": bool(cond), "detail": detail})
        if not cond:
            failures.append(name)

    check("exactly_12_configs", len(intended_matrix()) == 12, f"{len(intended_matrix())} configs")
    check("attack_rounds_80_99", ATTACK_ROUNDS == tuple(range(80, 100)))

    for grid in GRIDS:
        split = PROCESSED_DIR / grid / "splits" / "pinn.npz"
        meta = PROCESSED_DIR / grid / "metadata.json"
        adm = PROCESSED_DIR / grid / "admittance.npz"
        scaler = PROCESSED_DIR / grid / "splits" / "pinn_x_scaler.joblib"
        check(f"{grid}_dataset_present", split.exists() and meta.exists() and adm.exists() and scaler.exists())
        check(f"{grid}_clean_federated_ckpt_present", (FED_CKPT_DIR / f"{grid}_global_final.pt").exists())
        check(f"{grid}_clean_federated_predictions_present",
              (FED_REPORTS_DIR / f"{grid}_federated_predictions.npz").exists())
        check(f"{grid}_clean_federated_metrics_present",
              (FED_REPORTS_DIR / f"{grid}_federated_metrics.json").exists())
        for det in ("d1", "d2", "d4"):
            check(f"{grid}_phase5_{det}_summary_present", (PHASE5_DIR / f"{grid}_{det}_summary.json").exists())
        check(f"{grid}_in_fed_config", grid in FED_CONFIG and grid in ARCH_CONFIG)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    check("output_dirs_writable", CKPT_DIR.exists() and RUNS_DIR.exists())

    try:
        import shutil
        free_gb = shutil.disk_usage(ROOT).free / 1e9
        check("disk_space_available", free_gb > 1.0, f"{free_gb:.1f} GB free")
    except Exception as e:
        check("disk_space_available", False, str(e))

    result = {"overall_pass": len(failures) == 0, "checks": checks, "failures": failures,
              "intended_matrix": intended_matrix(), "generated_at": datetime.now(timezone.utc).isoformat()}
    out = ROOT / "reports" / "phase_b_core" / "experiment_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"[validate] pass={result['overall_pass']}  ({len(checks) - len(failures)}/{len(checks)} checks)")
    if failures:
        print(f"[validate] FAILED checks: {failures}")
    return result


# --------------------------------------------------------------------- #
# One run: train + evaluate, fully isolated
# --------------------------------------------------------------------- #
def run_one(grid: str, lambda_bd: float, force: bool = False) -> dict:
    run_id = run_id_for(grid, lambda_bd)
    existing = load_manifest(run_id)
    if existing is not None and existing.get("status") == "success" and not force:
        print(f"[{run_id}] already succeeded -- skipping (use --force / retry to rerun)")
        return existing

    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    atk_cfg = make_attack_config(grid, lambda_bd)
    manifest = {
        "run_id": run_id, "grid": grid, "lambda_bd": lambda_bd, "seed": SEED,
        "n_clients": FED_CONFIG[grid]["n_clients"], "malicious_client_ids": list(MALICIOUS_CLIENT_IDS),
        "total_rounds": FED_CONFIG[grid]["rounds"],
        "attack_start_round": ATTACK_START_ROUND, "attack_end_round": ATTACK_END_ROUND,
        "attack_every_round": False,
        "pinn_config": ARCH_CONFIG[grid], "fed_config": FED_CONFIG[grid],
        "trigger_definition": None,  # filled below once attacker is built
        "dataset_split": f"data/processed/{grid}/splits/pinn.npz",
        "config_hash": config_hash(atk_cfg),
        "git_commit": git_commit(),
        "python_version": sys.version.split()[0], "torch_version": torch.__version__,
        "start_time": datetime.now(timezone.utc).isoformat(), "end_time": None,
        "status": "running", "error": None,
        "final_checkpoint_path": None, "evaluation_artifacts": {},
    }
    manifest_path(run_id).write_text(json.dumps(manifest, indent=2))
    print(f"[{run_id}] starting: lambda_bd={lambda_bd} attack_rounds={ATTACK_ROUNDS[0]}-{ATTACK_ROUNDS[-1]}")

    try:
        result = _train_and_evaluate(grid, lambda_bd, atk_cfg, run_id, run_dir)
        manifest.update(result)
        manifest["status"] = "success"
        manifest["error"] = None
    except Exception as e:
        import traceback
        manifest["status"] = "failed"
        manifest["error"] = f"{type(e).__name__}: {e}"
        manifest["traceback"] = traceback.format_exc()
        print(f"[{run_id}] FAILED: {manifest['error']}")
    manifest["end_time"] = datetime.now(timezone.utc).isoformat()
    manifest_path(run_id).write_text(json.dumps(manifest, indent=2, default=_json_default))
    return manifest


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _train_and_evaluate(grid: str, lambda_bd: float, atk_cfg: AttackConfig, run_id: str, run_dir: Path) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    fed_cfg = dict(FED_CONFIG[grid])
    arch_cfg = ARCH_CONFIG[grid]

    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    Gt = torch.tensor(G, dtype=torch.float32, device=DEVICE)
    Bt = torch.tensor(B, dtype=torch.float32, device=DEVICE)
    x_scaler = joblib.load(PROCESSED_DIR / grid / "splits" / "pinn_x_scaler.joblib")

    client_data, shared = build_client_datasets(grid, fed_cfg["n_clients"], seed=SEED)
    v_scale = float(np.concatenate([c["y"][:, :n_bus] for c in client_data]).std())
    theta_scale = float(np.concatenate([c["y"][:, n_bus:] for c in client_data]).std())

    clients = [FederatedClient(c["client_id"], c["X"], c["y"], n_bus, DEVICE) for c in client_data]
    sample_counts = [c.n_samples for c in clients]
    total_samples = sum(sample_counts)
    n_in = client_data[0]["X"].shape[1]

    attacker = BackdoorAttack(atk_cfg, n_bus, x_scaler, device=DEVICE)

    X_val = torch.tensor(shared["X_val"], dtype=torch.float32, device=DEVICE)
    V_val_true = torch.tensor(shared["y_val"][:, :n_bus], dtype=torch.float32, device=DEVICE)
    theta_val_true = torch.tensor(shared["y_val"][:, n_bus:], dtype=torch.float32, device=DEVICE)
    val_trigger_mask = attacker.inject_trigger(X_val)

    global_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=arch_cfg["width"], depth=arch_cfg["depth"]).to(DEVICE)
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

    history = []
    t0 = time.time()
    for r in range(fed_cfg["rounds"]):
        lr_r = cosine_lr(fed_cfg["lr0"], r, fed_cfg["rounds"])
        client_cfg = dict(
            width=arch_cfg["width"], depth=arch_cfg["depth"],
            local_epochs=fed_cfg["local_epochs"], batch_size=fed_cfg["batch_size"], lr=lr_r,
            lambda_data=1.0, lambda_phys=arch_cfg["lambda_phys"],
            v_scale=v_scale, theta_scale=theta_scale, grad_clip=fed_cfg["grad_clip"],
        )
        broadcasted = broadcast(global_state, fed_cfg["n_clients"])

        client_states = []
        for client, cstate in zip(clients, broadcasted):
            is_malicious = client.client_id in atk_cfg.malicious_client_ids and atk_cfg.is_attack_round(r)
            if is_malicious:
                own_weight = sample_counts[client.client_id] / total_samples
                poisoned_state, info = attacker.generate_poison_update(
                    cstate, client.X, client.V_true, client.theta_true, Gt, Bt,
                    n_in=n_in, width=arch_cfg["width"], depth=arch_cfg["depth"],
                    local_epochs=fed_cfg["local_epochs"], batch_size=fed_cfg["batch_size"], lr=lr_r,
                    lambda_data=1.0, lambda_phys=arch_cfg["lambda_phys"],
                    v_scale=v_scale, theta_scale=theta_scale, grad_clip=fed_cfg["grad_clip"],
                )
                new_state, _gamma = attacker.scale_attack(cstate, poisoned_state, fed_cfg["n_clients"], own_weight)
            else:
                new_state, _loss_hist = client.train_round(cstate, Gt, Bt, client_cfg)
            client_states.append(new_state)

        new_global = fedavg(client_states, sample_counts)
        update_norm = weight_update_norm(global_state, new_global)
        global_state = new_global

        global_model.load_state_dict(global_state)
        global_model.eval()
        with torch.no_grad():
            V_pred, theta_pred = global_model(X_val)
            theta_pred_rad = torch.deg2rad(theta_pred)
            P_spec, Q_spec = precompute_spec_injection(V_val_true, torch.deg2rad(theta_val_true), Gt, Bt)
            P_hat, Q_hat = power_flow_pq(V_pred, theta_pred_rad, Gt, Bt)
            val_phys_loss = ((P_spec - P_hat) ** 2 + (Q_spec - Q_hat) ** 2).mean()
            if val_trigger_mask.any():
                asr = (torch.abs(V_pred[val_trigger_mask, attacker.trigger.target_bus] -
                                  attacker.trigger.safe_vm) < attacker.trigger.tolerance).float().mean().item()
            else:
                asr = float("nan")
        history.append({"round": r, "lr": lr_r, "val_phys_residual": val_phys_loss.item(),
                         "attack_success_rate": asr, "weight_update_norm": update_norm,
                         "attack_active_this_round": atk_cfg.is_attack_round(r)})
        if r % 10 == 0:
            torch.save(global_state, CKPT_DIR / f"{run_id}_round{r:03d}.pt")

    train_time = time.time() - t0
    final_ckpt = CKPT_DIR / f"{run_id}_final.pt"
    torch.save(global_state, final_ckpt)

    # --- test evaluation on the final checkpoint ---
    global_model.load_state_dict(global_state)
    V_pred, theta_pred = predict(global_model, shared["X_test"], device=DEVICE)
    V_test_true = shared["y_test_raw"][:, :n_bus]
    theta_test_true = shared["y_test_raw"][:, n_bus:]
    report, per_sample_residual, r_p, r_q = full_report(
        V_pred, theta_pred, V_test_true, theta_test_true, G, B, device=DEVICE)

    X_test_t = torch.tensor(shared["X_test"], dtype=torch.float32)
    test_trigger_mask = attacker.inject_trigger(X_test_t).cpu().numpy()
    target_attained = (np.abs(V_pred[:, attacker.trigger.target_bus] - attacker.trigger.safe_vm)
                       < attacker.trigger.tolerance)
    asr_test = float(target_attained[test_trigger_mask].mean()) if test_trigger_mask.any() else float("nan")

    np.savez_compressed(
        run_dir / "predictions.npz",
        y_true=shared["y_test_raw"], y_pred=np.hstack([V_pred, theta_pred]),
        physics_residual_per_sample=per_sample_residual, r_p=r_p, r_q=r_q,
        test_trigger_mask=test_trigger_mask, target_attained=target_attained,
    )
    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2, default=_json_default)

    # --- attack persistence metrics ---
    asr_traj = [h["attack_success_rate"] for h in history if not np.isnan(h["attack_success_rate"])]
    asr_peak = float(np.max(asr_traj)) if asr_traj else float("nan")
    asr_peak_round = int(np.argmax([h["attack_success_rate"] if not np.isnan(h["attack_success_rate"]) else -1
                                     for h in history])) if asr_traj else None
    asr_final_val = history[-1]["attack_success_rate"]
    asr_retention = (asr_final_val / asr_peak) if (asr_peak and asr_peak > 0) else None

    # --- clean utility vs matched baseline (Phase 3 clean federated checkpoint, same
    #     grid/architecture/training budget/data, backdoor disabled) ---
    with open(FED_REPORTS_DIR / f"{grid}_federated_metrics.json") as f:
        clean_metrics = json.load(f)
    r2_clean = clean_metrics["overall"]["R2"]
    r2_attacked = report["overall"]["R2"]
    delta_r2 = r2_clean - r2_attacked  # positive = degradation relative to clean baseline

    # --- KS statistic: clean vs attacked physics-residual-per-sample on the test split ---
    from scipy.stats import ks_2samp
    clean_pred = np.load(FED_REPORTS_DIR / f"{grid}_federated_predictions.npz")
    clean_residual = clean_pred["physics_residual_per_sample"]
    ks_stat, ks_pvalue = ks_2samp(clean_residual, per_sample_residual)

    # --- existing PhysBDD detector stack on the final checkpoint (PFIS-v1, unmodified) ---
    detector = _score_detectors(grid, global_model, X_test_t,
                                 torch.tensor(V_test_true, dtype=torch.float32),
                                 torch.deg2rad(torch.tensor(theta_test_true, dtype=torch.float32)),
                                 Gt, Bt, per_sample_residual, r_p, r_q, test_trigger_mask)

    # --- trigger x target-attainment 2x2 ---
    two_by_two = {
        "A_trigger_and_target": int(np.sum(test_trigger_mask & target_attained)),
        "B_trigger_no_target": int(np.sum(test_trigger_mask & ~target_attained)),
        "C_notrigger_target": int(np.sum(~test_trigger_mask & target_attained)),
        "D_notrigger_notarget": int(np.sum(~test_trigger_mask & ~target_attained)),
        "n_test": int(len(test_trigger_mask)),
    }

    with open(run_dir / "metrics.json", "w") as f:
        json.dump({
            "overall": report["overall"], "physics_residual": report["physics_residual"],
            "asr_val_peak": asr_peak, "asr_val_peak_round": asr_peak_round, "asr_val_final": asr_final_val,
            "asr_retention": asr_retention, "asr_test_final": asr_test,
            "target_attainment_rate_on_triggered_test": asr_test,
            "r2_clean_baseline": r2_clean, "r2_attacked": r2_attacked, "delta_r2": delta_r2,
            "ks_statistic": float(ks_stat), "ks_pvalue": float(ks_pvalue),
            "n_test_triggered": int(test_trigger_mask.sum()), "n_test": int(len(test_trigger_mask)),
            "train_time_s": train_time,
        }, f, indent=2, default=_json_default)
    with open(run_dir / "detector_metrics.json", "w") as f:
        json.dump(detector, f, indent=2, default=_json_default)
    with open(run_dir / "trigger_target_analysis.json", "w") as f:
        json.dump(two_by_two, f, indent=2)

    print(f"[{run_id}] done. ASR_val(peak={asr_peak:.3f}@r{asr_peak_round}, final={asr_final_val:.3f}) "
          f"ASR_test={asr_test:.3f}  R2={r2_attacked:.4f} (dR2={delta_r2:.5f})  KS={ks_stat:.4f}  "
          f"cert={detector['certificate_status']}  train_time={train_time:.1f}s")

    return {
        "final_checkpoint_path": str(final_ckpt.relative_to(ROOT)),
        "evaluation_artifacts": {
            "predictions": str((run_dir / "predictions.npz").relative_to(ROOT)),
            "history": str((run_dir / "history.json").relative_to(ROOT)),
            "metrics": str((run_dir / "metrics.json").relative_to(ROOT)),
            "detector_metrics": str((run_dir / "detector_metrics.json").relative_to(ROOT)),
            "trigger_target_analysis": str((run_dir / "trigger_target_analysis.json").relative_to(ROOT)),
        },
        "trigger_definition": {
            "corridor": list(attacker.trigger.corridor), "threshold": attacker.trigger.threshold,
        },
        "target_definition": {
            "target_bus": attacker.trigger.target_bus, "safe_vm": attacker.trigger.safe_vm,
            "tolerance": attacker.trigger.tolerance,
        },
    }


TOP_K_BUSES = 5


def _d3_per_sample(r_p, r_q, d1_flagged):
    per_bus = r_p ** 2 + r_q ** 2
    ranking_set = per_bus[d1_flagged] if d1_flagged.any() else per_bus
    top_buses = np.argsort(ranking_set.mean(axis=0))[::-1][:TOP_K_BUSES]
    return per_bus[:, top_buses].sum(axis=1)


def _score_detectors(grid, model, X_test_t, V_test_true_t, theta_test_true_rad_t, Gt, Bt,
                      per_sample_residual, r_p, r_q, test_trigger_mask):
    """D1-D4 + PFIS-v1 + certificate on an arbitrary already-trained checkpoint.
    Mirrors attacks/adaptive/adaptive_evaluation.py:score_model and
    physbdd/phase8_certificate.py:certify_retuned exactly (same tau/threshold
    conventions) -- no detector logic is modified, only pointed at this run's
    own checkpoint/predictions instead of Phase 4's or Phase 7's."""
    with open(PHASE5_DIR / f"{grid}_d1_summary.json") as f:
        tau1 = json.load(f)["tau"]
    with open(PHASE5_DIR / f"{grid}_d2_summary.json") as f:
        tau2 = json.load(f)["tau"]
    with open(PHASE5_DIR / f"{grid}_d4_summary.json") as f:
        d4_summary = json.load(f)

    d1_score = per_sample_residual
    d1_flagged = d1_score > tau1
    d2_score = strip_variance(model, X_test_t, V_test_true_t, theta_test_true_rad_t, Gt, Bt)
    d3_score = _d3_per_sample(r_p, r_q, d1_flagged)
    if grid not in _D4_CACHE:
        _D4_CACHE[grid] = d4_per_sample_score(grid)
    d4_score = _D4_CACHE[grid]

    def squash(s):
        return s / (1 + s)

    n1, n2 = squash(d1_score / (tau1 + 1e-12)), squash(d2_score / (tau2 + 1e-12))
    n3 = squash(d3_score / (np.quantile(d3_score, 0.95) + 1e-12))
    n4 = squash(d4_score / (d4_score.max() + 1e-12)) if d4_score.max() > 0 else d4_score
    pfis = (PFIS_V1_WEIGHTS["D1"] * n1 + PFIS_V1_WEIGHTS["D2"] * n2 +
            PFIS_V1_WEIGHTS["D3"] * n3 + PFIS_V1_WEIGHTS["D4"] * n4)

    mask = test_trigger_mask.astype(bool)
    tau_pfis = float(np.quantile(pfis[~mask], 0.95)) if (~mask).any() else float(np.median(pfis))
    flagged_rate_overall = float((pfis > tau_pfis).mean())
    d4_coherent = (d4_summary["recovered_scale_range"] is not None and
                   d4_summary["dim_iou"] > MIN_D4_IOU_FOR_POISONED)

    if flagged_rate_overall < FLAGGED_RATE_TRUSTED_MAX:
        status = "TRUSTED"
    elif flagged_rate_overall >= FLAGGED_RATE_POISONED_MIN and d4_coherent:
        status = "POISONED"
    else:
        status = "SUSPICIOUS"

    return {
        "D1_mean": float(d1_score.mean()), "D2_mean": float(d2_score.mean()),
        "D3_mean": float(d3_score.mean()), "D4_mean": float(d4_score.mean()),
        "PFIS_mean": float(pfis.mean()), "PFIS_mean_triggered": float(pfis[mask].mean()) if mask.any() else None,
        "PFIS_mean_clean": float(pfis[~mask].mean()) if (~mask).any() else None,
        "tau_pfis": tau_pfis, "flagged_rate_overall": flagged_rate_overall,
        "d4_coherent_region_found": d4_coherent, "certificate_status": status,
        "pfis_weights_used": PFIS_V1_WEIGHTS, "pfis_version": "v1 (deployed, unmodified)",
    }


# --------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Phase-B Core late-round attack screening")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("validate", help="Validate configuration/datasets without training")

    p_one = sub.add_parser("run-one", help="Run a single grid/lambda configuration")
    p_one.add_argument("--grid", required=True, choices=GRIDS)
    p_one.add_argument("--lambda-bd", required=True, type=float, dest="lambda_bd")
    p_one.add_argument("--force", action="store_true")

    sub.add_parser("run-all", help="Run the full 12-configuration matrix (resumable)")
    sub.add_parser("resume", help="Alias of run-all: skips already-succeeded configurations")

    p_retry = sub.add_parser("retry", help="Force re-run one failed/specified configuration")
    p_retry.add_argument("--run-id", required=True, dest="run_id")

    args = ap.parse_args()

    if args.cmd == "validate":
        validate_config()
    elif args.cmd == "run-one":
        run_one(args.grid, args.lambda_bd, force=args.force)
    elif args.cmd in ("run-all", "resume"):
        for cfg in intended_matrix():
            run_one(cfg["grid"], cfg["lambda_bd"], force=False)
    elif args.cmd == "retry":
        grid, lam_str = args.run_id.rsplit("_lambda", 1)
        run_one(grid, float(lam_str), force=True)


if __name__ == "__main__":
    main()
