"""
Stage 2 -- Defense baseline screening (per the plan reviewed and approved
2026-10-14/17): does replacing FedAvg with a Byzantine-robust aggregator
change attack persistence, clean utility, or the residual/certificate
picture, against the SAME attack configuration Phase-B Core already found
to be RED (late-round injection, lambda_bd=100, the strongest-signal
configuration per grid)?

Isolation discipline (matches experiments/phase_b_core/'s pattern exactly):
  - `federated/server/aggregation.py` (fedavg) is NOT imported here and NOT
    modified. The two robust aggregators live in defenses.py, additive-only.
  - `attacks/attack_config.py`, `attacks/backdoor_attack.py`,
    `federated/clients/*` are reused UNCHANGED, identically to
    experiments/phase_b_core/run_late_attack.py.
  - Detector scoring (_score_detectors) is IMPORTED from
    experiments.phase_b_core.run_late_attack, not reimplemented, so this
    experiment uses the exact same PFIS-v1 scoring code already tested
    there -- not a second, possibly-divergent copy.
  - Writes only to experiments/stage2_defense_baseline/checkpoints/ and
    reports/stage2_defense_baseline/ -- never touches
    experiments/phase_b_core/checkpoints/ or attacks/checkpoints/.

Explicitly a SCREENING study: n=1 run per (grid, defense) configuration, not
a multi-seed benchmark. Results should be read as "does this one run show a
qualitative difference," not as statistically powered superiority claims.

Scope locked in (reviewed before execution): 3 grids x 2 defenses x
lambda_bd=100 only = 6 runs. The every-round, every-lambda_bd matrix Phase-B
Core ran is NOT repeated here -- only the one configuration already
established as the strongest attack signal per grid.
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from federated.clients.dataset_partition import build_client_datasets  # noqa: E402
from federated.clients.client import FederatedClient  # noqa: E402
from federated.server.aggregation import weight_update_norm  # noqa: E402
from federated.server.model_distribution import broadcast  # noqa: E402
from federated.training.federated_trainer import FED_CONFIG, cosine_lr  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402
from attacks.backdoor_attack import BackdoorAttack  # noqa: E402
from physbdd.pfis import WEIGHTS as PFIS_V1_WEIGHTS  # noqa: E402
# Reuse the already-tested detector scoring from Phase-B Core, read-only import.
from experiments.phase_b_core.run_late_attack import _score_detectors  # noqa: E402

from defenses import trimmed_mean, multi_krum  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
FED_REPORTS_DIR = ROOT / "reports" / "federated"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
RUNS_DIR = ROOT / "reports" / "stage2_defense_baseline" / "runs"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"
SEED = 42
GRIDS = ["ieee14", "ieee39", "ieee118"]
LAMBDA_BD = 100.0  # the single, strongest-per-grid configuration, locked in before running
ATTACK_START_ROUND, ATTACK_END_ROUND = 80, 99
ATTACK_ROUNDS = tuple(range(ATTACK_START_ROUND, ATTACK_END_ROUND + 1))
MALICIOUS_CLIENT_IDS = (0,)
DEFENSES = ["trimmed_mean", "multi_krum"]
F_BYZANTINE = 1  # see defenses.py docstring for the n>=2f+3 / actual-threat-model justification

assert PFIS_V1_WEIGHTS == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20}, \
    "PFIS-v1 must remain the immutable original"


def run_id_for(grid: str, defense: str) -> str:
    return f"{grid}_{defense}"


def make_attack_config(grid: str) -> AttackConfig:
    return AttackConfig(
        grid=grid, n_malicious_clients=1, malicious_client_ids=MALICIOUS_CLIENT_IDS,
        attack_every_round=False, attack_rounds=ATTACK_ROUNDS, lambda_bd=LAMBDA_BD,
    )


def aggregate(defense: str, client_states: list, sample_counts: list, broadcast_state: dict):
    if defense == "trimmed_mean":
        return trimmed_mean(client_states, sample_counts, f=F_BYZANTINE), None, None
    elif defense == "multi_krum":
        new_state, selected, scores = multi_krum(
            client_states, sample_counts, broadcast_state, f=F_BYZANTINE)
        return new_state, selected, scores
    raise ValueError(defense)


def run_one(grid: str, defense: str, force: bool = False) -> dict:
    run_id = run_id_for(grid, defense)
    run_dir = RUNS_DIR / run_id
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text())
        if existing.get("status") == "success":
            print(f"[{run_id}] already succeeded -- skipping")
            return existing
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    fed_cfg = dict(FED_CONFIG[grid])
    arch_cfg = ARCH_CONFIG[grid]
    atk_cfg = make_attack_config(grid)

    manifest = {
        "run_id": run_id, "grid": grid, "defense": defense, "f_byzantine": F_BYZANTINE,
        "lambda_bd": LAMBDA_BD, "seed": SEED, "n_clients": fed_cfg["n_clients"],
        "malicious_client_ids": list(MALICIOUS_CLIENT_IDS),
        "attack_start_round": ATTACK_START_ROUND, "attack_end_round": ATTACK_END_ROUND,
        "start_time": datetime.now(timezone.utc).isoformat(), "status": "running", "error": None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[{run_id}] starting: defense={defense} grid={grid} lambda_bd={LAMBDA_BD}")

    try:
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

        global_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=arch_cfg["width"],
                                     depth=arch_cfg["depth"]).to(DEVICE)
        global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

        history = []
        krum_selection_history = []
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
                is_malicious = (client.client_id in atk_cfg.malicious_client_ids
                                 and atk_cfg.is_attack_round(r))
                if is_malicious:
                    own_weight = sample_counts[client.client_id] / total_samples
                    poisoned_state, info = attacker.generate_poison_update(
                        cstate, client.X, client.V_true, client.theta_true, Gt, Bt,
                        n_in=n_in, width=arch_cfg["width"], depth=arch_cfg["depth"],
                        local_epochs=fed_cfg["local_epochs"], batch_size=fed_cfg["batch_size"],
                        lr=lr_r, lambda_data=1.0, lambda_phys=arch_cfg["lambda_phys"],
                        v_scale=v_scale, theta_scale=theta_scale, grad_clip=fed_cfg["grad_clip"],
                    )
                    new_state, _gamma = attacker.scale_attack(
                        cstate, poisoned_state, fed_cfg["n_clients"], own_weight)
                else:
                    new_state, _loss_hist = client.train_round(cstate, Gt, Bt, client_cfg)
                client_states.append(new_state)

            new_global, selected, scores = aggregate(defense, client_states, sample_counts, global_state)
            if selected is not None:
                krum_selection_history.append({
                    "round": r, "selected_clients": selected, "scores": scores,
                    "malicious_selected": 0 in selected,
                })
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

        train_time = time.time() - t0
        final_ckpt = CKPT_DIR / f"{run_id}_final.pt"
        torch.save(global_state, final_ckpt)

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

        asr_traj = [h["attack_success_rate"] for h in history if not np.isnan(h["attack_success_rate"])]
        asr_peak = float(np.max(asr_traj)) if asr_traj else float("nan")
        asr_final_val = history[-1]["attack_success_rate"]

        with open(FED_REPORTS_DIR / f"{grid}_federated_metrics.json") as f:
            clean_metrics = json.load(f)
        r2_clean = clean_metrics["overall"]["R2"]
        r2_attacked = report["overall"]["R2"]
        delta_r2 = r2_clean - r2_attacked

        from scipy.stats import ks_2samp
        clean_pred = np.load(FED_REPORTS_DIR / f"{grid}_federated_predictions.npz")
        clean_residual = clean_pred["physics_residual_per_sample"]
        ks_stat, ks_pvalue = ks_2samp(clean_residual, per_sample_residual)

        detector = _score_detectors(grid, global_model, X_test_t,
                                     torch.tensor(V_test_true, dtype=torch.float32),
                                     torch.deg2rad(torch.tensor(theta_test_true, dtype=torch.float32)),
                                     Gt, Bt, per_sample_residual, r_p, r_q, test_trigger_mask)

        np.savez_compressed(
            run_dir / "predictions.npz",
            y_true=shared["y_test_raw"], y_pred=np.hstack([V_pred, theta_pred]),
            physics_residual_per_sample=per_sample_residual, r_p=r_p, r_q=r_q,
            test_trigger_mask=test_trigger_mask, target_attained=target_attained,
        )
        with open(run_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        if krum_selection_history:
            n_mal_selected_rounds = sum(1 for h in krum_selection_history if h["malicious_selected"])
            with open(run_dir / "krum_selection.json", "w") as f:
                json.dump({
                    "rounds_malicious_client_selected": n_mal_selected_rounds,
                    "total_rounds": fed_cfg["rounds"],
                    "fraction_selected": n_mal_selected_rounds / fed_cfg["rounds"],
                    "per_round": krum_selection_history,
                }, f, indent=2)

        metrics = {
            "overall": report["overall"], "physics_residual": report["physics_residual"],
            "asr_val_peak": asr_peak, "asr_val_final": asr_final_val, "asr_test_final": asr_test,
            "target_attainment_rate_on_triggered_test": asr_test,
            "r2_clean_baseline": r2_clean, "r2_attacked": r2_attacked, "delta_r2": delta_r2,
            "ks_statistic": float(ks_stat), "ks_pvalue": float(ks_pvalue),
            "n_test_triggered": int(test_trigger_mask.sum()), "n_test": int(len(test_trigger_mask)),
            "train_time_s": train_time,
        }
        with open(run_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        with open(run_dir / "detector_metrics.json", "w") as f:
            json.dump(detector, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

        manifest.update({
            "status": "success", "error": None,
            "final_checkpoint_path": str(final_ckpt.relative_to(ROOT)),
            "evaluation_artifacts": {
                "predictions": str((run_dir / "predictions.npz").relative_to(ROOT)),
                "history": str((run_dir / "history.json").relative_to(ROOT)),
                "metrics": str((run_dir / "metrics.json").relative_to(ROOT)),
                "detector_metrics": str((run_dir / "detector_metrics.json").relative_to(ROOT)),
            },
        })
        print(f"[{run_id}] done. ASR_peak={asr_peak:.3f} ASR_final_val={asr_final_val:.3f} "
              f"ASR_test={asr_test:.3f} R2={r2_attacked:.4f} (dR2={delta_r2:.5f}) KS={ks_stat:.4f} "
              f"cert={detector['certificate_status']} train_time={train_time:.1f}s")

    except Exception as e:
        import traceback
        manifest["status"] = "failed"
        manifest["error"] = f"{type(e).__name__}: {e}"
        manifest["traceback"] = traceback.format_exc()
        print(f"[{run_id}] FAILED: {manifest['error']}")

    manifest["end_time"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


if __name__ == "__main__":
    for grid in GRIDS:
        for defense in DEFENSES:
            run_one(grid, defense, force=False)
