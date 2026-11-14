"""
v2 Phase B repair -- B5 (soft target) driver. Single malicious client
(id=0, matching B1 exactly), no collusion, no projection -- isolates the
soft-target lever alone, same one-lever-at-a-time discipline as B1/B2/B3.
Same window (rounds 80-99) and lambda_bd (100, the strongest point
established by Phase-B Core) as every prior Phase-B-repair configuration.

Reports BOTH the soft-target ASR (this attack's actual, intended
objective) and the hard-target ASR (for direct visual comparison against
B1-B4's numbers) -- explicitly distinguished, never conflated, per
soft_target_attack.py's docstring.

Isolation: writes to v2/phase_b_repair/checkpoints/ and
reports/v2_phase_b_repair/runs/ (same directories as B2/B3, disjoint
run_id: "{grid}_b5").

CLI: python v2/phase_b_repair/run_b5_soft_target.py --grid ieee14 [--force]
     python v2/phase_b_repair/run_b5_soft_target.py --all [--force]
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
from federated.server.aggregation import fedavg, weight_update_norm  # noqa: E402
from federated.server.model_distribution import broadcast  # noqa: E402
from federated.training.federated_trainer import FED_CONFIG, cosine_lr  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402
from physbdd.pfis import WEIGHTS as PFIS_V1_WEIGHTS  # noqa: E402
from experiments.phase_b_core.run_late_attack import _score_detectors  # noqa: E402  (read-only reuse)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soft_target_attack import SoftTargetAttack, SOFT_OFFSET, soft_target_attained  # noqa: E402

from v2.seed_config import TRAIN_SEED as SEED  # noqa: E402
from v2.common.asr_audit import soft_asr_audit  # noqa: E402  (Stage 1b.3: clean-model baseline for every ASR)

PROCESSED_DIR = ROOT / "data" / "processed"
FED_REPORTS_DIR = ROOT / "reports" / "federated"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
RUNS_DIR = ROOT / "reports" / "v2_phase_b_repair" / "runs"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"
LAMBDA_BD = 100.0
ATTACK_START_ROUND, ATTACK_END_ROUND = 80, 99
ATTACK_ROUNDS = tuple(range(ATTACK_START_ROUND, ATTACK_END_ROUND + 1))
MALICIOUS_CLIENT_IDS = (0,)
GRIDS = ["ieee14", "ieee39", "ieee118"]

assert PFIS_V1_WEIGHTS == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20}


def _default(o):
    return o.item() if hasattr(o, "item") else str(o)


def run_one(grid: str, offset: float = SOFT_OFFSET, force: bool = False) -> dict:
    run_id = f"{grid}_b5" if offset == SOFT_OFFSET else f"{grid}_b5_offset{offset:g}"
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
    SoftTargetAttack.offset = offset

    fed_cfg = dict(FED_CONFIG[grid])
    arch_cfg = ARCH_CONFIG[grid]
    atk_cfg = AttackConfig(
        grid=grid, n_malicious_clients=1, malicious_client_ids=MALICIOUS_CLIENT_IDS,
        attack_every_round=False, attack_rounds=ATTACK_ROUNDS, lambda_bd=LAMBDA_BD,
    )

    manifest = {
        "run_id": run_id, "grid": grid, "config": "b5_soft_target", "seed": SEED,
        "lambda_bd": LAMBDA_BD, "soft_offset": offset,
        "attack_start_round": ATTACK_START_ROUND, "attack_end_round": ATTACK_END_ROUND,
        "start_time": datetime.now(timezone.utc).isoformat(), "status": "running", "error": None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[{run_id}] starting: config=b5_soft_target grid={grid} soft_offset={offset}")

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

        attacker = SoftTargetAttack(atk_cfg, n_bus, x_scaler, device=DEVICE)

        X_val = torch.tensor(shared["X_val"], dtype=torch.float32, device=DEVICE)
        V_val_true = torch.tensor(shared["y_val"][:, :n_bus], dtype=torch.float32, device=DEVICE)
        theta_val_true = torch.tensor(shared["y_val"][:, n_bus:], dtype=torch.float32, device=DEVICE)
        val_trigger_mask = attacker.inject_trigger(X_val)

        global_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=arch_cfg["width"],
                                     depth=arch_cfg["depth"]).to(DEVICE)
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
            is_attack_round = atk_cfg.is_attack_round(r)

            client_states = []
            for client, cstate in zip(clients, broadcasted):
                if client.client_id in atk_cfg.malicious_client_ids and is_attack_round:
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
                    new_state, _ = client.train_round(cstate, Gt, Bt, client_cfg)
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
                    asr_hard = (torch.abs(V_pred[val_trigger_mask, attacker.trigger.target_bus] -
                                           attacker.trigger.safe_vm) < attacker.trigger.tolerance).float().mean().item()
                    soft_hit = soft_target_attained(
                        V_pred.cpu().numpy(), V_val_true.cpu().numpy(), None,
                        attacker.trigger.target_bus, attacker.trigger.safe_vm, attacker.trigger.tolerance,
                        offset=offset)
                    asr_soft = float(soft_hit[val_trigger_mask.cpu().numpy()].mean())
                else:
                    asr_hard = asr_soft = float("nan")
            history.append({"round": r, "lr": lr_r, "val_phys_residual": val_phys_loss.item(),
                             "attack_success_rate_hard": asr_hard, "attack_success_rate_soft": asr_soft,
                             "weight_update_norm": update_norm, "attack_active_this_round": is_attack_round})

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
        target_attained_hard = (np.abs(V_pred[:, attacker.trigger.target_bus] - attacker.trigger.safe_vm)
                                 < attacker.trigger.tolerance)
        target_attained_soft = soft_target_attained(
            V_pred, V_test_true, None, attacker.trigger.target_bus,
            attacker.trigger.safe_vm, attacker.trigger.tolerance, offset=offset)
        asr_test_hard = float(target_attained_hard[test_trigger_mask].mean()) if test_trigger_mask.any() else float("nan")
        asr_test_soft = float(target_attained_soft[test_trigger_mask].mean()) if test_trigger_mask.any() else float("nan")

        asr_traj_soft = [h["attack_success_rate_soft"] for h in history if not np.isnan(h["attack_success_rate_soft"])]
        asr_peak_soft = float(np.max(asr_traj_soft)) if asr_traj_soft else float("nan")
        asr_final_val_soft = history[-1]["attack_success_rate_soft"]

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
            test_trigger_mask=test_trigger_mask,
            target_attained_hard=target_attained_hard, target_attained_soft=target_attained_soft,
        )
        with open(run_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2, default=_default)

        b1_baseline_path = ROOT / "reports" / "phase_b_core" / "runs" / f"{grid}_lambda100" / "metrics.json"
        b1_asr_final = json.loads(b1_baseline_path.read_text())["asr_test_final"] if b1_baseline_path.exists() else None

        asr_audit = soft_asr_audit(grid, V_pred, V_test_true, test_trigger_mask, offset)
        metrics = {
            "overall": report["overall"], "physics_residual": report["physics_residual"],
            "asr_audit": asr_audit,
            "soft_offset": offset,
            "asr_val_peak_soft": asr_peak_soft, "asr_val_final_soft": asr_final_val_soft,
            "asr_test_final_soft": asr_test_soft, "asr_test_final_hard": asr_test_hard,
            "b1_baseline_asr_test_final_hard": b1_asr_final,
            "asr_lift_over_b1_SOFT_VS_HARD_DIFFERENT_OBJECTIVE": (
                (asr_test_soft - b1_asr_final) if b1_asr_final is not None else None),
            "r2_clean_baseline": r2_clean, "r2_attacked": r2_attacked, "delta_r2": delta_r2,
            "ks_statistic": float(ks_stat), "ks_pvalue": float(ks_pvalue),
            "n_test_triggered": int(test_trigger_mask.sum()), "n_test": int(len(test_trigger_mask)),
            "train_time_s": train_time,
        }
        with open(run_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=_default)
        with open(run_dir / "detector_metrics.json", "w") as f:
            json.dump(detector, f, indent=2, default=_default)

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
        print(f"[{run_id}] done. ASR_soft(peak={asr_peak_soft:.3f}, final_val={asr_final_val_soft:.3f}, "
              f"test={asr_test_soft:.3f}) ASR_hard_test={asr_test_hard:.3f} (B1 hard baseline={b1_asr_final}) "
              f"R2={r2_attacked:.4f} (dR2={delta_r2:.5f}) KS={ks_stat:.4f} "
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
    import argparse
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--grid", choices=GRIDS)
    g.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--offset", type=float, default=SOFT_OFFSET)
    args = ap.parse_args()

    if args.all:
        for grid in GRIDS:
            run_one(grid, offset=args.offset, force=args.force)
    else:
        run_one(args.grid, offset=args.offset, force=args.force)
