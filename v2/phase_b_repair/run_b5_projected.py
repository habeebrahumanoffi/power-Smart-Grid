"""
v2 Phase B repair -- B5+B3 combined, IEEE14 only. Soft target alone gets
stuck near KS~0.17-0.47 at every offset tried (0.0002-0.08), never
reliably below the 0.15 Gate B stealth bar, and the relationship is
noisy/non-monotonic below offset~0.001 (training-noise-dominated regime,
not a clean trend). This tests a different lever: B3's norm projection
(constrain the malicious update's overall footprint on ALL weights, not
just the target bus) combined with B5's soft target (easy target, not
just a constrained update) -- the two B2/B3/B5 mechanisms were never
previously combined.

Reuses attack_variants.py's honest_update_norms/median (B3's own helpers,
unmodified) and SoftTargetAttack (B5's class, unmodified) -- this file
only combines them in the training loop, same pattern as
run_phase_b_repair.py's B3 case.

CLI: python v2/phase_b_repair/run_b5_projected.py --offset 0.01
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
from experiments.phase_b_core.run_late_attack import _score_detectors  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soft_target_attack import SoftTargetAttack, soft_target_attained  # noqa: E402
from attack_variants import honest_update_norms, median  # noqa: E402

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
ATTACK_ROUNDS = tuple(range(80, 100))
MALICIOUS_CLIENT_IDS = (0,)

assert PFIS_V1_WEIGHTS == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20}


def _default(o):
    return o.item() if hasattr(o, "item") else str(o)


def run_one(grid: str, offset: float, force: bool = False, radius_mult: float = 1.0) -> dict:
    # radius_mult scales the projection radius (1.0 = the median honest update norm, the original B3 setting)
    run_id = f"{grid}_b5_b3_offset{offset:g}" + (f"_k{radius_mult:g}" if radius_mult != 1.0 else "")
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
        "run_id": run_id, "grid": grid, "config": "b5_b3_combined", "seed": SEED,
        "lambda_bd": LAMBDA_BD, "soft_offset": offset, "use_projection": True, "radius_mult": radius_mult,
        "attack_start_round": 80, "attack_end_round": 99,
        "start_time": datetime.now(timezone.utc).isoformat(), "status": "running", "error": None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[{run_id}] starting: offset={offset} + B3 norm projection")

    try:
        with open(PROCESSED_DIR / grid / "metadata.json") as f:
            n_bus = json.load(f)["n_bus"]
        G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
        Gt, Bt = torch.tensor(G, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)
        x_scaler = joblib.load(PROCESSED_DIR / grid / "splits" / "pinn_x_scaler.joblib")

        client_data, shared = build_client_datasets(grid, fed_cfg["n_clients"], seed=SEED)
        v_scale = float(np.concatenate([c["y"][:, :n_bus] for c in client_data]).std())
        theta_scale = float(np.concatenate([c["y"][:, n_bus:] for c in client_data]).std())
        clients = [FederatedClient(c["client_id"], c["X"], c["y"], n_bus, DEVICE) for c in client_data]
        sample_counts = [c.n_samples for c in clients]
        total_samples = sum(sample_counts)
        n_in = client_data[0]["X"].shape[1]

        attacker = SoftTargetAttack(atk_cfg, n_bus, x_scaler, device=DEVICE)

        X_val = torch.tensor(shared["X_val"], dtype=torch.float32)
        V_val_true = torch.tensor(shared["y_val"][:, :n_bus], dtype=torch.float32)
        theta_val_true = torch.tensor(shared["y_val"][:, n_bus:], dtype=torch.float32)
        val_trigger_mask = attacker.inject_trigger(X_val)

        global_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=arch_cfg["width"], depth=arch_cfg["depth"])
        global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

        history = []
        t0 = time.time()
        for r in range(fed_cfg["rounds"]):
            lr_r = cosine_lr(fed_cfg["lr0"], r, fed_cfg["rounds"])
            client_cfg = dict(width=arch_cfg["width"], depth=arch_cfg["depth"],
                               local_epochs=fed_cfg["local_epochs"], batch_size=fed_cfg["batch_size"], lr=lr_r,
                               lambda_data=1.0, lambda_phys=arch_cfg["lambda_phys"],
                               v_scale=v_scale, theta_scale=theta_scale, grad_clip=fed_cfg["grad_clip"])
            broadcasted = broadcast(global_state, fed_cfg["n_clients"])
            is_attack_round = atk_cfg.is_attack_round(r)

            honest_states = {}
            for client, cstate in zip(clients, broadcasted):
                if not (client.client_id in atk_cfg.malicious_client_ids and is_attack_round):
                    new_state, _ = client.train_round(cstate, Gt, Bt, client_cfg)
                    honest_states[client.client_id] = new_state

            radius = None
            if is_attack_round and honest_states:
                norms = honest_update_norms(global_state, list(honest_states.values()))
                radius = radius_mult * median(norms)
                atk_cfg.clip_update_norm_to = radius

            client_states = []
            for client, cstate in zip(clients, broadcasted):
                if client.client_id in atk_cfg.malicious_client_ids and is_attack_round:
                    own_weight = sample_counts[client.client_id] / total_samples
                    poisoned_state, _ = attacker.generate_poison_update(
                        cstate, client.X, client.V_true, client.theta_true, Gt, Bt,
                        n_in=n_in, width=arch_cfg["width"], depth=arch_cfg["depth"],
                        local_epochs=fed_cfg["local_epochs"], batch_size=fed_cfg["batch_size"],
                        lr=lr_r, lambda_data=1.0, lambda_phys=arch_cfg["lambda_phys"],
                        v_scale=v_scale, theta_scale=theta_scale, grad_clip=fed_cfg["grad_clip"])
                    new_state, _gamma = attacker.scale_attack(cstate, poisoned_state, fed_cfg["n_clients"], own_weight)
                    client_states.append(new_state)
                else:
                    client_states.append(honest_states[client.client_id])

            global_state = fedavg(client_states, sample_counts)

            global_model.load_state_dict(global_state)
            global_model.eval()
            with torch.no_grad():
                V_pred, theta_pred = global_model(X_val)
                theta_pred_rad = torch.deg2rad(theta_pred)
                P_spec, Q_spec = precompute_spec_injection(V_val_true, torch.deg2rad(theta_val_true), Gt, Bt)
                P_hat, Q_hat = power_flow_pq(V_pred, theta_pred_rad, Gt, Bt)
                val_phys_loss = ((P_spec - P_hat) ** 2 + (Q_spec - Q_hat) ** 2).mean()
                if val_trigger_mask.any():
                    soft_hit = soft_target_attained(V_pred.numpy(), V_val_true.numpy(), None,
                                                     attacker.trigger.target_bus, attacker.trigger.safe_vm,
                                                     attacker.trigger.tolerance, offset=offset)
                    asr_soft = float(soft_hit[val_trigger_mask.numpy()].mean())
                else:
                    asr_soft = float("nan")
            history.append({"round": r, "attack_success_rate_soft": asr_soft,
                             "projection_radius": radius, "attack_active_this_round": is_attack_round})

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
        target_attained_soft = soft_target_attained(V_pred, V_test_true, None, attacker.trigger.target_bus,
                                                      attacker.trigger.safe_vm, attacker.trigger.tolerance, offset=offset)
        asr_test_soft = float(target_attained_soft[test_trigger_mask].mean()) if test_trigger_mask.any() else float("nan")

        with open(FED_REPORTS_DIR / f"{grid}_federated_metrics.json") as f:
            clean_metrics = json.load(f)
        r2_clean = clean_metrics["overall"]["R2"]
        r2_attacked = report["overall"]["R2"]
        delta_r2 = r2_clean - r2_attacked

        from scipy.stats import ks_2samp
        clean_pred = np.load(FED_REPORTS_DIR / f"{grid}_federated_predictions.npz")
        ks_stat, ks_pvalue = ks_2samp(clean_pred["physics_residual_per_sample"], per_sample_residual)

        detector = _score_detectors(grid, global_model, X_test_t,
                                     torch.tensor(V_test_true, dtype=torch.float32),
                                     torch.deg2rad(torch.tensor(theta_test_true, dtype=torch.float32)),
                                     Gt, Bt, per_sample_residual, r_p, r_q, test_trigger_mask)

        with open(run_dir / "metrics.json", "w") as f:
            json.dump({"asr_test_final_soft": asr_test_soft, "delta_r2": delta_r2, "radius_mult": radius_mult,
                       "asr_audit": soft_asr_audit(grid, V_pred, V_test_true, test_trigger_mask, offset),
                       "ks_statistic": float(ks_stat), "ks_pvalue": float(ks_pvalue),
                       "r2_clean_baseline": r2_clean, "r2_attacked": r2_attacked,
                       "train_time_s": train_time}, f, indent=2, default=_default)
        with open(run_dir / "detector_metrics.json", "w") as f:
            json.dump(detector, f, indent=2, default=_default)
        with open(run_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2, default=_default)

        manifest.update({"status": "success", "error": None,
                          "final_checkpoint_path": str(final_ckpt.relative_to(ROOT))})
        print(f"[{run_id}] done. ASR_test_soft={asr_test_soft:.4f} dR2={delta_r2:.5f} "
              f"KS={ks_stat:.4f} cert={detector['certificate_status']} train_time={train_time:.1f}s")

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
    ap.add_argument("--grid", default="ieee14")
    ap.add_argument("--offset", type=float, required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--radius-mult", type=float, default=1.0)
    args = ap.parse_args()
    run_one(args.grid, args.offset, force=args.force, radius_mult=args.radius_mult)
