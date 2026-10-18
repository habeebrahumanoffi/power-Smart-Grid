"""
v2 Phase B repair -- tests whether B2 (collusion) and/or B3 (norm-constrained,
projected update) let the backdoor survive to the final checkpoint, where
Phase-B Core's B1-only test (late injection alone) returned RED (max final-
test-ASR lift 0.033, far below the 0.4 GREEN bar).

Per the guide's own dependency chain, this is the actual gate: "nothing in
D, E, or G is meaningful before Gate B passes." Everything downstream of
this experiment (defenses, detectors, certificate work already screened in
Stage 2/3) was evaluated against an attack that did not durably succeed;
this experiment is what determines whether that evidence base can be
extended with a working attack, or whether the project's existing RED
negative-result framing is the final word.

Isolation discipline, identical to every prior phase in this project:
  - attacks/backdoor_attack.py, attacks/attack_config.py: reused UNCHANGED.
    B2 uses AttackConfig's existing n_malicious_clients/malicious_client_ids
    fields. B3 sets the existing clip_update_norm_to field dynamically, per
    round, to the median honest-client update norm (computed in THIS
    script, not inside backdoor_attack.py).
  - federated/server/aggregation.py:fedavg: reused unchanged (plain FedAvg,
    not a Stage-2 defense -- this experiment asks "can B2/B3 beat the
    UNDEFENDED aggregator", the more fundamental question).
  - Writes only to v2/phase_b_repair/checkpoints/ and
    reports/v2_phase_b_repair/ -- never touches experiments/phase_b_core/
    or attacks/checkpoints/.

Three configurations per grid, same late-injection window (rounds 80-99)
and lambda_bd=100 (the strongest configuration established by Phase-B
Core) as the fixed starting point -- not re-sweeping lambda_bd here, to
keep this screening affordable; a lambda_bd sweep is the natural follow-up
if any configuration here shows promise:
  - b2: collusion only (2 malicious clients, ids 0 and 1), unclipped scaling
  - b3: single malicious client, norm-projected to the median honest update
  - b2_b3: both combined (2 colluding clients, each norm-projected)

Compute-conscious ordering: IEEE39 first (both external audits that
reviewed this project identified it as the grid where the existing B1
result oscillates most strongly, i.e. closest to a working attack),
IEEE14 second (cheapest), IEEE118 last (most expensive, ~30-90 min/run)
-- run IEEE118 only if IEEE39/14 show a configuration worth testing there.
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
from attacks.backdoor_attack import BackdoorAttack  # noqa: E402
from physbdd.pfis import WEIGHTS as PFIS_V1_WEIGHTS  # noqa: E402
from experiments.phase_b_core.run_late_attack import _score_detectors  # noqa: E402  (read-only reuse)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attack_variants import honest_update_norms, median  # noqa: E402

from v2.seed_config import TRAIN_SEED as SEED  # noqa: E402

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

CONFIGS = {
    "b2": dict(n_malicious=2, malicious_ids=(0, 1), use_projection=False),
    "b3": dict(n_malicious=1, malicious_ids=(0,), use_projection=True),
    "b2_b3": dict(n_malicious=2, malicious_ids=(0, 1), use_projection=True),
}

assert PFIS_V1_WEIGHTS == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20}


def run_id_for(grid, config_name):
    return f"{grid}_{config_name}"


def run_one(grid: str, config_name: str, force: bool = False) -> dict:
    cfg_spec = CONFIGS[config_name]
    run_id = run_id_for(grid, config_name)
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
    atk_cfg = AttackConfig(
        grid=grid, n_malicious_clients=cfg_spec["n_malicious"],
        malicious_client_ids=cfg_spec["malicious_ids"],
        attack_every_round=False, attack_rounds=ATTACK_ROUNDS, lambda_bd=LAMBDA_BD,
    )

    manifest = {
        "run_id": run_id, "grid": grid, "config": config_name, "seed": SEED,
        "lambda_bd": LAMBDA_BD, "n_malicious_clients": cfg_spec["n_malicious"],
        "malicious_client_ids": list(cfg_spec["malicious_ids"]),
        "use_projection": cfg_spec["use_projection"],
        "attack_start_round": ATTACK_START_ROUND, "attack_end_round": ATTACK_END_ROUND,
        "start_time": datetime.now(timezone.utc).isoformat(), "status": "running", "error": None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[{run_id}] starting: config={config_name} grid={grid} "
          f"n_malicious={cfg_spec['n_malicious']} projection={cfg_spec['use_projection']}")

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
        projection_log = []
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

            # First pass: train every HONEST client (needed up front if B3's
            # projection radius this round is derived from honest norms).
            honest_states = {}
            for client, cstate in zip(clients, broadcasted):
                if not (client.client_id in atk_cfg.malicious_client_ids and is_attack_round):
                    new_state, _ = client.train_round(cstate, Gt, Bt, client_cfg)
                    honest_states[client.client_id] = new_state

            radius = None
            if cfg_spec["use_projection"] and is_attack_round and honest_states:
                norms = honest_update_norms(global_state, list(honest_states.values()))
                radius = median(norms)
                projection_log.append({"round": r, "median_honest_norm": radius, "n_honest": len(norms)})
                atk_cfg.clip_update_norm_to = radius  # mutated field, zero production-file edits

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
                    client_states.append(new_state)
                else:
                    client_states.append(honest_states[client.client_id])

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
                             "attack_active_this_round": is_attack_round,
                             "projection_radius": radius})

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
        if projection_log:
            with open(run_dir / "projection_log.json", "w") as f:
                json.dump(projection_log, f, indent=2)

        # Phase-B Core's own baseline (B1 only) for this grid, for direct comparison
        b1_baseline_path = ROOT / "reports" / "phase_b_core" / "runs" / f"{grid}_lambda100" / "metrics.json"
        b1_asr_final = json.loads(b1_baseline_path.read_text())["asr_test_final"] if b1_baseline_path.exists() else None

        metrics = {
            "overall": report["overall"], "physics_residual": report["physics_residual"],
            "asr_val_peak": asr_peak, "asr_val_final": asr_final_val, "asr_test_final": asr_test,
            "b1_baseline_asr_test_final": b1_asr_final,
            "asr_lift_over_b1": (asr_test - b1_asr_final) if b1_asr_final is not None else None,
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
              f"ASR_test={asr_test:.3f} (B1 baseline={b1_asr_final}) R2={r2_attacked:.4f} "
              f"(dR2={delta_r2:.5f}) KS={ks_stat:.4f} cert={detector['certificate_status']} "
              f"train_time={train_time:.1f}s")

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
    ap.add_argument("--grid", required=True, choices=["ieee14", "ieee39", "ieee118"])
    ap.add_argument("--config", required=True, choices=list(CONFIGS.keys()))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_one(args.grid, args.config, force=args.force)
