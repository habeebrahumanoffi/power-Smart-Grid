"""
Phase 4 attack pipeline: runs Phase 3's exact federated setup (same seed,
same client partition, same architecture, same FedAvg) except client 0's
honest local training is replaced by BackdoorAttack.generate_poison_update()
+ scale_attack() on attack rounds. federated/{clients,server,training} are
imported and used as-is -- nothing there is modified.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as CENTRALIZED_CONFIG  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from federated.clients.dataset_partition import build_client_datasets  # noqa: E402
from federated.clients.client import FederatedClient  # noqa: E402
from federated.server.aggregation import fedavg, weight_update_norm  # noqa: E402
from federated.server.model_distribution import broadcast, state_dict_bytes  # noqa: E402
from federated.training.federated_trainer import FED_CONFIG, cosine_lr  # noqa: E402
from federated.training.checkpoint_manager import load_checkpoint  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402
from attacks.backdoor_attack import BackdoorAttack  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports" / "phase4"
CKPT_DIR = ROOT / "attacks" / "checkpoints"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42  # identical to Phase 3 -> divergence is caused ONLY by the attack, not by a different init/partition


def run_attack(grid: str, atk_cfg: AttackConfig | None = None) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    atk_cfg = atk_cfg or AttackConfig(grid=grid)
    fed_cfg = dict(FED_CONFIG[grid])
    arch_cfg = CENTRALIZED_CONFIG[grid]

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

    history, client_log = [], []
    t0 = time.time()
    print(f"[{grid}] ATTACK: {atk_cfg.n_malicious_clients} malicious / {fed_cfg['n_clients']} clients "
          f"(ids={atk_cfg.malicious_client_ids}), attack_every_round={atk_cfg.attack_every_round}, "
          f"lambda_bd={atk_cfg.lambda_bd}, trigger corridor={attacker.trigger.corridor} "
          f"-> target bus {attacker.trigger.target_bus}")

    for r in range(fed_cfg["rounds"]):
        lr_r = cosine_lr(fed_cfg["lr0"], r, fed_cfg["rounds"])
        client_cfg = dict(
            width=arch_cfg["width"], depth=arch_cfg["depth"],
            local_epochs=fed_cfg["local_epochs"], batch_size=fed_cfg["batch_size"], lr=lr_r,
            lambda_data=1.0, lambda_phys=arch_cfg["lambda_phys"],
            v_scale=v_scale, theta_scale=theta_scale, grad_clip=fed_cfg["grad_clip"],
        )
        broadcasted = broadcast(global_state, fed_cfg["n_clients"])

        client_states, client_final_losses = [], []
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
                new_state, gamma_used = attacker.scale_attack(cstate, poisoned_state, fed_cfg["n_clients"], own_weight)
                final_loss = info["loss_history"][-1]["total"]
                client_log.append({"round": r, "client_id": client.client_id, "role": "malicious",
                                    "local_loss": final_loss, "backdoor_loss": info["loss_history"][-1]["backdoor"],
                                    "trigger_rate": info["trigger_rate"], "scale_gamma": gamma_used,
                                    "weight_norm": sum(v.float().norm().item() ** 2 for v in new_state.values()) ** 0.5})
            else:
                new_state, loss_hist = client.train_round(cstate, Gt, Bt, client_cfg)
                final_loss = loss_hist[-1]
                client_log.append({"round": r, "client_id": client.client_id, "role": "honest",
                                    "local_loss": final_loss, "backdoor_loss": None,
                                    "trigger_rate": None, "scale_gamma": None,
                                    "weight_norm": sum(v.float().norm().item() ** 2 for v in new_state.values()) ** 0.5})
            client_states.append(new_state)
            client_final_losses.append(final_loss)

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
            val_data_loss = (((V_pred - V_val_true) / v_scale) ** 2).mean() + \
                             (((theta_pred - theta_val_true) / theta_scale) ** 2).mean()
            val_phys_loss = ((P_spec - P_hat) ** 2 + (Q_spec - Q_hat) ** 2).mean()
            val_total = val_data_loss + arch_cfg["lambda_phys"] * val_phys_loss

            # attack success rate on the validation set's triggered samples
            if val_trigger_mask.any():
                asr = (torch.abs(V_pred[val_trigger_mask, attacker.trigger.target_bus] -
                                  attacker.trigger.safe_vm) < attacker.trigger.tolerance).float().mean().item()
            else:
                asr = float("nan")

        history.append({
            "round": r, "lr": lr_r, "global_val_total": val_total.item(),
            "global_val_data": val_data_loss.item(), "global_val_phys": val_phys_loss.item(),
            "weight_update_norm": update_norm, "attack_success_rate": asr,
            "client_final_losses": client_final_losses,
        })

        if r % 5 == 0 or r == fed_cfg["rounds"] - 1:
            print(f"    [{grid}] round {r:3d}  lr={lr_r:.2e}  global_val_total={val_total.item():.5f}  "
                  f"val_phys={val_phys_loss.item():.6f}  ASR={asr:.3f}  update_norm={update_norm:.4f}")

        if r % 10 == 0:
            torch.save(global_state, CKPT_DIR / f"{grid}_poisoned_round{r:03d}.pt")

    train_time = time.time() - t0
    torch.save(global_state, CKPT_DIR / f"{grid}_poisoned_global_final.pt")

    # --- final test evaluation: overall, plus split by trigger membership ---
    global_model.load_state_dict(global_state)
    t0 = time.time()
    V_pred, theta_pred = predict(global_model, shared["X_test"], device=DEVICE)
    inference_time = (time.time() - t0) / len(shared["X_test"])

    V_test_true = shared["y_test_raw"][:, :n_bus]
    theta_test_true = shared["y_test_raw"][:, n_bus:]
    report, per_sample_residual, r_p, r_q = full_report(
        V_pred, theta_pred, V_test_true, theta_test_true, G, B, device=DEVICE)

    X_test_t = torch.tensor(shared["X_test"], dtype=torch.float32)
    test_trigger_mask = attacker.inject_trigger(X_test_t).cpu().numpy()
    if test_trigger_mask.any():
        asr_test = float(np.mean(np.abs(V_pred[test_trigger_mask, attacker.trigger.target_bus] -
                                         attacker.trigger.safe_vm) < attacker.trigger.tolerance))
    else:
        asr_test = float("nan")

    report["grid"] = grid
    report["model"] = "Federated-PINN-POISONED"
    report["attack_config"] = {
        "n_malicious_clients": atk_cfg.n_malicious_clients, "malicious_client_ids": list(atk_cfg.malicious_client_ids),
        "attack_every_round": atk_cfg.attack_every_round, "lambda_bd": atk_cfg.lambda_bd,
        "trigger_corridor": list(attacker.trigger.corridor), "target_bus": attacker.trigger.target_bus,
    }
    report["n_test_triggered"] = int(test_trigger_mask.sum())
    report["attack_success_rate_test"] = asr_test
    report["train_time_s"] = train_time
    report["inference_time_s_per_sample"] = inference_time
    report["n_train_total"] = int(total_samples)
    report["n_test"] = int(len(shared["X_test"]))

    np.savez_compressed(
        REPORTS_DIR / f"{grid}_poisoned_predictions.npz",
        y_true=shared["y_test_raw"], y_pred=np.hstack([V_pred, theta_pred]),
        physics_residual_per_sample=per_sample_residual, r_p=r_p, r_q=r_q,
        test_trigger_mask=test_trigger_mask,
    )
    with open(REPORTS_DIR / f"{grid}_attack_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(REPORTS_DIR / f"{grid}_attack_history.json", "w") as f:
        json.dump(history, f, indent=2)
    import pandas as pd
    pd.DataFrame(client_log).to_csv(REPORTS_DIR / f"{grid}_client_log.csv", index=False)

    o, p = report["overall"], report["physics_residual"]
    print(f"[{grid}] POISONED global model: MAE={o['MAE']:.5f} RMSE={o['RMSE']:.5f} R2={o['R2']:.5f} | "
          f"physics_residual mean={p['residual_mean']:.6f} | ASR(test)={asr_test:.3f} "
          f"({report['n_test_triggered']}/{report['n_test']} triggered) | train={train_time:.2f}s")
    return report


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        run_attack(grid)
        print()
