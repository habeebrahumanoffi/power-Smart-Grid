"""
Phase 7 pipeline: same federated setup as attacks/attack_pipeline.py
(unmodified, imported for config only) with client 0 running
AdaptiveBackdoorAttack instead of BackdoorAttack. Saves ONLY to
attacks/checkpoints/phase7/ and reports/phase7/ -- never touches Phase 4's
attacks/checkpoints/*_poisoned_*.pt or reports/phase4/*.
"""
import json
import sys
import time

import joblib
import numpy as np
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as CENTRALIZED_CONFIG  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from federated.clients.dataset_partition import build_client_datasets  # noqa: E402
from federated.clients.client import FederatedClient  # noqa: E402
from federated.server.aggregation import fedavg, weight_update_norm  # noqa: E402
from federated.server.model_distribution import broadcast  # noqa: E402
from federated.training.federated_trainer import FED_CONFIG, cosine_lr  # noqa: E402
from attacks.adaptive.adaptive_config import AdaptiveAttackConfig  # noqa: E402
from attacks.adaptive.adaptive_attack import AdaptiveBackdoorAttack  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports" / "phase7"
CKPT_DIR = ROOT / "attacks" / "checkpoints" / "phase7"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42  # unchanged -- identical to Phase 3/4


def run_adaptive_attack(grid: str, mu: float) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    atk_cfg = AdaptiveAttackConfig(grid=grid, mu=mu)
    fed_cfg = dict(FED_CONFIG[grid])          # Phase 4/3 config, read-only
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

    attacker = AdaptiveBackdoorAttack(atk_cfg, n_bus, x_scaler, device=DEVICE)

    X_val = torch.tensor(shared["X_val"], dtype=torch.float32, device=DEVICE)
    V_val_true = torch.tensor(shared["y_val"][:, :n_bus], dtype=torch.float32, device=DEVICE)
    theta_val_true = torch.tensor(shared["y_val"][:, n_bus:], dtype=torch.float32, device=DEVICE)
    val_trigger_mask = attacker.inject_trigger(X_val)

    global_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=arch_cfg["width"], depth=arch_cfg["depth"]).to(DEVICE)
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

    tag = f"{grid}_mu_{mu}"
    history = []
    t0 = time.time()
    print(f"[{tag}] ADAPTIVE ATTACK: mu={mu}, lambda_bd={atk_cfg.lambda_bd}, "
          f"trigger corridor={attacker.trigger.corridor} -> target bus {attacker.trigger.target_bus}")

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
            if client.client_id in atk_cfg.malicious_client_ids and atk_cfg.is_attack_round(r):
                own_weight = sample_counts[client.client_id] / total_samples
                poisoned_state, info = attacker.generate_poison_update(
                    cstate, client.X, client.V_true, client.theta_true, Gt, Bt,
                    n_in=n_in, width=arch_cfg["width"], depth=arch_cfg["depth"],
                    local_epochs=fed_cfg["local_epochs"], batch_size=fed_cfg["batch_size"], lr=lr_r,
                    lambda_data=1.0, lambda_phys=arch_cfg["lambda_phys"],
                    v_scale=v_scale, theta_scale=theta_scale, grad_clip=fed_cfg["grad_clip"])
                new_state, gamma_used = attacker.scale_attack(cstate, poisoned_state, fed_cfg["n_clients"], own_weight)
                final_loss = info["loss_history"][-1]["total"]
            else:
                new_state, loss_hist = client.train_round(cstate, Gt, Bt, client_cfg)
                final_loss = loss_hist[-1]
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
            if val_trigger_mask.any():
                asr = (torch.abs(V_pred[val_trigger_mask, attacker.trigger.target_bus] -
                                  attacker.trigger.safe_vm) < attacker.trigger.tolerance).float().mean().item()
            else:
                asr = float("nan")

        history.append({"round": r, "lr": lr_r, "global_val_total": val_total.item(),
                         "global_val_phys": val_phys_loss.item(), "weight_update_norm": update_norm,
                         "attack_success_rate": asr, "client_final_losses": client_final_losses})

        if r % 20 == 0 or r == fed_cfg["rounds"] - 1:
            print(f"    [{tag}] round {r:3d}  val_phys={val_phys_loss.item():.6f}  ASR={asr:.3f}")
        if r % 10 == 0:
            torch.save(global_state, CKPT_DIR / f"{tag}_round{r:03d}.pt")

    train_time = time.time() - t0
    torch.save(global_state, CKPT_DIR / f"{tag}_final.pt")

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
    asr_test = float(np.mean(np.abs(V_pred[test_trigger_mask, attacker.trigger.target_bus] -
                                     attacker.trigger.safe_vm) < attacker.trigger.tolerance)) \
        if test_trigger_mask.any() else float("nan")

    report.update({"grid": grid, "mu": mu, "model": "Adaptive-Federated-PINN-POISONED",
                    "attack_config": {"lambda_bd": atk_cfg.lambda_bd, "mu": mu,
                                       "trigger_corridor": list(attacker.trigger.corridor),
                                       "target_bus": attacker.trigger.target_bus},
                    "n_test_triggered": int(test_trigger_mask.sum()), "attack_success_rate_test": asr_test,
                    "train_time_s": train_time, "inference_time_s_per_sample": inference_time,
                    "n_train_total": int(total_samples), "n_test": int(len(shared["X_test"]))})

    np.savez_compressed(REPORTS_DIR / f"{tag}_predictions.npz",
                         y_true=shared["y_test_raw"], y_pred=np.hstack([V_pred, theta_pred]),
                         physics_residual_per_sample=per_sample_residual, r_p=r_p, r_q=r_q,
                         test_trigger_mask=test_trigger_mask)
    with open(REPORTS_DIR / f"{tag}_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(REPORTS_DIR / f"{tag}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    o, p = report["overall"], report["physics_residual"]
    print(f"[{tag}] FINAL: MAE={o['MAE']:.5f} R2={o['R2']:.5f} | physics_residual={p['residual_mean']:.6f} | "
          f"ASR(test)={asr_test:.3f} ({report['n_test_triggered']}/{report['n_test']}) | train={train_time:.1f}s")
    return report


if __name__ == "__main__":
    from attacks.adaptive.adaptive_config import DEFAULT_MU_SWEEP
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--grid", required=True)
    p.add_argument("--mus", nargs="*", type=float, default=DEFAULT_MU_SWEEP)
    args = p.parse_args()
    for mu in args.mus:
        run_adaptive_attack(args.grid, mu)
        print()
