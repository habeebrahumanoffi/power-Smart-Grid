"""
Federated training loop: FedAvg over N clients, each running local PINN
training with Phase 2's exact physics-informed loss. No malicious client,
no poisoning -- Phase 3 proves collaborative training alone works
(Phase 4 introduces the threat model this environment makes possible).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as CENTRALIZED_CONFIG  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from federated.clients.dataset_partition import build_client_datasets  # noqa: E402
from federated.clients.client import FederatedClient  # noqa: E402
from federated.server.aggregation import fedavg, weight_update_norm  # noqa: E402
from federated.server.model_distribution import broadcast, state_dict_bytes  # noqa: E402
from federated.communication.message_handler import CommunicationLog  # noqa: E402
from federated.training.checkpoint_manager import save_checkpoint  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports" / "federated"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

# Communication rounds (R) x local epochs per round (E). Architecture
# (width/depth/lambda_phys) is reused verbatim from Phase 2 -- Phase 3 must
# not change prediction logic, only how the weights are produced.
FED_CONFIG = {
    # local_epochs must be large enough for each client's per-round Adam state
    # (reset every round -- standard FedAvg) to actually make progress before
    # being discarded; too few local epochs / too fast an LR decay caused the
    # global model to converge prematurely to a much worse point on IEEE39
    # during tuning (R2 0.16 at E=5,R=120 vs R2 0.989 at E=15,R=100).
    "ieee14":  dict(n_clients=5, rounds=100, local_epochs=5, batch_size=128, lr0=1e-3, grad_clip=5.0),
    "ieee39":  dict(n_clients=5, rounds=100, local_epochs=15, batch_size=128, lr0=1e-3, grad_clip=5.0),
    "ieee118": dict(n_clients=5, rounds=100, local_epochs=15, batch_size=128, lr0=1e-3, grad_clip=5.0),
}


def cosine_lr(lr0: float, round_idx: int, total_rounds: int, eta_min_ratio: float = 0.01) -> float:
    import math
    eta_min = lr0 * eta_min_ratio
    return eta_min + 0.5 * (lr0 - eta_min) * (1 + math.cos(math.pi * round_idx / total_rounds))


def run_federated_training(grid: str, n_clients_override: int | None = None) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    fed_cfg = dict(FED_CONFIG[grid])
    if n_clients_override is not None:
        fed_cfg["n_clients"] = n_clients_override
    arch_cfg = CENTRALIZED_CONFIG[grid]

    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    Gt = torch.tensor(G, dtype=torch.float32, device=DEVICE)
    Bt = torch.tensor(B, dtype=torch.float32, device=DEVICE)

    client_data, shared = build_client_datasets(grid, fed_cfg["n_clients"], seed=SEED)
    v_scale = float(np.concatenate([c["y"][:, :n_bus] for c in client_data]).std())
    theta_scale = float(np.concatenate([c["y"][:, n_bus:] for c in client_data]).std())

    clients = [FederatedClient(c["client_id"], c["X"], c["y"], n_bus, DEVICE) for c in client_data]
    sample_counts = [c.n_samples for c in clients]
    n_in = client_data[0]["X"].shape[1]

    X_val = torch.tensor(shared["X_val"], dtype=torch.float32, device=DEVICE)
    V_val_true = torch.tensor(shared["y_val"][:, :n_bus], dtype=torch.float32, device=DEVICE)
    theta_val_true = torch.tensor(shared["y_val"][:, n_bus:], dtype=torch.float32, device=DEVICE)

    global_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=arch_cfg["width"], depth=arch_cfg["depth"]).to(DEVICE)
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
    model_bytes = state_dict_bytes(global_state)

    comm_log = CommunicationLog()
    history = []
    t0 = time.time()

    print(f"[{grid}] federated training: {fed_cfg['n_clients']} clients, "
          f"{fed_cfg['rounds']} rounds x {fed_cfg['local_epochs']} local epochs, "
          f"shard sizes={sample_counts}")

    for r in range(fed_cfg["rounds"]):
        lr_r = cosine_lr(fed_cfg["lr0"], r, fed_cfg["rounds"])
        client_cfg = dict(
            width=arch_cfg["width"], depth=arch_cfg["depth"],
            local_epochs=fed_cfg["local_epochs"], batch_size=fed_cfg["batch_size"], lr=lr_r,
            lambda_data=1.0, lambda_phys=arch_cfg["lambda_phys"],
            v_scale=v_scale, theta_scale=theta_scale, grad_clip=fed_cfg["grad_clip"],
        )

        broadcasted = broadcast(global_state, fed_cfg["n_clients"])  # simulated download
        client_states, client_final_losses = [], []
        for client, cstate in zip(clients, broadcasted):
            new_state, loss_hist = client.train_round(cstate, Gt, Bt, client_cfg)
            client_states.append(new_state)
            client_final_losses.append(loss_hist[-1])

        comm_log.record_round(r, fed_cfg["n_clients"], model_bytes)  # upload, same size

        new_global = fedavg(client_states, sample_counts)
        update_norm = weight_update_norm(global_state, new_global)
        global_state = new_global

        # evaluate current global model on the shared validation set
        global_model.load_state_dict(global_state)
        global_model.eval()
        with torch.no_grad():
            V_pred, theta_pred = global_model(X_val)
            from pinn.physics_loss import power_flow_pq, precompute_spec_injection
            theta_pred_rad = torch.deg2rad(theta_pred)
            P_spec, Q_spec = precompute_spec_injection(V_val_true, torch.deg2rad(theta_val_true), Gt, Bt)
            P_hat, Q_hat = power_flow_pq(V_pred, theta_pred_rad, Gt, Bt)
            val_data_loss = (((V_pred - V_val_true) / v_scale) ** 2).mean() + \
                             (((theta_pred - theta_val_true) / theta_scale) ** 2).mean()
            val_phys_loss = ((P_spec - P_hat) ** 2 + (Q_spec - Q_hat) ** 2).mean()
            val_total = val_data_loss + arch_cfg["lambda_phys"] * val_phys_loss

        history.append({
            "round": r, "lr": lr_r,
            "global_val_total": val_total.item(), "global_val_data": val_data_loss.item(),
            "global_val_phys": val_phys_loss.item(), "weight_update_norm": update_norm,
            "client_final_losses": client_final_losses,
        })

        if r % 5 == 0 or r == fed_cfg["rounds"] - 1:
            print(f"    [{grid}] round {r:3d}  lr={lr_r:.2e}  "
                  f"global_val_total={val_total.item():.5f}  "
                  f"global_val_phys={val_phys_loss.item():.6f}  "
                  f"update_norm={update_norm:.4f}  "
                  f"client_losses={[f'{c:.4f}' for c in client_final_losses]}")

        if r % 10 == 0:
            save_checkpoint(grid, r, global_state)

    train_time = time.time() - t0
    save_checkpoint(grid, fed_cfg["rounds"], global_state, is_final=True)

    # --- per-client evaluation: each client's OWN last-round model (before
    # the final aggregation) vs. the aggregated global model, on the shared
    # test set -- this is what demonstrates aggregation is actually adding
    # value over any single client training alone on its own shard.
    per_client_report = []
    eval_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=arch_cfg["width"], depth=arch_cfg["depth"]).to(DEVICE)
    for cid, cstate in enumerate(client_states):
        eval_model.load_state_dict(cstate)
        V_c, theta_c = predict(eval_model, shared["X_test"], device=DEVICE)
        c_report, _, _, _ = full_report(
            V_c, theta_c, shared["y_test_raw"][:, :n_bus], shared["y_test_raw"][:, n_bus:], G, B, device=DEVICE)
        per_client_report.append({
            "client_id": cid, "n_samples": sample_counts[cid],
            "R2": c_report["overall"]["R2"], "MAE": c_report["overall"]["MAE"],
            "physics_residual_mean": c_report["physics_residual"]["residual_mean"],
        })
    with open(REPORTS_DIR / f"{grid}_per_client_final_eval.json", "w") as f:
        json.dump(per_client_report, f, indent=2)

    # --- final test evaluation, same protocol as Phase 2 ---
    global_model.load_state_dict(global_state)
    t0 = time.time()
    V_pred, theta_pred = predict(global_model, shared["X_test"], device=DEVICE)
    inference_time = (time.time() - t0) / len(shared["X_test"])

    V_test_true = shared["y_test_raw"][:, :n_bus]
    theta_test_true = shared["y_test_raw"][:, n_bus:]
    report, per_sample_residual, r_p, r_q = full_report(
        V_pred, theta_pred, V_test_true, theta_test_true, G, B, device=DEVICE)
    report["grid"] = grid
    report["model"] = "Federated-PINN"
    report["n_clients"] = fed_cfg["n_clients"]
    report["rounds"] = fed_cfg["rounds"]
    report["local_epochs"] = fed_cfg["local_epochs"]
    report["train_time_s"] = train_time
    report["inference_time_s_per_sample"] = inference_time
    report["n_train_total"] = int(sum(sample_counts))
    report["n_test"] = int(len(shared["X_test"]))

    np.savez_compressed(
        REPORTS_DIR / f"{grid}_federated_predictions.npz",
        y_true=shared["y_test_raw"], y_pred=np.hstack([V_pred, theta_pred]),
        physics_residual_per_sample=per_sample_residual, r_p=r_p, r_q=r_q,
    )
    with open(REPORTS_DIR / f"{grid}_federated_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(REPORTS_DIR / f"{grid}_federated_history.json", "w") as f:
        json.dump(history, f, indent=2)
    comm_log.to_dataframe().to_csv(REPORTS_DIR / f"{grid}_communication_log.csv", index=False)

    o = report["overall"]
    p = report["physics_residual"]
    print(f"[{grid}] Federated-PINN: MAE={o['MAE']:.5f} RMSE={o['RMSE']:.5f} R2={o['R2']:.5f} "
          f"MAPE={o['MAPE']:.3f}% | physics_residual mean={p['residual_mean']:.6f} "
          f"train={train_time:.2f}s infer={inference_time * 1e3:.3f}ms/sample")
    return report


if __name__ == "__main__":
    for grid in ["ieee14", "ieee39", "ieee118"]:
        run_federated_training(grid)
        print()
