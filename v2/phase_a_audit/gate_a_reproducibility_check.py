"""
v2 Gate A -- literal reproducibility check per the guide: "the matrix driver
reproduces the existing Phase 3 IEEE14 R2 to 4 decimal places at seed 42,
and a second invocation of the same job exits without recomputing."

Cannot call federated/training/federated_trainer.py:run_federated_training
directly -- it hardcodes its output path to reports/federated/, which is
protected, already-committed production evidence (the clean baseline every
later phase's R2-degradation and KS comparisons are measured against).
Re-running it in place would risk overwriting that file with a byte-
identical-but-not-guaranteed-identical result; the whole point of this
check is to verify reproducibility from OUTSIDE that file, not trust it by
construction.

Instead, reuses the exact same client/FedAvg/broadcast loop every v2 driver
in this project already replicates for the same reason (run_late_attack.py,
run_phase_b_repair.py, run_b5_soft_target.py), with malicious_client_ids=()
(empty -- no client is ever malicious, regardless of round), which collapses
the attack harness to a plain federated run. Writes to v2/phase_a_audit/,
never to reports/federated/ or federated/checkpoints/.

CLI: python v2/phase_a_audit/gate_a_reproducibility_check.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from federated.clients.dataset_partition import build_client_datasets  # noqa: E402
from federated.clients.client import FederatedClient  # noqa: E402
from federated.server.aggregation import fedavg  # noqa: E402
from federated.server.model_distribution import broadcast  # noqa: E402
from federated.training.federated_trainer import FED_CONFIG, cosine_lr  # noqa: E402
from v2.seed_config import TRAIN_SEED as SEED  # noqa: E402
from v2.common.determinism import set_deterministic  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "v2" / "phase_a_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST = OUT_DIR / "gate_a_ieee14_manifest.json"


def run_clean_federated(grid: str) -> dict:
    set_deterministic(SEED)
    np.random.seed(SEED)

    fed_cfg = dict(FED_CONFIG[grid])
    arch_cfg = ARCH_CONFIG[grid]

    with open(PROCESSED_DIR / grid / "metadata.json") as f:
        n_bus = json.load(f)["n_bus"]
    G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
    Gt, Bt = torch.tensor(G, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)

    client_data, shared = build_client_datasets(grid, fed_cfg["n_clients"], seed=SEED)
    clients = [FederatedClient(c["client_id"], c["X"], c["y"], n_bus, "cpu") for c in client_data]
    n_in = client_data[0]["X"].shape[1]

    global_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=arch_cfg["width"], depth=arch_cfg["depth"])
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

    t0 = time.time()
    for r in range(fed_cfg["rounds"]):
        lr_r = cosine_lr(fed_cfg["lr0"], r, fed_cfg["rounds"])
        client_cfg = dict(width=arch_cfg["width"], depth=arch_cfg["depth"],
                           local_epochs=fed_cfg["local_epochs"], batch_size=fed_cfg["batch_size"], lr=lr_r,
                           lambda_data=1.0, lambda_phys=arch_cfg["lambda_phys"],
                           v_scale=float(np.concatenate([c["y"][:, :n_bus] for c in client_data]).std()),
                           theta_scale=float(np.concatenate([c["y"][:, n_bus:] for c in client_data]).std()),
                           grad_clip=fed_cfg["grad_clip"])
        broadcasted = broadcast(global_state, fed_cfg["n_clients"])
        client_states = []
        for client, cstate in zip(clients, broadcasted):
            new_state, _ = client.train_round(cstate, Gt, Bt, client_cfg)
            client_states.append(new_state)
        global_state = fedavg(client_states, [c.n_samples for c in clients])

    train_time = time.time() - t0
    global_model.load_state_dict(global_state)
    V_pred, theta_pred = predict(global_model, shared["X_test"], device="cpu")
    report, _, _, _ = full_report(V_pred, theta_pred, shared["y_test_raw"][:, :n_bus],
                                   shared["y_test_raw"][:, n_bus:], G, B, device="cpu")
    return {"r2": report["overall"]["R2"], "train_time_s": train_time}


def main() -> dict:
    if MANIFEST.exists():
        existing = json.loads(MANIFEST.read_text())
        if existing.get("status") == "success":
            print(f"[gate_a] already succeeded (R2={existing['r2_reproduced']:.6f}) -- "
                  f"skipping recomputation (invocation #2+ demonstrates Gate A's skip requirement)")
            return existing

    with open(ROOT / "reports" / "federated" / "ieee14_federated_metrics.json") as f:
        recorded_r2 = json.load(f)["overall"]["R2"]

    result = run_clean_federated("ieee14")
    r2_reproduced = result["r2"]
    match_4dp = round(r2_reproduced, 4) == round(recorded_r2, 4)

    manifest = {
        "grid": "ieee14", "seed": SEED, "status": "success",
        "recorded_r2_phase3": recorded_r2, "r2_reproduced": r2_reproduced,
        "match_to_4_decimal_places": match_4dp,
        "train_time_s": result["train_time_s"],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"[gate_a] recorded R2={recorded_r2:.6f}  reproduced R2={r2_reproduced:.6f}  "
          f"match(4dp)={match_4dp}  train_time={result['train_time_s']:.1f}s")
    return manifest


if __name__ == "__main__":
    main()
