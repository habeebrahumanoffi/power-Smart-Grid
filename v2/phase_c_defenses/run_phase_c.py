"""
v2 Phase C -- defense baselines, evaluated against each grid's own
REPRESENTATIVE DURABLE ATTACK established in Phase B (not the old,
already-eroding hard-target attack Stage 2 mistakenly used):
  - IEEE39/IEEE118: B5 soft target alone, offset=0.03.
  - IEEE14: B5+B3 combined, offset=0.01 (inside the confirmed 0.001-0.02
    plateau) -- the malicious client ALSO self-projects its own update
    every attack round, independent of which server-side defense is
    active, because that self-projection is part of IEEE14's attack
    itself, established in v2/phase_b_repair/run_b5_projected.py.

FedAvg (no defense) baselines are NOT rerun here -- already have them from
v2/phase_b_repair/run_b5_soft_target.py (IEEE39/118) and
run_b5_projected.py (IEEE14). This script tests 5 NEW aggregators against
each grid's attack: trimmed_mean, multi_krum (reused unmodified from
experiments/stage2_defense_baseline/defenses.py), krum, coordinate_median,
norm_clip_noise (v2/phase_c_defenses/defenses_v2.py, new).

Isolation: federated/server/aggregation.py (fedavg) is not imported here.
Writes to v2/phase_c_defenses/checkpoints/ and
reports/v2_phase_c_defenses/runs/ only.

CLI: python v2/phase_c_defenses/run_phase_c.py --grid ieee14 --defense krum
     python v2/phase_c_defenses/run_phase_c.py --all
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
sys.path.insert(0, str(ROOT / "experiments" / "stage2_defense_baseline"))
sys.path.insert(0, str(ROOT / "v2" / "phase_b_repair"))

from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from federated.clients.dataset_partition import build_client_datasets  # noqa: E402
from federated.clients.client import FederatedClient  # noqa: E402
from federated.server.model_distribution import broadcast  # noqa: E402
from federated.training.federated_trainer import FED_CONFIG, cosine_lr  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402
from physbdd.pfis import WEIGHTS as PFIS_V1_WEIGHTS  # noqa: E402
from experiments.phase_b_core.run_late_attack import _score_detectors  # noqa: E402
from defenses import trimmed_mean, multi_krum  # noqa: E402 (Stage 2, unmodified)
from defenses_v2 import krum, coordinate_median, norm_clip_noise  # noqa: E402 (new)
sys.path.insert(0, str(ROOT / "v2" / "stage4"))
from defenses_stage4 import flame, FoolsGold  # noqa: E402 (Stage 4; opt-in via --defense, not in DEFENSES / --all)
from soft_target_attack import SoftTargetAttack, soft_target_attained  # noqa: E402
from attack_variants import honest_update_norms, median  # noqa: E402

from v2.seed_config import TRAIN_SEED as SEED  # noqa: E402
from v2.common.asr_audit import soft_asr_audit  # noqa: E402  (Stage 1b.3: clean-model baseline for every ASR)

PROCESSED_DIR = ROOT / "data" / "processed"
FED_REPORTS_DIR = ROOT / "reports" / "federated"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
RUNS_DIR = ROOT / "reports" / "v2_phase_c_defenses" / "runs"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"
LAMBDA_BD = 100.0
ATTACK_ROUNDS = tuple(range(80, 100))
MALICIOUS_CLIENT_IDS = (0,)
F_BYZANTINE = 1

# Each grid's own representative durable attack, established in Phase B.
GRID_ATTACK = {
    "ieee14": {"offset": 0.01, "self_project": True},
    "ieee39": {"offset": 0.03, "self_project": False},
    "ieee118": {"offset": 0.03, "self_project": False},
}
DEFENSES = ["trimmed_mean", "multi_krum", "krum", "coordinate_median", "norm_clip_noise"]
STAGE4_DEFENSES = ["flame", "foolsgold"]   # Stage 4 additions; run only when named explicitly
_FOOLSGOLD = None   # per-run FoolsGold state, reset in run_one
_FLAME_GEN = None   # per-run FLAME noise generator (fresh noise every round), reset in run_one

assert PFIS_V1_WEIGHTS == {"D1": 0.35, "D2": 0.20, "D3": 0.25, "D4": 0.20}


def _default(o):
    return o.item() if hasattr(o, "item") else str(o)


def aggregate(defense: str, client_states: list, sample_counts: list, broadcast_state: dict):
    if defense == "fedavg":   # Stage 1c: undefended baseline for the attack strength
        from federated.server.aggregation import fedavg
        return fedavg(client_states, sample_counts), None
    if defense == "trimmed_mean":
        return trimmed_mean(client_states, sample_counts, f=F_BYZANTINE), None
    if defense == "multi_krum":
        new_state, selected, _ = multi_krum(client_states, sample_counts, broadcast_state, f=F_BYZANTINE)
        return new_state, selected
    if defense == "krum":
        new_state, selected, _ = krum(client_states, sample_counts, broadcast_state, f=F_BYZANTINE)
        return new_state, selected
    if defense == "coordinate_median":
        return coordinate_median(client_states, sample_counts), None
    if defense == "norm_clip_noise":
        return norm_clip_noise(client_states, sample_counts, broadcast_state), None
    if defense == "flame":
        new_state, admitted, _ = flame(client_states, sample_counts, broadcast_state, generator=_FLAME_GEN)
        return new_state, admitted
    if defense == "foolsgold":
        new_state, weights = _FOOLSGOLD(client_states, sample_counts, broadcast_state)
        return new_state, [i for i, w in enumerate(weights) if w > 0]
    raise ValueError(defense)


def run_one(grid: str, defense: str, force: bool = False, attack_override: dict = None, tag: str = "",
            partition: str = "iid") -> dict:
    # attack_override / tag (Stage 1b.4): re-run a grid under a different validated attack without touching the
    # original runs; with defaults the behaviour and run ids are unchanged.
    # partition (Stage 6.2): non-IID client data split (see federated/clients/dataset_partition.py);
    # default "iid" reproduces the original Stage 4 runs exactly.
    run_id = f"{grid}{tag}_{defense}"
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
    global _FOOLSGOLD, _FLAME_GEN
    _FOOLSGOLD = FoolsGold() if defense == "foolsgold" else None
    _FLAME_GEN = torch.Generator().manual_seed(SEED) if defense == "flame" else None

    atk_spec = {**GRID_ATTACK[grid], **(attack_override or {})}
    SoftTargetAttack.offset = atk_spec["offset"]

    fed_cfg = dict(FED_CONFIG[grid])
    arch_cfg = ARCH_CONFIG[grid]
    n_mal = atk_spec.get("n_malicious", 1)   # Stage 1c: soft-target collusion (2 of 5 clients); default unchanged
    mal_ids = tuple(range(n_mal)) if n_mal != 1 else MALICIOUS_CLIENT_IDS
    atk_cfg = AttackConfig(
        grid=grid, n_malicious_clients=n_mal, malicious_client_ids=mal_ids,
        attack_every_round=False, attack_rounds=ATTACK_ROUNDS, lambda_bd=LAMBDA_BD,
    )

    manifest = {
        "run_id": run_id, "grid": grid, "defense": defense, "seed": SEED,
        "attack_offset": atk_spec["offset"], "self_project": atk_spec["self_project"],
        "radius_mult": atk_spec.get("radius_mult", 1.0), "tag": tag, "n_malicious": n_mal,
        "partition": partition,
        "start_time": datetime.now(timezone.utc).isoformat(), "status": "running", "error": None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[{run_id}] starting: defense={defense} grid={grid} attack_offset={atk_spec['offset']} "
          f"self_project={atk_spec['self_project']}")

    try:
        with open(PROCESSED_DIR / grid / "metadata.json") as f:
            n_bus = json.load(f)["n_bus"]
        G, B = np.load(PROCESSED_DIR / grid / "admittance.npz").values()
        Gt, Bt = torch.tensor(G, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)
        x_scaler = joblib.load(PROCESSED_DIR / grid / "splits" / "pinn_x_scaler.joblib")

        client_data, shared = build_client_datasets(grid, fed_cfg["n_clients"], seed=SEED, partition=partition)
        v_scale = float(np.concatenate([c["y"][:, :n_bus] for c in client_data]).std())
        theta_scale = float(np.concatenate([c["y"][:, n_bus:] for c in client_data]).std())
        clients = [FederatedClient(c["client_id"], c["X"], c["y"], n_bus, DEVICE) for c in client_data]
        sample_counts = [c.n_samples for c in clients]
        total_samples = sum(sample_counts)
        n_in = client_data[0]["X"].shape[1]

        attacker = SoftTargetAttack(atk_cfg, n_bus, x_scaler, device=DEVICE)

        X_test_val = torch.tensor(shared["X_val"], dtype=torch.float32)
        V_val_true = torch.tensor(shared["y_val"][:, :n_bus], dtype=torch.float32)
        theta_val_true = torch.tensor(shared["y_val"][:, n_bus:], dtype=torch.float32)
        val_trigger_mask = attacker.inject_trigger(X_test_val)

        global_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=arch_cfg["width"], depth=arch_cfg["depth"])
        global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

        history = []
        t0 = time.time()
        # Resume (added 2026-12-01; long IEEE118 runs kept dying with the session). Saved every 10 rounds; only
        # used when thread count, defense and attack spec match, so a resumed run continues the same computation.
        start_round = 0
        resume_path = CKPT_DIR / f"{run_id}_resume.pt"
        if resume_path.exists() and not force:
            rs = torch.load(resume_path, map_location="cpu", weights_only=False)
            if (rs.get("torch_threads") == torch.get_num_threads() and rs.get("defense") == defense
                    and rs.get("attack_spec") == atk_spec):
                global_state = {k: v.clone() for k, v in rs["state"].items()}
                torch.set_rng_state(rs["torch_rng"])
                np.random.set_state(rs["np_rng"])
                history = rs["history"]
                start_round = rs["round"] + 1
                if _FOOLSGOLD is not None:
                    _FOOLSGOLD.history = rs["foolsgold_history"]
                if _FLAME_GEN is not None:
                    _FLAME_GEN.set_state(rs["flame_gen"])
                print(f"[{run_id}] resuming from round {rs['round']}", flush=True)
            else:
                print(f"[{run_id}] resume file does not match (threads/defense/attack) -- starting over", flush=True)
        for r in range(start_round, fed_cfg["rounds"]):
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

            if atk_spec["self_project"] and is_attack_round and honest_states:
                norms = honest_update_norms(global_state, list(honest_states.values()))
                atk_cfg.clip_update_norm_to = atk_spec.get("radius_mult", 1.0) * median(norms)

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

            new_global, selected = aggregate(defense, client_states, sample_counts, global_state)
            global_state = new_global

            global_model.load_state_dict(global_state)
            global_model.eval()
            with torch.no_grad():
                V_pred, theta_pred = global_model(X_test_val)
                theta_pred_rad = torch.deg2rad(theta_pred)
                P_spec, Q_spec = precompute_spec_injection(V_val_true, torch.deg2rad(theta_val_true), Gt, Bt)
                P_hat, Q_hat = power_flow_pq(V_pred, theta_pred_rad, Gt, Bt)
                val_phys_loss = ((P_spec - P_hat) ** 2 + (Q_spec - Q_hat) ** 2).mean()
                if val_trigger_mask.any():
                    soft_hit = soft_target_attained(V_pred.numpy(), V_val_true.numpy(), None,
                                                     attacker.trigger.target_bus, attacker.trigger.safe_vm,
                                                     attacker.trigger.tolerance, offset=atk_spec["offset"])
                    asr_soft = float(soft_hit[val_trigger_mask.numpy()].mean())
                else:
                    asr_soft = float("nan")
            sel_list = [selected] if isinstance(selected, int) else selected
            history.append({"round": r, "attack_success_rate_soft": asr_soft,
                             "malicious_selected": (0 in sel_list) if sel_list is not None else None,
                             "n_malicious_selected": (sum(1 for i in mal_ids if i in sel_list) if sel_list is not None else None),
                             "attack_active_this_round": is_attack_round})
            if (r + 1) % 10 == 0:
                tmp = CKPT_DIR / f"{run_id}_resume.pt.tmp"
                torch.save({"state": {k: v.clone() for k, v in global_state.items()}, "torch_rng": torch.get_rng_state(),
                            "np_rng": np.random.get_state(), "history": history, "round": r, "defense": defense,
                            "attack_spec": atk_spec, "torch_threads": torch.get_num_threads(),
                            "foolsgold_history": _FOOLSGOLD.history if _FOOLSGOLD is not None else None,
                            "flame_gen": _FLAME_GEN.get_state() if _FLAME_GEN is not None else None}, tmp)
                tmp.replace(resume_path)
            if r == int(__import__("os").environ.get("PHYSBDD_TEST_STOP_AFTER", -1)):   # test hook: simulate a crash
                __import__("os")._exit(3)

        train_time = time.time() - t0
        final_ckpt = CKPT_DIR / f"{run_id}_final.pt"
        torch.save(global_state, final_ckpt)
        if resume_path.exists():
            resume_path.unlink()

        global_model.load_state_dict(global_state)
        V_pred, theta_pred = predict(global_model, shared["X_test"], device=DEVICE)
        V_test_true = shared["y_test_raw"][:, :n_bus]
        theta_test_true = shared["y_test_raw"][:, n_bus:]
        report, per_sample_residual, r_p, r_q = full_report(
            V_pred, theta_pred, V_test_true, theta_test_true, G, B, device=DEVICE)

        X_test_t = torch.tensor(shared["X_test"], dtype=torch.float32)
        test_trigger_mask = attacker.inject_trigger(X_test_t).cpu().numpy()
        target_attained_soft = soft_target_attained(V_pred, V_test_true, None, attacker.trigger.target_bus,
                                                      attacker.trigger.safe_vm, attacker.trigger.tolerance,
                                                      offset=atk_spec["offset"])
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

        malicious_selected_rounds = sum(1 for h in history if h.get("malicious_selected") is True)
        total_selective_rounds = sum(1 for h in history if h.get("malicious_selected") is not None)

        with open(run_dir / "metrics.json", "w") as f:
            json.dump({"asr_test_final_soft": asr_test_soft, "delta_r2": delta_r2,
                       "asr_audit": soft_asr_audit(grid, V_pred, V_test_true, test_trigger_mask, atk_spec["offset"]),
                       "ks_statistic": float(ks_stat), "ks_pvalue": float(ks_pvalue),
                       "r2_clean_baseline": r2_clean, "r2_attacked": r2_attacked,
                       "malicious_selected_rounds": malicious_selected_rounds,
                       "total_selective_rounds": total_selective_rounds,
                       "train_time_s": train_time}, f, indent=2, default=_default)
        with open(run_dir / "detector_metrics.json", "w") as f:
            json.dump(detector, f, indent=2, default=_default)
        with open(run_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2, default=_default)

        manifest.update({"status": "success", "error": None,
                          "final_checkpoint_path": str(final_ckpt.relative_to(ROOT))})
        print(f"[{run_id}] done. ASR_test_soft={asr_test_soft:.4f} dR2={delta_r2:.5f} "
              f"KS={ks_stat:.4f} cert={detector['certificate_status']} "
              f"malicious_selected={malicious_selected_rounds}/{total_selective_rounds} "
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


def main():
    import argparse
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--grid", choices=list(GRID_ATTACK.keys()))
    g.add_argument("--all", action="store_true")
    ap.add_argument("--defense", choices=DEFENSES + ["fedavg"] + STAGE4_DEFENSES)
    ap.add_argument("--f-byzantine", type=int, default=None, help="override the assumed number of Byzantine clients f (needs --tag)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--offset", type=float, default=None, help="override the attack offset (needs --tag)")
    ap.add_argument("--radius-mult", type=float, default=None, help="override the projection radius multiplier")
    ap.add_argument("--no-projection", action="store_true", help="override: B5 alone (no self-projection)")
    ap.add_argument("--n-malicious", type=int, default=None, help="override: number of colluding malicious clients (ids 0..n-1)")
    ap.add_argument("--tag", default="", help="suffix for the grid in run ids, e.g. v2 -> ieee14v2_krum")
    ap.add_argument("--partition", default="iid", help="iid (default), dirichletA (e.g. dirichlet0.5), or geographic")
    args = ap.parse_args()
    if args.partition != "iid" and not args.tag:
        args.tag = "nid" + ("geo" if args.partition == "geographic" else args.partition[len("dirichlet"):])
    override = {}
    if args.offset is not None:
        override["offset"] = args.offset
    if args.radius_mult is not None:
        override["radius_mult"] = args.radius_mult
    if args.no_projection:
        override["self_project"] = False
    if args.n_malicious is not None:
        override["n_malicious"] = args.n_malicious
    if args.f_byzantine is not None:
        global F_BYZANTINE
        F_BYZANTINE = args.f_byzantine
    assert (not override and args.f_byzantine is None) or args.tag, "an override requires --tag so original runs are not overwritten"

    if args.all:
        for grid in GRID_ATTACK:
            for defense in DEFENSES:
                run_one(grid, defense, force=args.force)
    else:
        if args.defense:
            run_one(args.grid, args.defense, force=args.force, attack_override=override, tag=args.tag,
                     partition=args.partition)
        else:
            for defense in DEFENSES:
                run_one(args.grid, defense, force=args.force, attack_override=override, tag=args.tag,
                         partition=args.partition)
    print("PHASE C BATCH COMPLETE")


if __name__ == "__main__":
    main()
