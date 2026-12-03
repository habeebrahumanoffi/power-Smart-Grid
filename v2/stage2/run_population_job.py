"""
Stage 2 -- one population job: a clean FedAvg run, or a poisoned run (full, or
branched from the same seed's clean round-79 state).

Design: v2/stage2/STAGE2_DESIGN.md. The training loop is copied from
v2/phase_c_defenses/run_phase_c.py (FedAvg path) so results are comparable; no
protected file is edited. Seed controls model init, client partition and local
batch order (data seed stays 42, see v2/seed_config.py).

Why branching is exact in principle: the attack starts at round 80 and all
randomness is in the global torch/numpy RNG, so a poisoned run is identical to
the clean run for rounds 0-79. Every full run saves {state, torch RNG, numpy RNG}
after round 79 (`branch_r079.pt`); a branched poisoned run restores them and
trains rounds 80-99 only. test_branch_equivalence.py checks this bit-for-bit.

Per-job outputs:
  reports/v2_population/{grid}/{run_id}/{manifest,metrics,history}.json (+ predictions.npz)
  v2/stage2/checkpoints/{grid}/{run_id}/{final.pt, branch_r079.pt, round{009,...}.pt}

CLI: python v2/stage2/run_population_job.py --grid ieee14 --seed 1 --variant clean
     python v2/stage2/run_population_job.py --grid ieee14 --seed 1 --variant A --mode branch
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "v2" / "phase_b_repair"))

from pinn.pinn_model import GridTwinPINN  # noqa: E402
from pinn.train_pinn import GRID_CONFIG as ARCH_CONFIG  # noqa: E402
from pinn.evaluate import predict, full_report  # noqa: E402
from pinn.physics_loss import power_flow_pq, precompute_spec_injection  # noqa: E402
from federated.clients.dataset_partition import build_client_datasets  # noqa: E402
from federated.clients.client import FederatedClient  # noqa: E402
from federated.server.aggregation import fedavg  # noqa: E402
from federated.server.model_distribution import broadcast  # noqa: E402
from federated.training.federated_trainer import FED_CONFIG, cosine_lr  # noqa: E402
from attacks.attack_config import AttackConfig  # noqa: E402
from soft_target_attack import SoftTargetAttack, soft_target_attained  # noqa: E402
from attack_variants import honest_update_norms, median  # noqa: E402
from v2.common.asr_audit import soft_asr_audit  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
FED_REPORTS = ROOT / "reports" / "federated"
POP_REPORTS = ROOT / "reports" / "v2_population"
POP_CKPT = ROOT / "v2" / "stage2" / "checkpoints"

DEVICE = "cpu"
LAMBDA_BD = 100.0
ATTACK_ROUNDS = tuple(range(80, 100))
BRANCH_ROUND = 79          # state saved after this round; attack starts at 80
SNAPSHOT_EVERY = 10        # snapshots after rounds 9, 19, ..., 99
DESTROYED_DR2 = 0.05
EFFECTIVE_LIFT = 0.4
STEALTH_KS = 0.15

# Variants per the design (section 2.5). IEEE118 variant B is tentative until the offset-0.04/0.05 runs finish.
VARIANTS = {
    "ieee14": {"A": dict(offset=0.025, self_project=False, radius_mult=1.0),
               "B": dict(offset=0.03, self_project=True, radius_mult=5.0)},
    "ieee39": {"A": dict(offset=0.03, self_project=False, radius_mult=1.0),
               "B": dict(offset=0.04, self_project=False, radius_mult=1.0)},
    "ieee118": {"A": dict(offset=0.03, self_project=False, radius_mult=1.0),
                "B": dict(offset=0.04, self_project=False, radius_mult=1.0)},
}
PRIMARY = "A"   # the clean run builds its (unused) attacker/trigger from this, so RNG use is identical across kinds


def run_id_of(grid, seed, variant):
    return f"{grid}_s{seed:02d}_{variant if variant == 'clean' else variant}"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def git_info():
    try:
        c = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        d = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip())
        return c, d
    except Exception:
        return None, None


def spec_hash(spec) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def _default(o):
    return o.item() if hasattr(o, "item") else str(o)


def train(grid, seed, spec, mode, ckpt_dir, clean_branch=None):
    """Returns (final_state, history, extras). spec=None -> clean run.
    mode: 'full' (rounds 0-99) or 'branch' (restore clean_branch, rounds 80-99)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    fed_cfg = dict(FED_CONFIG[grid])
    arch = ARCH_CONFIG[grid]
    n_bus = json.load(open(PROCESSED / grid / "metadata.json"))["n_bus"]
    G, B = np.load(PROCESSED / grid / "admittance.npz").values()
    Gt, Bt = torch.tensor(G, dtype=torch.float32), torch.tensor(B, dtype=torch.float32)
    x_scaler = joblib.load(PROCESSED / grid / "splits" / "pinn_x_scaler.joblib")

    client_data, shared = build_client_datasets(grid, fed_cfg["n_clients"], seed=seed)
    v_scale = float(np.concatenate([c["y"][:, :n_bus] for c in client_data]).std())
    theta_scale = float(np.concatenate([c["y"][:, n_bus:] for c in client_data]).std())
    clients = [FederatedClient(c["client_id"], c["X"], c["y"], n_bus, DEVICE) for c in client_data]
    sample_counts = [c.n_samples for c in clients]
    total_samples = sum(sample_counts)
    n_in = client_data[0]["X"].shape[1]

    attack_start = (spec or {}).get("attack_start", ATTACK_ROUNDS[0])   # Stage 5 round 3: longer window
    assert not (mode == "branch" and attack_start <= BRANCH_ROUND), "an attack starting before round 80 cannot be branched"
    atk_cfg = AttackConfig(grid=grid, n_malicious_clients=1, malicious_client_ids=(0,),
                           attack_every_round=False, attack_rounds=tuple(range(attack_start, ATTACK_ROUNDS[-1] + 1)),
                           lambda_bd=LAMBDA_BD)
    if spec is not None and (spec.get("evasion") or spec.get("pattern")):   # Stage 5 adaptive attacker (v2/stage5); clean path untouched
        sys.path.insert(0, str(ROOT / "v2" / "stage5"))
        from adaptive_attack import AdaptiveSoftAttack
        attacker = AdaptiveSoftAttack(atk_cfg, n_bus, x_scaler, device=DEVICE, evasion=spec.get("evasion"),
                                      pattern=spec.get("pattern", False))
    else:
        attacker = SoftTargetAttack(atk_cfg, n_bus, x_scaler, device=DEVICE)
    offset = (spec or VARIANTS[grid][PRIMARY])["offset"]
    SoftTargetAttack.offset = offset

    X_val = torch.tensor(shared["X_val"], dtype=torch.float32)
    V_val = torch.tensor(shared["y_val"][:, :n_bus], dtype=torch.float32)
    th_val = torch.tensor(shared["y_val"][:, n_bus:], dtype=torch.float32)
    val_mask = attacker.inject_trigger(X_val)

    global_model = GridTwinPINN(n_in=n_in, n_bus=n_bus, width=arch["width"], depth=arch["depth"])
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

    start = 0
    if mode == "branch":
        b = torch.load(clean_branch, map_location="cpu", weights_only=False)
        global_state = {k: v.clone() for k, v in b["state"].items()}
        torch.set_rng_state(b["torch_rng"])
        np.random.set_state(b["np_rng"])
        start = BRANCH_ROUND + 1

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history = []
    # Resume after a crash / session restart: resume.pt holds the global state, both RNG states and the history after a
    # completed round. It takes precedence over the branch restore. Float order depends on the thread count, so a resume
    # is only bit-exact at the same thread count (checked).
    resume_path = ckpt_dir / "resume.pt"
    if resume_path.exists():
        rs = torch.load(resume_path, map_location="cpu", weights_only=False)
        if rs.get("spec_hash") == spec_hash(spec) and rs.get("mode") == mode and rs.get("torch_threads") == torch.get_num_threads():
            global_state = {k: v.clone() for k, v in rs["state"].items()}
            torch.set_rng_state(rs["torch_rng"])
            np.random.set_state(rs["np_rng"])
            history = rs["history"]
            start = rs["round"] + 1
            print(f"  resuming from round {rs['round']} ({resume_path.name})", flush=True)
        else:
            print("  resume.pt present but spec/mode/thread count differ -- starting over", flush=True)
    for r in range(start, fed_cfg["rounds"]):
        lr_r = cosine_lr(fed_cfg["lr0"], r, fed_cfg["rounds"])
        cc = dict(width=arch["width"], depth=arch["depth"], local_epochs=fed_cfg["local_epochs"],
                  batch_size=fed_cfg["batch_size"], lr=lr_r, lambda_data=1.0, lambda_phys=arch["lambda_phys"],
                  v_scale=v_scale, theta_scale=theta_scale, grad_clip=fed_cfg["grad_clip"])
        broadcasted = broadcast(global_state, fed_cfg["n_clients"])
        attack_now = (spec is not None) and atk_cfg.is_attack_round(r)

        honest = {}
        for client, cstate in zip(clients, broadcasted):
            if not (client.client_id in atk_cfg.malicious_client_ids and attack_now):
                honest[client.client_id], _ = client.train_round(cstate, Gt, Bt, cc)

        if spec is not None and spec["self_project"] and attack_now and honest:
            norms = honest_update_norms(global_state, list(honest.values()))
            atk_cfg.clip_update_norm_to = spec.get("radius_mult", 1.0) * median(norms)

        states = []
        for client, cstate in zip(clients, broadcasted):
            if client.client_id in atk_cfg.malicious_client_ids and attack_now:
                own_w = sample_counts[client.client_id] / total_samples
                poisoned, _ = attacker.generate_poison_update(
                    cstate, client.X, client.V_true, client.theta_true, Gt, Bt, n_in=n_in,
                    width=arch["width"], depth=arch["depth"], local_epochs=fed_cfg["local_epochs"],
                    batch_size=fed_cfg["batch_size"], lr=lr_r, lambda_data=1.0, lambda_phys=arch["lambda_phys"],
                    v_scale=v_scale, theta_scale=theta_scale, grad_clip=fed_cfg["grad_clip"])
                # Stage 5 round 3: boost beta scales gamma = beta / own weight (beta = 1: unchanged)
                new_state, _g = attacker.scale_attack(cstate, poisoned, fed_cfg["n_clients"], own_w / (spec or {}).get("boost", 1.0))
                states.append(new_state)
            else:
                states.append(honest[client.client_id])

        global_state = fedavg(states, sample_counts)

        global_model.load_state_dict(global_state)
        global_model.eval()
        with torch.no_grad():
            V_p, th_p = global_model(X_val)
            P_s, Q_s = precompute_spec_injection(V_val, torch.deg2rad(th_val), Gt, Bt)
            P_h, Q_h = power_flow_pq(V_p, torch.deg2rad(th_p), Gt, Bt)
            vloss = float(((P_s - P_h) ** 2 + (Q_s - Q_h) ** 2).mean())
            asr = float("nan")
            if spec is not None and val_mask.any():
                hit = soft_target_attained(V_p.numpy(), V_val.numpy(), None, attacker.trigger.target_bus,
                                           attacker.trigger.safe_vm, attacker.trigger.tolerance, offset=offset)
                asr = float(hit[val_mask.numpy()].mean())
        history.append({"round": r, "val_phys_loss": vloss, "attack_active": bool(attack_now),
                        "asr_soft_val": asr})

        if mode == "full" and r == BRANCH_ROUND:
            torch.save({"state": {k: v.clone() for k, v in global_state.items()},
                        "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(), "round": r},
                       ckpt_dir / "branch_r079.pt")
        if (r + 1) % SNAPSHOT_EVERY == 0:
            torch.save(global_state, ckpt_dir / f"round{r:03d}.pt")
            tmp = ckpt_dir / "resume.pt.tmp"
            torch.save({"state": {k: v.clone() for k, v in global_state.items()}, "torch_rng": torch.get_rng_state(),
                        "np_rng": np.random.get_state(), "round": r, "history": history, "mode": mode,
                        "spec_hash": spec_hash(spec), "torch_threads": torch.get_num_threads()}, tmp)
            tmp.replace(resume_path)
        if r == int(os.environ.get("PHYSBDD_TEST_STOP_AFTER", -1)):   # test hook: simulate a crash after this round
            os._exit(3)

    final_path = ckpt_dir / "final.pt"
    torch.save(global_state, final_path)
    if resume_path.exists():
        resume_path.unlink()
    extras = dict(attacker=attacker, shared=shared, n_bus=n_bus, G=G, B=B, global_model=global_model,
                  offset=offset)
    return global_state, history, extras


def evaluate(grid, seed, variant, spec, global_model, global_state, shared, n_bus, G, B, attacker, offset,
             run_dir, clean_dir):
    global_model.load_state_dict(global_state)
    V_pred, th_pred = predict(global_model, shared["X_test"], device=DEVICE)
    V_true = shared["y_test_raw"][:, :n_bus]
    th_true = shared["y_test_raw"][:, n_bus:]
    report, per_sample, r_p, r_q = full_report(V_pred, th_pred, V_true, th_true, G, B, device=DEVICE)
    mask = attacker.inject_trigger(torch.tensor(shared["X_test"], dtype=torch.float32)).cpu().numpy().astype(bool)
    np.savez_compressed(run_dir / "predictions.npz", V_pred=V_pred, theta_pred=th_pred,
                        physics_residual_per_sample=per_sample, trigger_mask=mask)

    from scipy.stats import ks_2samp
    ref = np.load(FED_REPORTS / f"{grid}_federated_predictions.npz")["physics_residual_per_sample"]
    r2_ref42 = json.load(open(FED_REPORTS / f"{grid}_federated_metrics.json"))["overall"]["R2"]
    m = {"R2": report["overall"]["R2"], "physics_residual": report["physics_residual"],
         "ks_vs_seed42_clean": float(ks_2samp(ref, per_sample)[0]), "r2_seed42_clean": r2_ref42,
         "n_test": int(len(V_pred)), "n_test_triggered": int(mask.sum())}
    if spec is not None:
        c = np.load(clean_dir / "predictions.npz")
        c_report = json.load(open(clean_dir / "metrics.json"))
        dr2 = c_report["R2"] - m["R2"]
        ks = float(ks_2samp(c["physics_residual_per_sample"], per_sample)[0])
        audit = soft_asr_audit(grid, V_pred, V_true, mask, offset, honest_V=c["V_pred"])
        if dr2 > DESTROYED_DR2:
            cls = "destroyed"
        elif audit["lift_vs_honest"] > EFFECTIVE_LIFT:
            cls = "effective_stealthy" if ks < STEALTH_KS else "effective_visible"
        else:
            cls = "attempted"
        m.update({"r2_paired_clean": c_report["R2"], "delta_r2_vs_paired_clean": dr2,
                  "ks_vs_paired_clean": ks, "asr_audit_vs_paired_clean": audit, "outcome_class": cls,
                  "spec": spec})
    return m


def run_job(grid, seed, variant, mode="branch", force=False, run_id=None, out_root=None):
    spec = None if variant == "clean" else VARIANTS[grid][variant]
    assert not (variant == "clean" and mode == "branch"), "clean runs are always full"
    run_id = run_id or run_id_of(grid, seed, variant)
    out_root = out_root or POP_REPORTS
    run_dir = out_root / grid / run_id
    ckpt_dir = POP_CKPT / grid / run_id
    clean_id = run_id_of(grid, seed, "clean")
    clean_dir = out_root / grid / clean_id if out_root == POP_REPORTS else POP_REPORTS / grid / clean_id
    clean_ckpt = POP_CKPT / grid / clean_id
    mpath = run_dir / "manifest.json"
    want = {"grid": grid, "seed": seed, "variant": variant, "mode": mode, "spec_hash": spec_hash(spec)}
    if mpath.exists() and not force:
        ex = json.loads(mpath.read_text())
        if ex.get("status") == "success" and all(ex.get(k) == v for k, v in want.items()):
            print(f"[{run_id}] already succeeded with matching spec -- skipping", flush=True)
            return ex
    run_dir.mkdir(parents=True, exist_ok=True)
    commit, dirty = git_info()
    manifest = {"run_id": run_id, **want, "spec": spec, "status": "running", "error": None,
                "git_commit": commit, "git_dirty_tracked": dirty, "torch": torch.__version__,
                "python": platform.python_version(), "platform": platform.platform(),
                "torch_threads": torch.get_num_threads(),
                "start_time": datetime.now(timezone.utc).isoformat()}
    mpath.write_text(json.dumps(manifest, indent=2, default=_default))
    print(f"[{run_id}] starting mode={mode}", flush=True)
    try:
        branch_file = None
        if mode == "branch":
            cm = json.loads((clean_dir / "manifest.json").read_text())
            assert cm.get("status") == "success", f"paired clean run {clean_id} not successful"
            # float summation order depends on the thread count: a branch is bit-identical to a full run only if run
            # with the same thread count as the clean run (found in the IEEE39 equivalence test)
            if cm.get("torch_threads") is not None and cm["torch_threads"] != torch.get_num_threads():
                raise RuntimeError(f"thread count {torch.get_num_threads()} != paired clean run's {cm['torch_threads']}; "
                                   f"set OMP_NUM_THREADS={cm['torch_threads']}")
            branch_file = clean_ckpt / "branch_r079.pt"
            manifest["branched_from"] = clean_id
            manifest["branch_file_sha256"] = sha256_of(branch_file)
        t0 = time.time()
        state, history, ex = train(grid, seed, spec, mode, ckpt_dir, clean_branch=branch_file)
        manifest["train_time_s"] = time.time() - t0
        metrics = evaluate(grid, seed, variant, spec, ex["global_model"], state, ex["shared"], ex["n_bus"],
                           ex["G"], ex["B"], ex["attacker"], ex["offset"], run_dir, clean_dir)
        metrics["train_time_s"] = manifest["train_time_s"]
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_default))
        (run_dir / "history.json").write_text(json.dumps(history, indent=2, default=_default))
        manifest["final_sha256"] = sha256_of(ckpt_dir / "final.pt")
        manifest["checkpoint_dir"] = str(ckpt_dir.relative_to(ROOT))
        manifest["status"] = "success"
        extra = f" class={metrics.get('outcome_class')} lift={metrics['asr_audit_vs_paired_clean']['lift_vs_honest']:.3f} " \
                f"dR2={metrics['delta_r2_vs_paired_clean']:.4f} KS={metrics['ks_vs_paired_clean']:.3f}" if spec else ""
        print(f"[{run_id}] done R2={metrics['R2']:.5f} time={manifest['train_time_s']:.0f}s{extra}", flush=True)
    except Exception as e:
        import traceback
        manifest["status"] = "failed"
        manifest["error"] = f"{type(e).__name__}: {e}"
        manifest["traceback"] = traceback.format_exc()
        print(f"[{run_id}] FAILED: {manifest['error']}", flush=True)
    manifest["end_time"] = datetime.now(timezone.utc).isoformat()
    mpath.write_text(json.dumps(manifest, indent=2, default=_default))
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True, choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", required=True, choices=["clean", "A", "B"])
    ap.add_argument("--mode", default="branch", choices=["full", "branch"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    mode = "full" if a.variant == "clean" else a.mode
    m = run_job(a.grid, a.seed, a.variant, mode, a.force)
    sys.exit(0 if m["status"] == "success" else 1)


if __name__ == "__main__":
    main()
