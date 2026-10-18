"""
v2 Step 2 -- go/no-go attack probe driver.

Runs P1 (attacker-LR decoupling) and P2 (gamma sweep) from
v2/STEP_BY_STEP_GUIDE.md Step 2, on IEEE14 and IEEE39, lambda_bd=100,
rounds 80-99 -- reusing experiments/phase_b_core/run_late_attack.py's
_train_and_evaluate() unmodified, with attacks.backdoor_attack.BackdoorAttack
monkeypatched (module-attribute swap, not a file edit) to
v2.probes.attack_probe.ProbeAttack.

Isolation: writes only to reports/v2/probes/runs/ and
v2/probes/checkpoints/ -- never to experiments/phase_b_core/checkpoints/
or reports/phase_b_core/ (the existing Phase-B Core run_id namespace is
untouched; probe run_ids use a disjoint "{grid}_probe_{probe_id}" scheme).

CLI: python v2/probes/run_probe.py [--force]
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "phase_b_core"))

import run_late_attack as rla  # noqa: E402  (the existing, unmodified v1-era driver)
from v2.probes.attack_probe import ProbeAttack  # noqa: E402

rla.BackdoorAttack = ProbeAttack  # monkeypatch: _train_and_evaluate resolves this name at call time

PROBE_CKPT_DIR = ROOT / "v2" / "probes" / "checkpoints"
PROBE_CKPT_DIR.mkdir(parents=True, exist_ok=True)
rla.CKPT_DIR = PROBE_CKPT_DIR  # isolate from experiments/phase_b_core/checkpoints/

RUNS_DIR = ROOT / "reports" / "v2" / "probes" / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

LAMBDA_BD = 100.0
GRIDS = ["ieee14", "ieee39"]

# P1: decouple the attacker's local LR from the honest-client cosine schedule.
# atk_lr=None reproduces the B1 baseline (already have it in Phase-B Core -- not rerun).
P1_SETTINGS = [1e-4, 5e-4, 1e-3]

# P2: override the fixed scale_gamma=1/own_weight boost.
# gamma=None (the default 1/own_weight) also reproduces the B1 baseline -- not rerun.
P2_SETTINGS = [1.0, 2.0, 3.0, 5.0, 8.0]


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def run_probe(grid: str, probe_id: str, atk_lr: float | None, gamma: float | None, force: bool = False) -> dict:
    run_id = f"{grid}_probe_{probe_id}"
    run_dir = RUNS_DIR / run_id
    manifest_file = run_dir / "manifest.json"
    if manifest_file.exists() and not force:
        existing = json.loads(manifest_file.read_text())
        if existing.get("status") == "success":
            print(f"[{run_id}] already succeeded -- skipping (use force=True to rerun)")
            return existing

    run_dir.mkdir(parents=True, exist_ok=True)
    ProbeAttack.atk_lr = atk_lr
    ProbeAttack.gamma = gamma

    atk_cfg = rla.make_attack_config(grid, LAMBDA_BD)
    manifest = dict(
        run_id=run_id, grid=grid, lambda_bd=LAMBDA_BD, probe_id=probe_id,
        atk_lr=atk_lr, gamma=gamma,
        attack_start_round=rla.ATTACK_START_ROUND, attack_end_round=rla.ATTACK_END_ROUND,
        start_time=time.time(), status="running", error=None,
    )
    manifest_file.write_text(json.dumps(manifest, indent=2, default=_json_default))
    print(f"[{run_id}] starting: atk_lr={atk_lr} gamma={gamma}")

    try:
        result = rla._train_and_evaluate(grid, LAMBDA_BD, atk_cfg, run_id, run_dir)
        manifest.update(result)
        manifest["status"] = "success"
    except Exception as e:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(e).__name__}: {e}"
        manifest["traceback"] = traceback.format_exc()
        print(f"[{run_id}] FAILED: {manifest['error']}")
    finally:
        ProbeAttack.atk_lr = None
        ProbeAttack.gamma = None
    manifest["end_time"] = time.time()
    manifest_file.write_text(json.dumps(manifest, indent=2, default=_json_default))
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for grid in GRIDS:
        for lr in P1_SETTINGS:
            run_probe(grid, f"p1_lr{lr:g}", atk_lr=lr, gamma=None, force=args.force)
        for g in P2_SETTINGS:
            run_probe(grid, f"p2_gamma{g:g}", atk_lr=None, gamma=g, force=args.force)

    print("PROBE BATCH COMPLETE")


if __name__ == "__main__":
    main()
