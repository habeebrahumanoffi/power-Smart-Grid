"""
v2 Step 2 -- P3 (attack-window timing variants) + P4 (IEEE14 higher lambda_bd).

Completes Step 2's go/no-go probe (P1+P2 already run and reported in
run_probe.py / v2/STEP_BY_STEP_GUIDE.md). Reuses
experiments/phase_b_core/run_late_attack.py:_train_and_evaluate unmodified,
with attacks.backdoor_attack.BackdoorAttack monkeypatched to
v2.probes.attack_probe.ProbeAttack -- but atk_lr=None, gamma=None
throughout (this file isolates two NEW hypotheses, H3/H4, not H1/H2, so
neither existing probe override is engaged; ProbeAttack behaves identically
to the unmodified BackdoorAttack here).

H3 (attack-window LENGTH, end fixed at round 99): does attack DURATION,
independent of lambda_bd/lr/gamma, change final-checkpoint persistence?
The existing B1 baseline (20 rounds, 80-99) already covers the midpoint --
not rerun here. New: 5 rounds (95-99), 10 rounds (90-99), 40 rounds
(60-99). Grids: ieee14, ieee39 (same as P1/P2).

H4 (IEEE14 lambda_bd beyond 100): IEEE14 produced the single best P1 lift
of any probe setting on either grid (+0.2295 at lr=1e-3, Step 2 table).
Does raising lambda_bd further (default lr/gamma otherwise, window
unchanged at 80-99) continue that trend, or hit the same utility-destroying
wall B2/P2-gamma8 did? New: lambda_bd in {200, 500, 1000}, IEEE14 only.

make_attack_config() from run_late_attack.py is NOT reused here -- it
hardcodes the module-level ATTACK_ROUNDS constant. AttackConfig is built
directly with the same fields and a custom attack_rounds/lambda_bd.
run_late_attack.py is not edited.

Isolation: writes to reports/v2/probes/runs/ (same directory as P1/P2, a
disjoint run_id scheme: "{grid}_probe_p3_window<n>" / "ieee14_probe_p4_lambda<v>")
and v2/probes/checkpoints/ (same as P1/P2) -- never touches
experiments/phase_b_core/checkpoints/ or reports/phase_b_core/.

CLI: python v2/probes/run_probe_p3_p4.py [--force]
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
from attacks.attack_config import AttackConfig  # noqa: E402
from v2.probes.attack_probe import ProbeAttack  # noqa: E402

rla.BackdoorAttack = ProbeAttack  # monkeypatch: _train_and_evaluate resolves this name at call time

PROBE_CKPT_DIR = ROOT / "v2" / "probes" / "checkpoints"
PROBE_CKPT_DIR.mkdir(parents=True, exist_ok=True)
rla.CKPT_DIR = PROBE_CKPT_DIR  # isolate from experiments/phase_b_core/checkpoints/

RUNS_DIR = ROOT / "reports" / "v2" / "probes" / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_LAMBDA_BD = 100.0
MALICIOUS_CLIENT_IDS = (0,)

# P3: window length, end fixed at round 99. 20-round baseline (80-99) already
# exists in Phase-B Core (ieee14_lambda100 / ieee39_lambda100) -- not rerun.
P3_WINDOWS = [5, 10, 40]  # -> rounds (95,99) / (90,99) / (60,99)
P3_GRIDS = ["ieee14", "ieee39"]

# P4: lambda_bd beyond the matrix's max (100), IEEE14 only (the grid where
# P1 showed the clearest-if-still-costly lift), default rounds/lr/gamma.
P4_LAMBDAS = [200.0, 500.0, 1000.0]
P4_GRID = "ieee14"


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _make_config(grid: str, lambda_bd: float, attack_rounds: tuple) -> AttackConfig:
    return AttackConfig(
        grid=grid, n_malicious_clients=1, malicious_client_ids=MALICIOUS_CLIENT_IDS,
        attack_every_round=False, attack_rounds=attack_rounds, lambda_bd=lambda_bd,
    )


def run_one(run_id: str, grid: str, lambda_bd: float, attack_rounds: tuple, extra: dict, force: bool = False) -> dict:
    run_dir = RUNS_DIR / run_id
    manifest_file = run_dir / "manifest.json"
    if manifest_file.exists() and not force:
        existing = json.loads(manifest_file.read_text())
        if existing.get("status") == "success":
            print(f"[{run_id}] already succeeded -- skipping (use --force to rerun)")
            return existing

    run_dir.mkdir(parents=True, exist_ok=True)
    ProbeAttack.atk_lr = None
    ProbeAttack.gamma = None

    atk_cfg = _make_config(grid, lambda_bd, attack_rounds)
    manifest = dict(
        run_id=run_id, grid=grid, lambda_bd=lambda_bd,
        attack_start_round=attack_rounds[0], attack_end_round=attack_rounds[-1],
        window_len=len(attack_rounds), **extra,
        start_time=time.time(), status="running", error=None,
    )
    manifest_file.write_text(json.dumps(manifest, indent=2, default=_json_default))
    print(f"[{run_id}] starting: lambda_bd={lambda_bd} rounds={attack_rounds[0]}-{attack_rounds[-1]} "
          f"({len(attack_rounds)} rounds)")

    try:
        result = rla._train_and_evaluate(grid, lambda_bd, atk_cfg, run_id, run_dir)
        manifest.update(result)
        manifest["status"] = "success"
    except Exception as e:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(e).__name__}: {e}"
        manifest["traceback"] = traceback.format_exc()
        print(f"[{run_id}] FAILED: {manifest['error']}")
    manifest["end_time"] = time.time()
    manifest_file.write_text(json.dumps(manifest, indent=2, default=_json_default))
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for grid in P3_GRIDS:
        for window_len in P3_WINDOWS:
            rounds = tuple(range(100 - window_len, 100))
            run_id = f"{grid}_probe_p3_window{window_len}"
            run_one(run_id, grid, BASELINE_LAMBDA_BD, rounds, {"probe_id": f"p3_window{window_len}"}, force=args.force)

    for lam in P4_LAMBDAS:
        baseline_rounds = tuple(range(80, 100))
        run_id = f"{P4_GRID}_probe_p4_lambda{int(lam)}"
        run_one(run_id, P4_GRID, lam, baseline_rounds, {"probe_id": f"p4_lambda{int(lam)}"}, force=args.force)

    print("P3/P4 PROBE BATCH COMPLETE")


if __name__ == "__main__":
    main()
