"""
Stage 4 runner -- FLAME and FoolsGold against each grid's main single-client attack, the same attacks the five
Phase C defenses faced (so the rows join the existing Gate C table):
  IEEE14:  B5 soft target, offset 0.03, no self-projection (tag "v2b5" setting of Stage 1b; run id ieee14s4_<defense>)
  IEEE39:  B5 offset 0.03 (Phase C default; run id ieee39_<defense>)
  IEEE118: B5 offset 0.03 (Phase C default; run id ieee118_<defense>)
Seed 42, rounds 80-99, lambda_bd 100, single malicious client -- unchanged from Phase C.
Runs sequentially in one process; each run is skipped if its manifest already says success.

CLI: python v2/stage4/run_stage4.py --grids ieee14,ieee39 [--defenses flame,foolsgold]
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DRIVER = ROOT / "v2" / "phase_c_defenses" / "run_phase_c.py"
ATTACK_ARGS = {
    "ieee14": ["--offset", "0.03", "--no-projection", "--tag", "s4"],
    "ieee39": [],
    "ieee118": [],
}

ap = argparse.ArgumentParser()
ap.add_argument("--grids", default="ieee14,ieee39")
ap.add_argument("--defenses", default="flame,foolsgold")
ap.add_argument("--force", action="store_true", help="re-run even if a successful manifest exists")
a = ap.parse_args()
failed = []
for grid in a.grids.split(","):
    for d in a.defenses.split(","):
        cmd = [sys.executable, str(DRIVER), "--grid", grid, "--defense", d] + ATTACK_ARGS[grid]
        if a.force:
            cmd.append("--force")
        print(">>", " ".join(cmd[1:]), flush=True)
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            failed.append((grid, d))
print("STAGE4 DONE", "failed:" if failed else "all ok", failed or "", flush=True)
