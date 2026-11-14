"""
Stage 1b job runner -- repairs the attack record after Stage 1.1 found the
IEEE14 Gate B pass was an honest-baseline artifact.

Job specs (comma-separated on the CLI), each runs one federated attack:
    b5:<grid>:<offset>                    B5 soft target alone
    b5b3:<grid>:<offset>:<radius_mult>    B5 + norm projection, radius = radius_mult x median honest update norm

Existing successful runs are skipped (same skip-if-manifest convention as the
other v2 drivers). Every run now writes `asr_audit` (clean-model baseline,
strict hit rate) into metrics.json via v2/common/asr_audit.py.

CLI: python v2/phase_b_repair/run_stage1b_jobs.py --jobs b5:ieee14:0.035,b5b3:ieee14:0.035:2
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_b5_soft_target  # noqa: E402
import run_b5_projected  # noqa: E402


def run(spec: str):
    parts = spec.split(":")
    kind, grid, offset = parts[0], parts[1], float(parts[2])
    if kind == "b5":
        return run_b5_soft_target.run_one(grid, offset=offset, force=False)
    if kind == "b5b3":
        return run_b5_projected.run_one(grid, offset=offset, force=False, radius_mult=float(parts[3]))
    raise ValueError(spec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    args = ap.parse_args()
    for spec in args.jobs.split(","):
        print(f"=== job {spec} ===", flush=True)
        run(spec)
    print("JOBS COMPLETE", flush=True)
