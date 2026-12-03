"""
Stage 5 sweep runner: adaptive variants branched from each seed's paired clean round-79 state.
Threads follow the paired clean run (branching is bit-exact only at the clean run's thread count):
IEEE14 clean runs used 2 threads (seed 1: 3), IEEE39 used 3.

CLI: python v2/stage5/run_sweep.py --grid ieee39 --seeds 1-3 [--variants all|E0,Eres0.1,...] [--shard i/n]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs  # noqa: E402,F401  (registers the variants)
from run_population_job import run_job, VARIANTS as J_VARIANTS  # noqa: E402
from run_matrix import parse_seeds  # noqa: E402

THREADS = {"ieee14": lambda s: 3 if s == 1 else 2, "ieee39": lambda s: 3, "ieee118": lambda s: 3}

ap = argparse.ArgumentParser()
ap.add_argument("--grid", required=True)
ap.add_argument("--seeds", required=True)
ap.add_argument("--variants", default="all")
ap.add_argument("--shard", default="0/1")
a = ap.parse_args()
i, n = map(int, a.shard.split("/"))
names = [v for v in configs.NAMES if v != "E0"] if a.variants == "all" else a.variants.split(",")
jobs = [(s, v) for s in parse_seeds(a.seeds) for v in names]
failed = []
for k, (seed, v) in enumerate(jobs):
    if k % n != i:
        continue
    torch.set_num_threads(THREADS[a.grid](seed))
    mode = "full" if J_VARIANTS[a.grid][v].get("attack_start", 80) < 80 else "branch"
    m = run_job(a.grid, seed, v, mode)
    if m["status"] != "success":
        failed.append((seed, v, m.get("error")))
print("SWEEP DONE", "failed:" if failed else "all ok", failed or "", flush=True)
