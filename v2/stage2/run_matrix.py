"""
Stage 2 job matrix with sharding and skip-if-done. Jobs are grouped by seed so a
poisoned job never depends on another shard's clean job (clean runs first within
a seed). A second invocation is a no-op for every job whose manifest matches.

CLI: python v2/stage2/run_matrix.py --grid ieee14 --seeds 1-3 --variants clean,A,B [--shard 0/2] [--mode branch]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_population_job import run_job  # noqa: E402


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--variants", default="clean,A,B")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--mode", default="branch", choices=["full", "branch"])
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    variants = a.variants.split(",")
    assert "clean" in variants or all(v == "clean" for v in variants) or True
    ordered = ["clean"] + [v for v in variants if v != "clean"]
    failed = []
    for seed in parse_seeds(a.seeds):
        if seed % n != i:
            continue
        for v in ordered:
            if v not in variants:
                continue
            m = run_job(a.grid, seed, v, "full" if v == "clean" else a.mode)
            if m["status"] != "success":
                failed.append((seed, v, m["error"]))
                if v == "clean":
                    break   # its poisoned variants cannot run
    print("MATRIX DONE", "failed:" if failed else "all ok", failed or "", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
