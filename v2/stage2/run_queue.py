"""
Stage 2 -- shared work queue for population jobs (load-balanced alternative to run_matrix.py's static shards).

Start several workers with the SAME arguments and the same OMP_NUM_THREADS; each worker repeatedly claims the
next unclaimed job (lock file created with O_EXCL), runs it with run_population_job.run_job, and exits when
nothing is left. Long clean runs are claimed before short branched runs; a branched run is only claimable once
its paired clean run has succeeded. Finished jobs (manifest success with matching spec) are skipped, and
interrupted jobs resume from resume.pt, exactly as with run_matrix.py.

Clear stale locks (from killed workers) before starting a new set of workers: --reset-locks, run once, alone.

CLI: python v2/stage2/run_queue.py --grid ieee118 --seeds 11-20 [--variants clean,A,B] [--reset-locks]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_population_job import run_job, run_id_of, POP_REPORTS  # noqa: E402
from run_matrix import parse_seeds  # noqa: E402

LOCKS = POP_REPORTS / "locks"


def status(grid, rid):
    p = POP_REPORTS / grid / rid / "manifest.json"
    return json.loads(p.read_text()).get("status") if p.exists() else None


def claim(rid):
    LOCKS.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCKS / f"{rid}.lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--variants", default="clean,A,B")
    ap.add_argument("--reset-locks", action="store_true")
    a = ap.parse_args()
    if a.reset_locks:
        n = 0
        for f in LOCKS.glob("*.lock") if LOCKS.exists() else []:
            f.unlink()
            n += 1
        print(f"removed {n} locks")
        return
    seeds = parse_seeds(a.seeds)
    variants = a.variants.split(",")
    jobs = [(s, "clean") for s in seeds if "clean" in variants] + \
           [(s, v) for s in seeds for v in variants if v != "clean"]
    failed = []
    while True:
        pending, ran = 0, False
        for seed, v in jobs:
            rid = run_id_of(a.grid, seed, v)
            if status(a.grid, rid) == "success" or (LOCKS / f"{rid}.lock").exists():
                continue
            pending += 1
            if v != "clean" and status(a.grid, run_id_of(a.grid, seed, "clean")) != "success":
                continue
            if not claim(rid):
                continue
            m = run_job(a.grid, seed, v, "full" if v == "clean" else "branch")
            if m["status"] != "success":
                failed.append((seed, v, m.get("error")))
            ran = True
            break
        if not ran:
            if pending == 0:
                break
            time.sleep(30)
    print("QUEUE DONE", "failed:" if failed else "all ok", failed or "", flush=True)


if __name__ == "__main__":
    main()
