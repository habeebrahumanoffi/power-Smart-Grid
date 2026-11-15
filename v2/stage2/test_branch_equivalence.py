"""
Branch-equivalence test (design section 2.3). On one (grid, seed) it runs
  1. the clean run              (full, saves the round-79 state + RNG)
  2. the poisoned run, FULL     (rounds 0-99 with the attack from round 80)
  3. the poisoned run, BRANCHED (restores clean round-79 state + RNG, rounds 80-99)
and checks, bit-for-bit (torch.equal on every tensor):
  (a) poisoned-full round-79 state == clean round-79 state     (rounds 0-79 identical)
  (b) poisoned-full final state    == poisoned-branched final  (branching is exact)
Writes reports/v2_population/_equivalence/{grid}_s{seed}.json. Branching is only
adopted for the population if both checks pass.

CLI: python v2/stage2/test_branch_equivalence.py --grid ieee14 --seed 1 --variant A
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_population_job import (run_job, run_id_of, POP_REPORTS, POP_CKPT)  # noqa: E402


def states_equal(a, b):
    ka, kb = set(a), set(b)
    if ka != kb:
        return False, [f"key mismatch {ka ^ kb}"]
    bad = [k for k in a if not torch.equal(a[k], b[k])]
    return len(bad) == 0, bad


def max_abs_diff(a, b):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="ieee14")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--variant", default="A", choices=["A", "B"])
    a = ap.parse_args()

    eq_root = POP_REPORTS / "_equivalence"
    m_clean = run_job(a.grid, a.seed, "clean", "full")
    full_id = run_id_of(a.grid, a.seed, a.variant) + "_full"
    m_full = run_job(a.grid, a.seed, a.variant, "full", run_id=full_id, out_root=eq_root)
    m_branch = run_job(a.grid, a.seed, a.variant, "branch")
    assert all(m["status"] == "success" for m in (m_clean, m_full, m_branch)), "a job failed"

    clean_dir = POP_CKPT / a.grid / run_id_of(a.grid, a.seed, "clean")
    full_dir = POP_CKPT / a.grid / full_id
    branch_dir = POP_CKPT / a.grid / run_id_of(a.grid, a.seed, a.variant)

    b_clean = torch.load(clean_dir / "branch_r079.pt", map_location="cpu", weights_only=False)
    b_full = torch.load(full_dir / "branch_r079.pt", map_location="cpu", weights_only=False)
    ok_a, bad_a = states_equal(b_clean["state"], b_full["state"])
    rng_equal = bool(torch.equal(b_clean["torch_rng"], b_full["torch_rng"]))

    f_full = torch.load(full_dir / "final.pt", map_location="cpu")
    f_branch = torch.load(branch_dir / "final.pt", map_location="cpu")
    ok_b, bad_b = states_equal(f_full, f_branch)

    out = {"grid": a.grid, "seed": a.seed, "variant": a.variant,
           "a_round79_state_identical": ok_a, "a_round79_rng_identical": rng_equal,
           "a_differing_tensors": bad_a, "a_max_abs_diff": max_abs_diff(b_clean["state"], b_full["state"]),
           "b_final_state_identical": ok_b, "b_differing_tensors": bad_b,
           "b_max_abs_diff": max_abs_diff(f_full, f_branch),
           "final_sha256_full": m_full["final_sha256"], "final_sha256_branch": m_branch["final_sha256"],
           "branching_adopted": bool(ok_a and rng_equal and ok_b)}
    eq_root.mkdir(parents=True, exist_ok=True)
    (eq_root / f"{a.grid}_s{a.seed:02d}_{a.variant}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
