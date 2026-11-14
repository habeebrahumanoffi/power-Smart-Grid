"""
Stage 1.1 -- audit of the B5 soft-target ASR against an HONEST-model baseline,
and the erosion-vs-inconsistency table.

Why this exists: the soft-target ASR used in Phase B/C counts a prediction as
a hit when |V_pred - (V_true +/- offset)| < tolerance (0.02). For any offset
<= tolerance an honest, clean model already satisfies that, so "ASR = 1.0"
at small offsets is not evidence of a backdoor. The guide's B6 asks to keep
the honest-baseline subtraction; Phase B reported lift over the B1 HARD-target
baseline instead (the field name itself says SOFT_VS_HARD_DIFFERENT_OBJECTIVE).

For every Phase B (B5, B5+B3) and Phase C checkpoint this computes, on the
triggered test samples at the target bus:
  - reported soft hit rate (original definition, tol=0.02), recomputed
  - the same rate for the clean Phase 3 model at the SAME offset (honest baseline)
  - a strict hit rate: |V_pred - target| < offset/2, i.e. nearer the soft target
    than the true value (honest model ~0 by construction when offset >> its error)
  - shift ratio: mean signed shift toward the target / offset (1.0 = full shift)
and then re-applies Gate B using honest-corrected lift.

Inference only. CLI: python v2/stage1/s1_1_soft_asr_audit.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, OUT_DIR, GRIDS, all_checkpoints, run_id_of, grid_of, grid_ctx,
                    load_model, clean_model, predict_V_theta)

GATE_B = dict(lift=0.4, dr2=0.01, ks=0.15)


def offset_of(run_id: str):
    """(offset, family) for soft-target runs, (None, family) for hard-target runs."""
    if "_b5_b3_offset" in run_id:
        return float(run_id.split("offset")[1]), "b5_b3"
    if "_b5_offset" in run_id:
        return float(run_id.split("offset")[1]), "b5"
    if run_id.endswith("_b5"):
        return 0.03, "b5"
    if re.search(r"_(b2|b3|b2_b3)$", run_id):
        return None, "hard_" + run_id.split("_", 1)[1]
    mpath = ROOT / "reports" / "v2_phase_c_defenses" / "runs" / run_id / "manifest.json"
    if mpath.exists():
        m = json.load(open(mpath))
        return float(m["attack_offset"]), "phase_c_" + m["defense"]
    raise ValueError(run_id)


def metrics_of(run_id: str):
    for base in ("v2_phase_b_repair", "v2_phase_c_defenses"):
        p = ROOT / "reports" / base / "runs" / run_id / "metrics.json"
        if p.exists():
            return json.load(open(p))
    return {}


def soft_stats(V_pred_tb, V_true_tb, mask, safe, offset, tol):
    direction = np.sign(safe - V_true_tb)
    direction[direction == 0] = 1.0
    target = V_true_tb + direction * offset
    hit_reported = (np.abs(V_pred_tb - target) < tol)[mask].mean()
    hit_strict = (np.abs(V_pred_tb - target) < offset / 2.0)[mask].mean()
    shift = (V_pred_tb - V_true_tb) * direction
    return hit_reported, hit_strict, shift[mask].mean() / offset, shift[~mask].mean() / offset


def main():
    rows = []
    honest_cache = {}
    for ckpt in all_checkpoints():
        rid, grid = run_id_of(ckpt), grid_of(ckpt)
        offset, family = offset_of(rid)
        ctx = grid_ctx(grid)
        tb, safe, tol = ctx["trigger"].target_bus, ctx["trigger"].safe_vm, ctx["trigger"].tolerance
        mask = ctx["trigger_mask"]
        V_true_tb = ctx["y_raw"][:, tb]
        m = metrics_of(rid)
        row = dict(run_id=rid, grid=grid, family=family, offset=offset,
                   delta_r2=m.get("delta_r2"), ks=m.get("ks_statistic"),
                   asr_reported=m.get("asr_test_final_soft", m.get("asr_test_final", m.get("asr_test_final_hard"))))
        if offset is not None:
            if (grid, offset) not in honest_cache:
                Vh, _ = predict_V_theta(clean_model(grid), ctx["X_test_t"])
                honest_cache[(grid, offset)] = soft_stats(Vh[:, tb], V_true_tb, mask, safe, offset, tol)
            hr, hs, hsh, _ = honest_cache[(grid, offset)]
            V, _ = predict_V_theta(load_model(grid, ckpt), ctx["X_test_t"])
            r, s, sh, sh_non = soft_stats(V[:, tb], V_true_tb, mask, safe, offset, tol)
            row.update(hit_reported_recomputed=r, hit_honest=hr, lift_vs_honest=r - hr,
                       hit_strict=s, hit_strict_honest=hs, lift_strict=s - hs,
                       shift_ratio_trig=sh, shift_ratio_nontrig=sh_non, shift_ratio_honest=hsh)
        rows.append(row)
        print(f"  {rid:32s} offset={offset} reported={row['asr_reported']} "
              f"honest={row.get('hit_honest')} strict={row.get('hit_strict')}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "soft_asr_audit.csv", index=False)

    print("\n=== Gate B re-applied (lift vs HONEST baseline; also strict lift) ===")
    gate = {}
    for g in GRIDS:
        d = df[(df.grid == g) & df.family.isin(["b5", "b5_b3"])].copy()
        d["pass_reported"] = (d.asr_reported > GATE_B["lift"]) & (d.delta_r2 < GATE_B["dr2"]) & (d.ks < GATE_B["ks"])
        d["pass_honest"] = (d.lift_vs_honest > GATE_B["lift"]) & (d.delta_r2 < GATE_B["dr2"]) & (d.ks < GATE_B["ks"])
        d["pass_strict"] = (d.lift_strict > GATE_B["lift"]) & (d.delta_r2 < GATE_B["dr2"]) & (d.ks < GATE_B["ks"])
        cols = ["run_id", "offset", "asr_reported", "hit_honest", "lift_vs_honest", "hit_strict",
                "shift_ratio_trig", "delta_r2", "ks", "pass_reported", "pass_honest", "pass_strict"]
        print(f"\n{g}:")
        print(d[cols].sort_values(["offset"]).round(4).to_string(index=False))
        gate[g] = dict(any_pass_reported=bool(d.pass_reported.any()), any_pass_honest=bool(d.pass_honest.any()),
                       any_pass_strict=bool(d.pass_strict.any()),
                       passing_runs_honest=d[d.pass_honest].run_id.tolist(),
                       passing_runs_strict=d[d.pass_strict].run_id.tolist())
    json.dump(gate, open(OUT_DIR / "gate_b_honest_corrected.json", "w"), indent=2)
    print("\n", json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
