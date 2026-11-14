"""
Stage 1b summary -- every soft-target Phase B run (B5, B5+B3 at any projection
radius), re-scored from its checkpoint with the shared clean-model audit, and
Gate B re-applied on the honest-corrected basis. Writes
reports/v2_stage1b/soft_attack_search.csv, gate_b_search.json and a figure.

Gate B (honest-corrected): lift_vs_honest > 0.4 AND delta_r2 < 0.01 AND KS < 0.15.
"Strong" additionally requires lift_strict > 0.4 (hit only when nearer the soft
target than the true value).
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, GRIDS, grid_ctx, load_model, predict_V_theta
sys.path.insert(0, str(ROOT))
from v2.common.asr_audit import soft_asr_audit  # noqa: E402

OUT = ROOT / "reports" / "v2_stage1b"
OUT.mkdir(parents=True, exist_ok=True)
RUNS = ROOT / "reports" / "v2_phase_b_repair" / "runs"
CK = ROOT / "v2" / "phase_b_repair" / "checkpoints"

PAT = re.compile(r"^(ieee\d+)_(b5_b3_offset|b5_offset|b5)([0-9.e-]*?)(?:_k([0-9.]+))?$")


def parse(run_id):
    m = PAT.match(run_id)
    if not m:
        return None
    grid, fam, off, k = m.groups()
    if fam == "b5":
        return grid, "b5", 0.03, None
    return grid, ("b5_b3" if fam.startswith("b5_b3") else "b5"), float(off), (float(k) if k else (1.0 if fam.startswith("b5_b3") else None))


def main():
    rows = []
    for mp in sorted(RUNS.glob("*/metrics.json")):
        rid = mp.parent.name
        p = parse(rid)
        if p is None:
            continue
        ck = CK / f"{rid}_final.pt"
        if not ck.exists():
            continue
        grid, fam, off, k = p
        m = json.load(open(mp))
        ctx = grid_ctx(grid)
        V, _ = predict_V_theta(load_model(grid, ck), ctx["X_test_t"])
        a = soft_asr_audit(grid, V, ctx["y_raw"][:, :ctx["n_bus"]], ctx["trigger_mask"], off)
        a.pop("offset")
        rows.append(dict(run_id=rid, grid=grid, family=fam, offset=off, radius_mult=k,
                         delta_r2=m["delta_r2"], ks=m["ks_statistic"], **a))
    df = pd.DataFrame(rows).sort_values(["grid", "family", "radius_mult", "offset"])
    df["gate_b_honest"] = (df.lift_vs_honest > 0.4) & (df.delta_r2 < 0.01) & (df.ks < 0.15)
    df["gate_b_strong"] = df.gate_b_honest & (df.lift_strict > 0.4)
    df.to_csv(OUT / "soft_attack_search.csv", index=False)

    cols = ["run_id", "offset", "radius_mult", "asr_reported", "asr_honest", "lift_vs_honest", "asr_strict",
            "shift_ratio_trig", "delta_r2", "ks", "gate_b_honest", "gate_b_strong"]
    summary = {}
    for g in GRIDS:
        d = df[(df.grid == g) & (df.offset >= 0.025)]
        if len(d):
            print(f"\n=== {g} (offsets >= 0.025, i.e. where the clean model scores ~0) ===")
            print(d[cols].round(3).to_string(index=False))
        summary[g] = dict(n_runs=int(len(d)),
                          gate_b_honest=d[d.gate_b_honest].run_id.tolist(),
                          gate_b_strong=d[d.gate_b_strong].run_id.tolist())
    json.dump(summary, open(OUT / "gate_b_search.json", "w"), indent=2)
    print("\n", json.dumps(summary, indent=2))

    d14 = df[(df.grid == "ieee14") & (df.offset >= 0.025)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, col, title in [(axes[0], "lift_vs_honest", "lift over clean model (tolerance definition)"),
                           (axes[1], "ks", "KS of clean-subset residuals (stealth: < 0.15)"),
                           (axes[2], "shift_ratio_trig", "mean shift toward target / offset")]:
        for label, sub in [("B5 alone", d14[d14.family == "b5"])] + \
                          [(f"B5+B3, radius x{k:g}", d14[(d14.family == "b5_b3") & (d14.radius_mult == k)])
                           for k in sorted(d14[d14.family == "b5_b3"].radius_mult.dropna().unique())]:
            s = sub.sort_values("offset")
            if len(s):
                ax.plot(s.offset, s[col], marker="o", label=label)
        if col == "lift_vs_honest":
            ax.axhline(0.4, color="grey", ls=":")
        if col == "ks":
            ax.axhline(0.15, color="grey", ls=":")
        ax.set_xlabel("soft offset (p.u.)"); ax.set_title(title, fontsize=10); ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("IEEE14 attack search, offsets 0.025-0.05 (single seed)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "ieee14_attack_search.png", dpi=150)


if __name__ == "__main__":
    main()
