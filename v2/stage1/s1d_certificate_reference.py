"""
Stage 1d -- re-evaluate the integrity certificate with a FIXED, clean-model
reference instead of the audited model's own, label-using calibration.

What changes vs the deployed certificate (physbdd/pfis.py:90,
experiments/phase_b_core/run_late_attack.py:470):
  deployed   tau_pfis = 95th pct of the AUDITED model's own PFIS over samples the
             trigger mask marks non-triggered; n3 normalised by the audited
             model's own D3 95th pct  -> flagged rate ~5% by construction.
  here       tau_pfis_ref = 95th pct of the CLEAN Phase-3 model's PFIS over a
             random 50% calibration split of the test set (no labels); n3 uses
             the clean model's D3 95th pct (fixed); tau1/tau2 as deployed (Phase 5,
             clean-model based); D4 per-sample score as deployed (cached, data-only).
  unchanged  decision rule: flagged rate < 0.08 TRUSTED; >= 0.12 and D4 coherent
             POISONED; else SUSPICIOUS (constants imported from physbdd.certificate).
Every audited checkpoint (and the clean model, as the control) is scored on the
OTHER 50% (held-out split) so the clean model's own score is not trivially at
its calibration point. Trigger masks are used only afterwards, for evaluation.

D3 ranking buses: ranked on D1-flagged samples of the audited model (label-free,
as deployed); only the D3 normaliser is fixed.

CLI: python v2/stage1/s1d_certificate_reference.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, OUT_DIR, GRIDS, all_checkpoints, run_id_of, grid_of, grid_ctx, load_model,
                    clean_model)

from physbdd.d2_strip import strip_variance  # noqa: E402
from physbdd.pfis import d4_per_sample_score, WEIGHTS  # noqa: E402
from physbdd.certificate import (FLAGGED_RATE_TRUSTED_MAX, FLAGGED_RATE_POISONED_MIN,  # noqa: E402
                                 MIN_D4_IOU_FOR_POISONED)
from v2.common.residuals import per_sample_residual  # noqa: E402

TOP_K = 5
PHASE5 = ROOT / "reports" / "phase5"
SPLIT_SEED = 7


def squash(s):
    return s / (1 + s)


def raw_signals(grid, model, ctx):
    """D1, D2, D3 (deployed per-sample forms) for one model on all test samples."""
    n_bus = ctx["n_bus"]
    V_true = ctx["y_raw"][:, :n_bus]
    th_true = ctx["y_raw"][:, n_bus:]
    r_p, r_q = per_sample_residual(model, ctx["X_test"], V_true, th_true, ctx["G"], ctx["B"])
    per_bus = r_p ** 2 + r_q ** 2
    d1 = per_bus.sum(axis=1)  # same sum-of-squares as the deployed per-sample residual
    tau1 = json.load(open(PHASE5 / f"{grid}_d1_summary.json"))["tau"]
    flagged = d1 > tau1
    rank_set = per_bus[flagged] if flagged.any() else per_bus
    top = np.argsort(rank_set.mean(axis=0))[::-1][:TOP_K]
    d3 = per_bus[:, top].sum(axis=1)
    Gt = torch.tensor(ctx["G"], dtype=torch.float32)
    Bt = torch.tensor(ctx["B"], dtype=torch.float32)
    d2 = strip_variance(model, ctx["X_test_t"], torch.tensor(V_true, dtype=torch.float32),
                        torch.deg2rad(torch.tensor(th_true, dtype=torch.float32)), Gt, Bt)
    return d1, d2, d3


def pfis_fixed(d1, d2, d3, d4, tau1, tau2, q3_ref):
    n1 = squash(d1 / (tau1 + 1e-12))
    n2 = squash(d2 / (tau2 + 1e-12))
    n3 = squash(d3 / (q3_ref + 1e-12))
    n4 = squash(d4 / (d4.max() + 1e-12)) if d4.max() > 0 else d4
    return WEIGHTS["D1"] * n1 + WEIGHTS["D2"] * n2 + WEIGHTS["D3"] * n3 + WEIGHTS["D4"] * n4


def status_of(rate, d4_coh):
    if rate < FLAGGED_RATE_TRUSTED_MAX:
        return "TRUSTED"
    if rate >= FLAGGED_RATE_POISONED_MIN and d4_coh:
        return "POISONED"
    return "SUSPICIOUS"


def main():
    rows = []
    refs = {}
    t0 = time.time()
    for grid in GRIDS:
        ctx = grid_ctx(grid)
        n = len(ctx["X_test"])
        rng = np.random.default_rng(SPLIT_SEED)
        perm = rng.permutation(n)
        cal, held = perm[: n // 2], perm[n // 2:]
        tau1 = json.load(open(PHASE5 / f"{grid}_d1_summary.json"))["tau"]
        tau2 = json.load(open(PHASE5 / f"{grid}_d2_summary.json"))["tau"]
        d4_sum = json.load(open(PHASE5 / f"{grid}_d4_summary.json"))
        d4_coh = bool(d4_sum["recovered_scale_range"] is not None and d4_sum["dim_iou"] > MIN_D4_IOU_FOR_POISONED)
        d4 = d4_per_sample_score(grid)

        cm = clean_model(grid)
        d1c, d2c, d3c = raw_signals(grid, cm, ctx)
        q3_ref = float(np.quantile(d3c[cal], 0.95))
        pf_c = pfis_fixed(d1c, d2c, d3c, d4, tau1, tau2, q3_ref)
        tau_ref = float(np.quantile(pf_c[cal], 0.95))  # label-free
        refs[grid] = dict(tau1=tau1, tau2=tau2, q3_ref=q3_ref, tau_pfis_ref=tau_ref, d4_coherent=d4_coh,
                          n_cal=len(cal), n_held=len(held))
        print(f"[{grid}] ref tau_pfis={tau_ref:.4f} q3_ref={q3_ref:.4g} d4_coherent={d4_coh}", flush=True)

        def add(run_id, model, kind):
            d1, d2, d3 = raw_signals(grid, model, ctx)
            pf = pfis_fixed(d1, d2, d3, d4, tau1, tau2, q3_ref)
            rate = float((pf[held] > tau_ref).mean())
            mask = ctx["trigger_mask"][held]
            rate_trig = float((pf[held][mask] > tau_ref).mean()) if mask.any() else np.nan
            rate_non = float((pf[held][~mask] > tau_ref).mean()) if (~mask).any() else np.nan
            rows.append(dict(run_id=run_id, grid=grid, kind=kind, flagged_rate_ref=rate,
                             flagged_rate_trig=rate_trig, flagged_rate_nontrig=rate_non,
                             pfis_mean=float(pf[held].mean()), status_ref=status_of(rate, d4_coh),
                             d1_mean=float(d1[held].mean())))

        add(f"{grid}_CLEAN", cm, "clean")
        for ck in [c for c in all_checkpoints() if grid_of(c) == grid]:
            rid = run_id_of(ck)
            add(rid, load_model(grid, ck), "audited")
            if len(rows) % 10 == 0:
                print(f"  {len(rows)} models scored, {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)

    # original (self-calibrated) status from each run's detector_metrics.json
    orig = {}
    for r in df.run_id:
        for base in ("v2_phase_b_repair", "v2_phase_c_defenses"):
            p = ROOT / "reports" / base / "runs" / r / "detector_metrics.json"
            if p.exists():
                d = json.load(open(p))
                orig[r] = (d["certificate_status"], d["flagged_rate_overall"])
    df["status_orig"] = df.run_id.map(lambda r: orig.get(r, (None, None))[0])
    df["flagged_rate_orig"] = df.run_id.map(lambda r: orig.get(r, (None, None))[1])

    df.to_csv(OUT_DIR / "certificate_reference.csv", index=False)
    json.dump(refs, open(OUT_DIR / "certificate_reference_params.json", "w"), indent=2)
    print(f"done {len(df)} models in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
