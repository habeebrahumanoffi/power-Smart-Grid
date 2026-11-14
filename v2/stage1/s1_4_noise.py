"""
Stage 1.4 / F4 -- measurement-noise robustness of the residual detectors.

Noise model (multiplicative Gaussian, per element, level sigma in {0, 0.5, 1, 2}%):
  - model INPUTS: raw load P/Q (inverse-transformed from the standardised X)
    multiplied by (1 + sigma*N(0,1)), re-standardised, then fed to the model.
    The trigger mask is the TRUE (noise-free) trigger condition, so a noisy
    sample can fail to fire the backdoor -- that is the realistic effect.
  - SPECIFIED injections used inside the residual (P_spec, Q_spec, computed
    from the true state): same multiplicative noise.
Models: the clean Phase 3 model (false-alarm rate) and each grid's B5 backdoor
(offset 0.03, the one valid backdoor on every grid per s1_1). 5 noise draws
per level, mean +/- sd reported.

Detectors scored: D1 (flag rate at the FIXED noise-free clean-model tau from
Phase 5, and AUROC), D3 (top-5 aggregate, AUROC), c_part (AUROC). D4 is the
data-only grid-level scan cached in Phase 5, independent of the model's
measurements by construction, so it is not noised and not reported here.

Also reports the backdoor's own survival under input noise (soft ASR with the
repo's tolerance on the triggered samples).

CLI: python v2/stage1/s1_4_noise.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, OUT_DIR, GRIDS, grid_ctx, load_model, clean_model
from pinn.physics_loss import power_flow_pq, precompute_spec_injection
from v2.common.residuals import concentration_features

SIGMAS = [0.0, 0.005, 0.01, 0.02]
N_DRAWS = 5
TOP_K = 5
SOFT_OFFSET = 0.03


def noisy_residual(model, ctx, sigma, rng):
    n_bus = ctx["n_bus"]
    X_raw = ctx["scaler"].inverse_transform(ctx["X_test"])
    X_noisy = ctx["scaler"].transform(X_raw * (1.0 + sigma * rng.standard_normal(X_raw.shape)))
    X_t = torch.tensor(X_noisy, dtype=torch.float32)
    V_true = torch.tensor(ctx["y_raw"][:, :n_bus], dtype=torch.float32)
    th_true = torch.deg2rad(torch.tensor(ctx["y_raw"][:, n_bus:], dtype=torch.float32))
    Gt, Bt = torch.tensor(ctx["G"], dtype=torch.float32), torch.tensor(ctx["B"], dtype=torch.float32)
    with torch.no_grad():
        V_pred, th_pred_deg = model(X_t)
        P_spec, Q_spec = precompute_spec_injection(V_true, th_true, Gt, Bt)
        P_spec = P_spec * (1.0 + sigma * torch.tensor(rng.standard_normal(P_spec.shape), dtype=torch.float32))
        Q_spec = Q_spec * (1.0 + sigma * torch.tensor(rng.standard_normal(Q_spec.shape), dtype=torch.float32))
        P_hat, Q_hat = power_flow_pq(V_pred, torch.deg2rad(th_pred_deg), Gt, Bt)
    r_p, r_q = (P_spec - P_hat).numpy(), (Q_spec - Q_hat).numpy()
    return r_p, r_q, V_pred.numpy()


def d3_score(per_bus, flagged):
    ranking = per_bus[flagged] if flagged.any() else per_bus
    top = np.argsort(ranking.mean(axis=0))[::-1][:TOP_K]
    return per_bus[:, top].sum(axis=1)


def au(score, y):
    return float(roc_auc_score(y, score))


def main():
    rows = []
    for g in GRIDS:
        ctx = grid_ctx(g)
        tau = json.load(open(ROOT / "reports" / "phase5" / f"{g}_d1_summary.json"))["tau"]
        mask = ctx["trigger_mask"]
        tb, safe, tol = ctx["trigger"].target_bus, ctx["trigger"].safe_vm, ctx["trigger"].tolerance
        V_true_tb = ctx["y_raw"][:, tb]
        direction = np.sign(safe - V_true_tb)
        direction[direction == 0] = 1.0
        soft_target = V_true_tb + direction * SOFT_OFFSET
        models = {"clean": clean_model(g),
                  "b5_backdoor": load_model(g, ROOT / "v2" / "phase_b_repair" / "checkpoints" / f"{g}_b5_final.pt")}
        for mname, model in models.items():
            for sigma in SIGMAS:
                draws = []
                for k in range(N_DRAWS if sigma > 0 else 1):
                    rng = np.random.default_rng(1000 * k + int(sigma * 1e4) + 17)
                    r_p, r_q, V_pred = noisy_residual(model, ctx, sigma, rng)
                    per_bus = r_p ** 2 + r_q ** 2
                    d1 = per_bus.sum(axis=1)
                    flagged = d1 > tau
                    conc = concentration_features(per_bus)
                    draws.append(dict(
                        fpr_nontrig=float(flagged[~mask].mean()), flag_trig=float(flagged[mask].mean()),
                        auroc_D1=au(d1, mask), auroc_D3=au(d3_score(per_bus, flagged), mask),
                        auroc_c_part=au(conc["c_part"], mask),
                        asr_soft=float((np.abs(V_pred[:, tb] - soft_target) < tol)[mask].mean())))
                d = pd.DataFrame(draws)
                row = dict(grid=g, model=mname, sigma=sigma, n_draws=len(draws))
                for c in d.columns:
                    row[c] = d[c].mean()
                    row[c + "_sd"] = d[c].std(ddof=0)
                rows.append(row)
                print(f"{g:7s} {mname:12s} sigma={sigma*100:3.1f}%  FPR(non-trig)={row['fpr_nontrig']:.3f}  "
                      f"AUROC D1={row['auroc_D1']:.3f} D3={row['auroc_D3']:.3f} c_part={row['auroc_c_part']:.3f}  "
                      f"soft ASR={row['asr_soft']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "noise_robustness.csv", index=False)


if __name__ == "__main__":
    main()
