"""
v2 Step 0.3 -- corrected concentration features (c_ent, c_part, gini), all
in [0, 1] and bus-count independent.

Bug this fixes: `experiments/physbdd_v15/v15_features.py:participation_ratio_per_sample`
and `experiments/stage3_detector_candidate/run_candidate_eval.py:participation_ratio_per_sample`
both implement the external v2 guide's own formula, `n * ||r||_2^2 / ||r||_1^2`,
literally. That formula ranges [1, n_bus], not [0, 1] as both the guide and
this project's docstrings claimed -- confirmed numerically here for n_bus in
{14, 39, 118}: a fully-concentrated one-hot vector gives exactly n_bus, not 1.
Per-grid AUROC from the existing v1.5/Stage-3 results is unaffected (it's a
monotone rescaling within each grid), but the raw feature is NOT comparable
across grids, which objective 11 (dilution curve) requires.

This file does not modify v15_features.py or run_candidate_eval.py -- both
keep their original (uncorrected, but AUROC-equivalent) c_part. This is the
corrected version for any new cross-grid comparison (v2 Step 6 onward).
"""
import numpy as np
import torch


def per_sample_residual(model, X, V_true, theta_true_deg, G, B, device="cpu"):
    """v2 Phase A5 -- one implementation, one source of truth for per-sample
    physics residuals (r_p, r_q), used going forward by every v2 detector and
    every model in a population, instead of each caller re-deriving the same
    power-flow math (as attacks/attack_pipeline.py, experiments/phase_b_core/
    run_late_attack.py, v2/phase_b_repair/run_phase_b_repair.py and
    run_b5_soft_target.py all currently do, independently but identically).

    This does NOT replace or edit any of those existing call sites -- each
    already computes its own r_p/r_q inline via pinn/physics_loss.py and
    passes them straight into pinn/evaluate.py:full_report, which is correct
    and unmodified. This wrapper exists for NEW v2 code (Phase D onward, or
    any future model-population scoring) so it has one function to call
    instead of re-deriving the same five lines every time.

    Args:
        model: a GridTwinPINN instance (already loaded with the checkpoint
            whose residual is being computed).
        X: (n_samples, n_in) ndarray or tensor, scaled input (same convention
            as every existing caller: X_test from data/processed/{grid}/splits/pinn.npz).
        V_true, theta_true_deg: (n_samples, n_bus) ndarray or tensor, RAW
            (unscaled) ground truth, matching y_test_raw's convention.
        G, B: (n_bus, n_bus) admittance matrices (raw ndarray or tensor).
    Returns:
        (r_p, r_q): (n_samples, n_bus) ndarrays, P/Q residuals per bus per sample.
    """
    from pinn.physics_loss import power_flow_pq, precompute_spec_injection

    def _t(x, dtype=torch.float32):
        return x if torch.is_tensor(x) else torch.tensor(x, dtype=dtype, device=device)

    X_t = _t(X)
    V_true_t = _t(V_true)
    theta_true_rad = torch.deg2rad(_t(theta_true_deg))
    Gt, Bt = _t(G), _t(B)

    model.eval()
    with torch.no_grad():
        V_pred, theta_pred_deg = model(X_t)
        theta_pred_rad = torch.deg2rad(theta_pred_deg)
        P_spec, Q_spec = precompute_spec_injection(V_true_t, theta_true_rad, Gt, Bt)
        P_hat, Q_hat = power_flow_pq(V_pred, theta_pred_rad, Gt, Bt)
        r_p = (P_spec - P_hat).cpu().numpy()
        r_q = (Q_spec - Q_hat).cpu().numpy()
    return r_p, r_q


def concentration_features(per_bus: np.ndarray) -> dict:
    """per_bus: (n_samples, n_bus) non-negative residual-magnitude vector.
    Returns c_ent, c_part, gini, all in [0, 1], independent of n_bus."""
    r = np.abs(per_bus) + 1e-12
    n = r.shape[1]
    l1 = r.sum(axis=1)

    p = r / l1[:, None]
    c_ent = 1.0 + (p * np.log(p)).sum(axis=1) / np.log(n)

    l2sq = (r ** 2).sum(axis=1)
    c_part_raw = n * l2sq / (l1 ** 2)          # guide's literal formula: range [1, n]
    c_part = (c_part_raw - 1.0) / (n - 1)      # rescaled to [0, 1], n_bus-independent

    srt = np.sort(r, axis=1)
    idx = np.arange(1, n + 1)
    gini_raw = 2.0 * (idx[None, :] * srt).sum(axis=1) / (n * srt.sum(axis=1)) - (n + 1) / n
    gini = gini_raw * n / (n - 1)              # repo's v1 Gini caps at (n-1)/n; rescale to [0, 1]

    return dict(c_ent=c_ent, c_part=c_part, gini=np.clip(gini, 0.0, 1.0))


if __name__ == "__main__":
    # Self-check: a fully concentrated one-hot vector must give c_part=1.0,
    # c_ent and gini must also hit their max, for every n_bus this project uses.
    for n_bus in (14, 39, 118):
        onehot = np.zeros((1, n_bus))
        onehot[0, 0] = 1.0
        out = concentration_features(onehot)
        assert abs(out["c_part"][0] - 1.0) < 1e-9, (n_bus, out["c_part"])
        assert abs(out["gini"][0] - 1.0) < 1e-6, (n_bus, out["gini"])
        uniform = np.ones((1, n_bus))
        out_u = concentration_features(uniform)
        assert abs(out_u["c_part"][0] - 0.0) < 1e-9, (n_bus, out_u["c_part"])
        assert abs(out_u["gini"][0] - 0.0) < 1e-6, (n_bus, out_u["gini"])
    print("v2/common/residuals.py: concentration_features self-check passed "
          "for n_bus in {14, 39, 118} -- c_part and gini both land in [0, 1] "
          "at both extremes (one-hot, uniform).")
