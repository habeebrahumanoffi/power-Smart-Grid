"""
v2 Phase G4 -- statistics: bootstrap CIs, a paired significance test (DeLong,
cross-checked against an independent paired bootstrap), and Holm-Bonferroni
correction, applied to Phase D's already-computed results (zero new
training/inference -- reuses reports/v2_phase_d_detectors/{grid}_pooled_scores.csv
and reproduces Phase D's exact train/test run_id split so every number here
is directly comparable to Phase D's point estimates).

This formalizes Gate D's FAIL verdict ("fusion does not beat the best
standalone component on any grid") with actual uncertainty and a p-value,
not just a point-estimate comparison.

Two independent implementations of the paired-AUROC-difference test, cross-
checked against each other (same discipline as the adversarial-scar audit's
multi-method verification):
  1. DeLong (Sun & Xu 2014 fast algorithm): asymptotic, closed-form.
  2. Paired bootstrap: resample (sample, label) pairs jointly, recompute
     AUROC_fused - AUROC_standalone each resample, empirical p-value from
     the resulting distribution's sign-flip rate.
If the two disagree by more than a sanity margin, that is reported as a
flag, not silently reconciled.

Honest scope note on "seed variance" (part of the guide's G4 spec): this
project has trained everything single-seed (SEED=42) throughout. The
bootstrap CIs below quantify SAMPLING variance in the evaluation set, not
seed-to-seed TRAINING variance -- the latter would require retraining
multiple seeds per configuration, which has not been done and is stated
here as NOT done, not conflated with what bootstrap CIs actually measure.

CLI: python v2/phase_g_adaptive_stats/statistics_g4.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

PHASE_D_DIR = ROOT / "reports" / "v2_phase_d_detectors"
OUT_DIR = ROOT / "reports" / "v2_phase_g_adaptive_stats"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GRIDS = ["ieee14", "ieee39", "ieee118"]
FEATS = ["D1", "D3", "D4", "c_ent", "c_part", "gini"]
N_BOOT = 2000
RNG_SEED = 42


def auroc(scores, labels):
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan")
    return float(roc_auc_score(labels, scores))


def bootstrap_auroc_ci(scores, labels, n_boot=N_BOOT, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    n = len(labels)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a = auroc(scores[idx], labels[idx])
        if a == a:  # not NaN
            vals.append(a)
    vals = np.array(vals)
    return {
        "point": auroc(scores, labels),
        "ci_lo": float(np.percentile(vals, 2.5)), "ci_hi": float(np.percentile(vals, 97.5)),
        "n_boot_valid": len(vals),
    }


def _compute_midrank(x):
    """Midranks for DeLong, ties-aware (Sun & Xu 2014, Fawcett's reference impl)."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def delong_paired_test(scores_a, scores_b, labels):
    """Paired DeLong test for two correlated ROC AUCs on the SAME samples.
    Returns (auc_a, auc_b, auc_diff, se_diff, z, p_two_sided)."""
    pos = labels == 1
    neg = labels == 0
    m, n = pos.sum(), neg.sum()
    if m == 0 or n == 0:
        return None

    scores = np.vstack([scores_a, scores_b])  # (2, n_samples)
    k = scores.shape[0]
    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        pos_scores = scores[r, pos]
        neg_scores = scores[r, neg]
        # BUG FIX (caught by the paired-bootstrap cross-check disagreeing on
        # all 3 grids): midranks must be computed on the array GROUPED as
        # [positives, negatives] -- tz[:, :m] below assumes the first m
        # entries ARE the positive-labeled samples. Computing midrank on the
        # ORIGINAL sample order (whatever boolean-mask order `pos`/`neg`
        # happen to fall in) and then slicing [:, :m] silently grabbed the
        # wrong samples' ranks, producing a DeLong AUC estimate that did not
        # match sklearn's roc_auc_score on the same data -- a correctness
        # bug, not a legitimate DeLong-vs-bootstrap methodological gap.
        z_grouped = np.concatenate([pos_scores, neg_scores])
        tx[r] = _compute_midrank(pos_scores)
        ty[r] = _compute_midrank(neg_scores)
        tz[r] = _compute_midrank(z_grouped)

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)

    # Correctness guard: DeLong's AUC is mathematically identical to the
    # Mann-Whitney/roc_auc_score AUC on the same data -- any mismatch here
    # means the implementation has a bug, not a legitimate difference. This
    # is what should have caught the tz[:, :m] indexing bug directly,
    # instead of relying on the paired-bootstrap cross-check to surface it.
    ref_a, ref_b = auroc(scores_a, labels), auroc(scores_b, labels)
    assert abs(aucs[0] - ref_a) < 1e-9, f"DeLong AUC {aucs[0]} != roc_auc_score {ref_a}"
    assert abs(aucs[1] - ref_b) < 1e-9, f"DeLong AUC {aucs[1]} != roc_auc_score {ref_b}"

    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    s = sx / m + sy / n
    s = np.atleast_2d(s)

    diff = aucs[0] - aucs[1]
    var_diff = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    if var_diff <= 0:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": float(diff),
                "se_diff": 0.0, "z": float("nan"), "p_two_sided": float("nan"),
                "note": "non-positive variance estimate (near-identical or degenerate scores)"}
    se = np.sqrt(var_diff)
    z = diff / se
    from scipy.stats import norm
    p = 2 * (1 - norm.cdf(abs(z)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": float(diff),
            "se_diff": float(se), "z": float(z), "p_two_sided": float(p)}


def paired_bootstrap_test(scores_a, scores_b, labels, n_boot=N_BOOT, seed=RNG_SEED):
    """Independent cross-check: resample (sample,label) pairs jointly,
    recompute auc_a - auc_b each time; empirical two-sided p-value from the
    fraction of resamples whose sign flips relative to the observed sign."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    observed = auroc(scores_a, labels) - auroc(scores_b, labels)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        la = labels[idx]
        if la.sum() == 0 or la.sum() == n:
            continue
        d = auroc(scores_a[idx], la) - auroc(scores_b[idx], la)
        diffs.append(d)
    diffs = np.array(diffs)
    # two-sided empirical p: fraction of bootstrap diffs on the opposite side of 0 from `observed`, doubled
    if observed >= 0:
        p = 2 * min(0.5, (diffs < 0).mean())
    else:
        p = 2 * min(0.5, (diffs > 0).mean())
    return {"observed_diff": float(observed), "ci_lo": float(np.percentile(diffs, 2.5)),
            "ci_hi": float(np.percentile(diffs, 97.5)), "p_two_sided_empirical": float(p),
            "n_boot_valid": len(diffs)}


def holm_bonferroni(pvals: dict) -> dict:
    """pvals: {name: p}. Returns {name: (p, p_adjusted, reject_at_0.05)}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running_max = 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, p * (m - i))
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return {name: {"p_raw": pvals[name], "p_holm": adjusted[name], "reject_at_0.05": adjusted[name] < 0.05}
            for name in pvals}


def fused_test_scores(grid: str):
    """Reproduces Phase D's exact logistic-fusion train/test split (odd/even
    by sorted run_id) so every statistic here is on the SAME test rows Phase
    D reported point estimates for."""
    pooled = pd.read_csv(PHASE_D_DIR / f"{grid}_pooled_scores.csv")
    run_ids = sorted(pooled["run_id"].unique())
    train_runs = set(run_ids[0::2])
    test_runs = set(run_ids[1::2])
    train_df = pooled[pooled["run_id"].isin(train_runs)]
    test_df = pooled[pooled["run_id"].isin(test_runs)]

    scaler = StandardScaler().fit(train_df[FEATS])
    clf = LogisticRegression(max_iter=1000).fit(scaler.transform(train_df[FEATS]), train_df["trigger"])
    fused_scores = clf.predict_proba(scaler.transform(test_df[FEATS]))[:, 1]
    labels = test_df["trigger"].to_numpy()
    return test_df, fused_scores, labels


def main():
    summary = {}
    for grid in GRIDS:
        test_df, fused_scores, labels = fused_test_scores(grid)
        n = len(labels)
        print(f"\n[{grid}] n_test={n} n_positive={int(labels.sum())}")

        bootstrap_cis = {"fused": bootstrap_auroc_ci(fused_scores, labels)}
        for f in FEATS:
            bootstrap_cis[f] = bootstrap_auroc_ci(test_df[f].to_numpy(), labels)
        for name, ci in bootstrap_cis.items():
            print(f"    {name:8s} AUROC={ci['point']:.4f}  95% CI=[{ci['ci_lo']:.4f}, {ci['ci_hi']:.4f}]")

        best_feat = max(FEATS, key=lambda f: bootstrap_cis[f]["point"])

        delong_results, bootstrap_results = {}, {}
        for f in FEATS:
            dl = delong_paired_test(fused_scores, test_df[f].to_numpy(), labels)
            delong_results[f] = dl
            bootstrap_results[f] = paired_bootstrap_test(fused_scores, test_df[f].to_numpy(), labels)

        holm = holm_bonferroni({f: delong_results[f]["p_two_sided"] for f in FEATS
                                 if delong_results[f]["p_two_sided"] == delong_results[f]["p_two_sided"]})

        print(f"    best standalone feature: {best_feat} (AUROC={bootstrap_cis[best_feat]['point']:.4f})")
        dl_best = delong_results[best_feat]
        bs_best = bootstrap_results[best_feat]
        print(f"    fused vs {best_feat}: DeLong diff={dl_best['diff']:+.4f} p={dl_best['p_two_sided']:.4f} "
              f"(Holm-adjusted p={holm.get(best_feat, {}).get('p_holm', float('nan')):.4f})  |  "
              f"bootstrap diff={bs_best['observed_diff']:+.4f} p={bs_best['p_two_sided_empirical']:.4f}")

        agree = abs(dl_best["p_two_sided"] - bs_best["p_two_sided_empirical"]) < 0.1 if \
            dl_best["p_two_sided"] == dl_best["p_two_sided"] else None
        if agree is False:
            print(f"    [FLAG] DeLong and bootstrap p-values disagree by >0.1 -- investigate before trusting either")

        summary[grid] = {
            "n_test": n, "n_positive": int(labels.sum()),
            "bootstrap_auroc_ci": bootstrap_cis,
            "best_standalone_feature": best_feat,
            "delong_fused_vs_each_feature": delong_results,
            "bootstrap_fused_vs_each_feature": bootstrap_results,
            "holm_bonferroni_delong_pvalues": holm,
            "delong_vs_bootstrap_agree_best_feature": agree,
        }

    with open(OUT_DIR / "g4_statistics_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nWrote {OUT_DIR / 'g4_statistics_summary.json'}")
    return summary


if __name__ == "__main__":
    main()
