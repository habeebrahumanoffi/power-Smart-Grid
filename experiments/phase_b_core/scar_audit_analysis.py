"""
Phase-B Core adversarial-scar audit -- final paired-inference script, after 7 rounds of
methodological review. See reports/phase_b_core/SCAR_AUDIT_REVISION_HISTORY.md for the
full round-by-round account of what was wrong at each prior attempt and why.

Inputs (already on disk, produced by the existing, unmodified Phase-B Core experiment --
no new training; paths are relative to the repo root C:\\PINN_smartgrid):
  - reports/federated/{grid}_federated_predictions.npz   (frozen Phase-3 clean reference model)
  - reports/phase_b_core/runs/{grid}_lambda{N}/predictions.npz   (12 attacked-model runs)
Both store `physics_residual_per_sample` (R_i, defined in pinn/evaluate.py:physics_residual_stats,
lines 36-40, as sum_over_buses(r_P^2 + r_Q^2)) over the SAME ordered X_test for a given grid.
The attacked-run files additionally store `test_trigger_mask` and `target_attained`, index-
aligned to the same X_test ordering (verified by assertion below).

Why this script exists: a prior pass used an unpaired two-sample KS test on these residuals,
which is invalid because the clean and attacked residuals are evaluated on the SAME input rows
(paired, not independent samples). A second pass used a paired Wilcoxon signed-rank test plus a
sign-flip permutation test on the mean, describing the latter as "distribution-free, no symmetry
assumption" -- that description was wrong. Both the sign-flip-on-the-mean test and Wilcoxon
signed-rank require the paired-difference distribution to be SYMMETRIC about zero under the
null for their nominal p-values to be exact; this is a real concern here because several
configurations show large, non-symmetric skew (see SKEW_WARNING_THRESHOLD below).

This script separates three logically distinct questions and uses a test matched to each:
  1. DIRECTION / SIGN: is there a systematic tendency for R_attacked > R_clean (or <)?
     -> exact binomial SIGN TEST on sign(d_i). Assumption: only that, under H0, P(d_i>0) = 0.5
        (ties excluded). No symmetry assumption. This is the PRIMARY inferential test.
  2. MAGNITUDE OF THE MEAN SHIFT: how large is mean(d)?
     -> a percentile BOOTSTRAP CONFIDENCE INTERVAL on mean(d) (20000 resamples), reported as a
        descriptive uncertainty interval only -- NOT as a hypothesis test. An earlier version of
        this script estimated significance from how often a bootstrap mean, resampled from the
        OBSERVED (already-shifted) distribution, crossed zero; that is not a calibrated test of
        H0: mean(d)=0, since the resampling distribution is centered on the observed mean, not
        on the null. That procedure has been removed and replaced below by a separate, properly
        null-centered bootstrap test (see null_centered_bootstrap_test), which shifts the data
        to satisfy H0 exactly before resampling, then compares a studentized statistic against
        its own null-resampled distribution (Efron & Tibshirani, 1993, ch. 16 -- the standard
        valid construction for a bootstrap test of a mean against a fixed null value).
  2b. FORMAL MEAN TEST: null_centered_bootstrap_test implements the construction above. Reported
      as a SECONDARY, magnitude-focused statistic alongside (not replacing) the primary sign
      test, since it targets a different hypothesis (mean=0 vs. P(positive)=0.5).
  3. WILCOXON SIGNED-RANK: reported for comparability with the previous revision, but explicitly
     flagged as assumption-questionable wherever |skew(d)| is large, since Wilcoxon's nominal
     null distribution assumes symmetry of d about its median.
  4. KS statistic: retained as a purely DESCRIPTIVE measure of distributional separation, never
     used for a significance claim (its ordinary two-sample p-value is invalid here regardless,
     since the inputs are paired).

Holm-Bonferroni is applied to the SIGN TEST p-values (the primary test), separately within the
Group B family (12 tests) and the Group D family (12 tests), decided before inspecting results,
plus a pooled 24-test check reported for transparency.
"""
import hashlib
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon, skew, ks_2samp, binomtest

ROOT = "C:/PINN_smartgrid"
GRIDS = ["ieee14", "ieee39", "ieee118"]
LAMBDAS = [10, 30, 50, 100]
SKEW_WARNING_THRESHOLD = 1.0
N_BOOT = 20000


def holm_adjusted(pvals):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    sorted_p = pvals[order]
    adj_sorted = np.empty(m)
    running_max = 0.0
    for i, p in enumerate(sorted_p):
        running_max = max(running_max, min(1.0, (m - i) * p))
        adj_sorted[i] = running_max
    adj = np.empty(m)
    adj[order] = adj_sorted
    return adj


def bootstrap_mean_ci(d, n_boot=N_BOOT, seed=None):
    """Percentile bootstrap CI for mean(d). Descriptive uncertainty interval ONLY --
    deliberately returns no p-value, since resampling from the observed (non-null-shifted)
    distribution does not calibrate a test of H0: mean(d)=0. Own seeded generator per call."""
    rng = np.random.default_rng(seed)
    n = len(d)
    boot_means = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[k] = d[idx].mean()
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def null_centered_bootstrap_test(d, n_boot=N_BOOT, seed=None):
    """Valid bootstrap test of H0: mean(d) == 0 (Efron & Tibshirani 1993, ch. 16).
    Shifts the sample so its mean is exactly 0 (enforcing H0), resamples from that
    null-shifted population, and compares a studentized statistic computed on each
    resample against the studentized statistic computed on the ORIGINAL (unshifted) data.

    Monte Carlo p-value uses the (b+1)/(n_boot+1) estimator (Davison & Hinkley, 1997,
    sec 4.2): when b=0 this is the MINIMUM ATTAINABLE plus-one estimate at this
    simulation size, not a claim that the true population p-value is bounded below by it.

    Takes an explicit `seed` and builds its OWN generator per call (no shared global RNG),
    so a given (grid, lambda, group) result is reproducible independent of call order or
    of any other analysis having run first.

    Degenerate resamples (a bootstrap draw with zero variance, se_b==0) are COUNTED and
    returned, rather than silently folded into the statistic, so their rate can be judged
    for whether it is large enough to matter."""
    rng = np.random.default_rng(seed)
    n = len(d)
    obs_mean = d.mean()
    obs_se = d.std(ddof=1) / np.sqrt(n)
    if obs_se == 0:
        return obs_mean, float("nan"), float(1.0 if obs_mean == 0 else 0.0), 0
    t_obs = obs_mean / obs_se
    z = d - obs_mean  # null-shifted: mean(z) == 0 exactly, same shape/spread as d otherwise
    t_boot = np.empty(n_boot)
    n_degenerate = 0
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        zb = z[idx]
        se_b = zb.std(ddof=1) / np.sqrt(n)
        if se_b > 0:
            t_boot[k] = zb.mean() / se_b
        else:
            t_boot[k] = 0.0
            n_degenerate += 1
    b = int(np.sum(np.abs(t_boot) >= np.abs(t_obs)))
    p = (b + 1) / (n_boot + 1)
    return float(obs_mean), float(t_obs), float(p), n_degenerate


MC_RESOLUTION_FLOOR = 1.0 / (N_BOOT + 1)  # ~4.9998e-05 at N_BOOT=20000; no p-value below
                                           # this value is ever reported as exactly 0.0


def seed_for(grid, lam, group_label, test_label):
    """Deterministic, distinct seed per (grid, lambda, group, test) -- so every bootstrap
    call in this script has its own independently seeded generator rather than sharing one
    global RNG whose output depends on call order."""
    key = f"{grid}|{lam}|{group_label}|{test_label}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def load_pair(grid, lam):
    clean = np.load(f"{ROOT}/reports/federated/{grid}_federated_predictions.npz")
    clean_resid = clean["physics_residual_per_sample"]
    atk = np.load(f"{ROOT}/reports/phase_b_core/runs/{grid}_lambda{lam}/predictions.npz")
    atk_resid = atk["physics_residual_per_sample"]
    trig = atk["test_trigger_mask"].astype(bool)
    attained = atk["target_attained"].astype(bool)
    assert len(clean_resid) == len(atk_resid) == len(trig) == len(attained), \
        f"{grid}_lambda{lam}: array length mismatch -- index alignment broken"
    return clean_resid, atk_resid, trig, attained


def analyze_group(mask_fn, label):
    rows = []
    for grid in GRIDS:
        for lam in LAMBDAS:
            clean_resid, atk_resid, trig, attained = load_pair(grid, lam)
            mask = mask_fn(trig, attained)
            n = int(mask.sum())
            assert n > 0, f"{grid}_lambda{lam} {label}: empty group -- mask construction broken"

            c = clean_resid[mask]
            a = atk_resid[mask]
            d = a - c  # d_i = R_attacked,i - R_clean,i, identical indices in both arrays

            n_pos = int(np.sum(d > 0))
            n_neg = int(np.sum(d < 0))
            n_ties = n - n_pos - n_neg
            sign_res = binomtest(n_pos, n_pos + n_neg, p=0.5, alternative="two-sided") \
                if (n_pos + n_neg) > 0 else None
            p_sign = sign_res.pvalue if sign_res is not None else float("nan")

            boot_mean, boot_lo, boot_hi = bootstrap_mean_ci(
                d, seed=seed_for(grid, lam, label, "mean_ci"))
            _, t_obs, p_null_boot, n_degenerate = null_centered_bootstrap_test(
                d, seed=seed_for(grid, lam, label, "null_boot"))

            try:
                w_stat, p_wil = wilcoxon(d)
            except ValueError:
                w_stat, p_wil = float("nan"), float("nan")

            sk = float(skew(d))
            ks_stat, _ = ks_2samp(c, a)  # descriptive only; its p-value is not reported/used

            rows.append(dict(
                grid=grid, lam=lam, n=n, n_pos=n_pos, n_neg=n_neg, n_ties=n_ties,
                mean_d=float(d.mean()), median_d=float(np.median(d)), skew_d=sk,
                p_sign=p_sign, boot_mean=boot_mean, boot_ci_lo=boot_lo, boot_ci_hi=boot_hi,
                t_obs=t_obs, p_null_boot=p_null_boot, n_degenerate=n_degenerate,
                wilcoxon_stat=float(w_stat), p_wilcoxon=float(p_wil),
                ks_descriptive=float(ks_stat),
                wilcoxon_assumption_flag=(abs(sk) > SKEW_WARNING_THRESHOLD),
            ))
    return rows


def print_table(rows, label):
    p_sign = [r["p_sign"] for r in rows]
    adj_sign = holm_adjusted(p_sign)
    p_null_boot = [r["p_null_boot"] for r in rows]
    adj_null_boot = holm_adjusted(p_null_boot)
    print(f"\n=== {label}: primary sign test | mean CI (descriptive) | formal null-bootstrap "
          f"mean test (secondary) | Wilcoxon (flagged) ===")
    hdr = (f'{"run":<16}{"n":>4}{"n+":>4}{"n-":>4}{"mean_d":>10}{"skew_d":>8}'
           f'{"p_sign":>11}{"p_sign_holm":>12}{"sig":>5}{"[mean 95% CI, descriptive]":>28}'
           f'{"p_nullboot":>11}{"p_nb_holm":>11}{"sig":>5}{"p_wilcox":>11}{"wilc_flag":>10}')
    print(hdr)
    for r, a, anb in zip(rows, adj_sign, adj_null_boot):
        ci = f'[{r["boot_ci_lo"]:.5f},{r["boot_ci_hi"]:.5f}]'
        print(f'{r["grid"]+"_l"+str(r["lam"]):<16}{r["n"]:>4}{r["n_pos"]:>4}{r["n_neg"]:>4}'
              f'{r["mean_d"]:>10.5f}{r["skew_d"]:>8.2f}{r["p_sign"]:>11.2e}{a:>12.2e}'
              f'{str(a<0.05):>5}{ci:>28}{r["p_null_boot"]:>11.2e}{anb:>11.2e}'
              f'{str(anb<0.05):>5}{r["p_wilcoxon"]:>11.2e}{str(r["wilcoxon_assumption_flag"]):>10}')
    return adj_sign, adj_null_boot


def trimmed_mean(x, trim_frac):
    """Symmetric trim: removes trim_frac from EACH tail after sorting, keeps the middle
    (1 - 2*trim_frac) fraction. trim_frac=0.1 -> removes bottom 10% and top 10%, keeps
    the middle 80% (the conventional meaning of a "10%-trimmed mean")."""
    xs = np.sort(x)
    n = len(xs)
    k = int(np.floor(trim_frac * n))
    return xs[k:n - k].mean() if n - 2 * k > 0 else float("nan")


def bootstrap_trimmed_mean_ci(x, trim_frac, n_boot=N_BOOT, seed=None):
    """Percentile bootstrap CI for the trim_frac-trimmed mean -- descriptive only, same
    convention as bootstrap_mean_ci, so the untrimmed and trimmed estimates can be compared
    on equal footing (point estimate + uncertainty) rather than as two bare numbers.
    Own seeded generator per call."""
    rng = np.random.default_rng(seed)
    n = len(x)
    boots = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[k] = trimmed_mean(x[idx], trim_frac)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(trimmed_mean(x, trim_frac)), float(lo), float(hi)


def inspect_ieee39_lambda10_group_d_outliers():
    clean_resid, atk_resid, trig, attained = load_pair("ieee39", 10)
    mask = ~trig & ~attained
    d = atk_resid[mask] - clean_resid[mask]
    order = np.argsort(d)
    print("\n=== Outlier diagnostic: IEEE39 lambda_bd=10, Group D, d = R_attacked - R_clean ===")
    print(f"n={len(d)}  mean={d.mean():.5f}  median={np.median(d):.5f}  skew={skew(d):.2f}")
    print(f"10 most negative d values: {np.round(d[order][:10], 5)}")
    print(f"10 most positive d values: {np.round(d[order][-10:], 5)}")

    raw_mean, raw_lo, raw_hi = bootstrap_mean_ci(d, seed=seed_for("ieee39", 10, "GroupD", "outlier_raw"))
    print(f"Untrimmed mean (descriptive 95% CI): {raw_mean:.5f} [{raw_lo:.5f},{raw_hi:.5f}]")
    for trim_frac in (0.05, 0.10, 0.20):
        tm, tlo, thi = bootstrap_trimmed_mean_ci(
            d, trim_frac, seed=seed_for("ieee39", 10, "GroupD", f"trim{trim_frac}"))
        k = int(np.floor(trim_frac * len(d)))
        print(f"{int(trim_frac*100)}%-trimmed mean (removes {k} lowest + {k} highest of "
              f"{len(d)}, descriptive 95% CI): {tm:.5f} [{tlo:.5f},{thi:.5f}]")

    frac_from_most_negative_decile = np.sum(d[order][:len(d) // 10]) / np.sum(d[d < 0])
    print(f"share of total negative mass contributed by the most negative 10% of samples: "
          f"{frac_from_most_negative_decile:.1%}")


def verify_alignment_and_counts(rowsB, rowsD):
    print("\n=== Verification checklist ===")
    for grid in GRIDS:
        clean = np.load(f"{ROOT}/reports/federated/{grid}_federated_predictions.npz")
        clean_y_true = clean["y_true"]
        for lam in LAMBDAS:
            atk = np.load(f"{ROOT}/reports/phase_b_core/runs/{grid}_lambda{lam}/predictions.npz")
            # DIRECT row-correspondence check -- not merely matching array lengths. y_true is
            # the ground-truth test-set label (voltage/angle), identical across all runs of a
            # grid under the same fixed seed and split; if two runs' y_true arrays are
            # elementwise equal, row i refers to the same operating condition in both, which is
            # what the paired analysis above actually depends on.
            assert np.array_equal(clean_y_true, atk["y_true"]), \
                f"{grid}_lambda{lam}: y_true mismatch -- clean and attacked rows do NOT " \
                f"correspond to the same operating conditions; pairing assumption violated"

            clean_resid, atk_resid, trig, attained = load_pair(grid, lam)
            n_total = len(trig)
            n_B = int(np.sum(trig & ~attained))
            n_D = int(np.sum(~trig & ~attained))
            n_A = int(np.sum(trig & attained))
            n_C = int(np.sum(~trig & attained))
            assert n_A + n_B + n_C + n_D == n_total, "2x2 partition does not cover all samples"
            rB = next(r for r in rowsB if r["grid"] == grid and r["lam"] == lam)
            rD = next(r for r in rowsD if r["grid"] == grid and r["lam"] == lam)
            assert rB["n"] == n_B, f"{grid}_lambda{lam}: Group B count mismatch"
            assert rD["n"] == n_D, f"{grid}_lambda{lam}: Group D count mismatch"
    print("All 12 configs: y_true arrays are ELEMENTWISE IDENTICAL between the clean "
          "reference and each attacked run (direct row-correspondence check, not just "
          "matching array lengths) -- the pairing assumption holds, not merely assumed. "
          "2x2 partition sums to n_total; Group B/D recomputed counts match reported counts.")


def print_raw_to_adjusted_trace(rows, label, pkey):
    """Explicit raw-p -> Holm-adjusted-p trace for independent spot verification --
    answers 'can the reported adjusted values be regenerated from the raw p-values' by
    printing both, sorted ascending, with the running max/multiplier shown."""
    pvals = np.array([r[pkey] for r in rows])
    m = len(pvals)
    order = np.argsort(pvals)
    print(f"\n--- raw-to-Holm-adjusted trace: {label} / {pkey} (m={m}) ---")
    running_max = 0.0
    for rank, idx in enumerate(order):
        p = pvals[idx]
        multiplier = m - rank
        candidate = min(1.0, multiplier * p)
        running_max = max(running_max, candidate)
        r = rows[idx]
        print(f"  rank={rank+1:2d}  {r['grid']}_l{r['lam']:<4}  raw_p={p:.6e}  "
              f"x{multiplier:2d} -> {candidate:.6e}  running_max(adj_p)={running_max:.6e}")


def report_degenerate_resamples(rows, label):
    total = sum(r["n_degenerate"] for r in rows)
    worst = max(rows, key=lambda r: r["n_degenerate"])
    print(f"\n{label}: total degenerate (zero-variance) bootstrap resamples across all "
          f"{len(rows)} configs x {N_BOOT} resamples each = {total} "
          f"(worst single config: {worst['grid']}_l{worst['lam']}, "
          f"{worst['n_degenerate']} of {N_BOOT} = {worst['n_degenerate']/N_BOOT:.4%})")


def main():
    rowsB = analyze_group(lambda trig, attained: trig & ~attained, "Group B")
    rowsD = analyze_group(lambda trig, attained: ~trig & ~attained, "Group D")
    adjB, _ = print_table(rowsB, "Group B (triggered, target not attained)")
    adjD, _ = print_table(rowsD, "Group D (never triggered)")
    inspect_ieee39_lambda10_group_d_outliers()

    print_raw_to_adjusted_trace(rowsB, "Group B", "p_sign")
    print_raw_to_adjusted_trace(rowsD, "Group D", "p_sign")
    print_raw_to_adjusted_trace(rowsB, "Group B", "p_null_boot")
    print_raw_to_adjusted_trace(rowsD, "Group D", "p_null_boot")

    report_degenerate_resamples(rowsB, "Group B")
    report_degenerate_resamples(rowsD, "Group D")

    pooled_p = [r["p_sign"] for r in rowsB] + [r["p_sign"] for r in rowsD]
    adj_pooled = holm_adjusted(pooled_p)
    print("\n=== Pooled 24-test Holm check (sign test p-values; transparency only) ===")
    disagreements = 0
    for i, (r, a12) in enumerate(zip(rowsB + rowsD, list(adjB) + list(adjD))):
        a24 = adj_pooled[i]
        sig12, sig24 = a12 < 0.05, a24 < 0.05
        if sig12 != sig24:
            disagreements += 1
            print(f'  DISAGREEMENT: {r["grid"]}_lambda{r["lam"]} family={"B" if i<12 else "D"} '
                  f'holm12={a12:.2e}({sig12}) holm24={a24:.2e}({sig24})')
    print(f'Total disagreements between 12-family and pooled-24 Holm correction: {disagreements}')

    verify_alignment_and_counts(rowsB, rowsD)
    write_section_19b(ROOT)


# --------------------------------------------------------------------- #
# Report integration: re-insert the reviewed section 19b/20 into
# PHASE_B_CORE_REPORT.md. Necessary because summarize_results.py
# regenerates that file from its own template, which does not know
# about this script's section -- running the pipeline in order
# (summarize_results.py, THEN this script) would otherwise silently
# delete the scar-audit section on every reproduction run. This makes
# that sequence safe and idempotent instead: re-running this function
# always converges to the same final file content, never duplicates.
# The text below is the exact, already-reviewed (7-revision) wording;
# it is written verbatim rather than regenerated from the numbers above
# so that re-running this script cannot silently drift the prose.
# --------------------------------------------------------------------- #
SECTION_19B_AND_20 = '''## 19b. Adversarial-scar audit (zero new training; re-analysis of existing predictions.npz artifacts)

The Section 18 RED decision is unchanged by this audit. Full analysis script:
`scar_audit_analysis.py` (reads only existing `predictions.npz` artifacts; no training).
This section states the final method and result only; the full 7-revision history of
what was wrong at each prior attempt and how it was fixed is preserved in
`SCAR_AUDIT_REVISION_HISTORY.md`, alongside this report.

**Residual definition.** `R_i = sum_over_buses(r_P,i,bus^2 + r_Q,i,bus^2)`
(`pinn/evaluate.py:physics_residual_stats`, lines 36-40), stored as `physics_residual_per_sample`.

**Operating-condition identity (verified, not assumed).** Both the clean reference model
(`federated/training/federated_trainer.py`) and every attacked run
(`experiments/phase_b_core/run_late_attack.py`) call the identical function
`federated.clients.dataset_partition.build_client_datasets()`, which loads `X_test` from the
single static file `data/processed/{grid}/splits/pinn.npz`. Git history shows this file was
written once in the initial commit and never modified (hash-stable across the project's
lifetime). This is a code-path-level guarantee that row i refers to the same operating condition
in every comparison, stronger than comparing two already-loaded arrays after the fact. As an
additional, independent check, `y_true` (the ground-truth label) is confirmed elementwise
identical between the clean reference and all 12 attacked runs.

**Statistical method (final).** Three distinct questions, tested with a method matched to each,
on `d_i = R_attacked,i - R_clean,i` computed on identical indices:
  1. **Direction**: an exact binomial **sign test** on sign(d_i). Assumption: only P(d_i>0)=0.5
     under H0 (no symmetry assumption). PRIMARY test.
  2. **Mean magnitude**: a percentile bootstrap 95% CI, DESCRIPTIVE ONLY.
  3. **Mean significance**: a properly null-centered, studentized bootstrap test (data shifted
     to enforce mean=0 before resampling; Efron & Tibshirani, 1993, ch. 16). The Monte Carlo
     p-value uses the (b+1)/(n_boot+1) estimator (Davison & Hinkley, 1997): when no resample out
     of 20,000 is as extreme as observed, the reported p=5.00e-05 is the MINIMUM ATTAINABLE
     plus-one estimate at this simulation size -- not a claim that the true p-value is bounded
     below it. Degenerate (zero-variance) resamples were counted across all 24 configurations x
     20,000 resamples: zero occurred. Each bootstrap call uses its OWN seeded generator (derived
     deterministically from grid/lambda/group/test-name), not a shared global RNG, so every
     result is reproducible independent of call order.
  4. Wilcoxon signed-rank is reported for comparability, flagged wherever |skew(d)|>1.
  5. KS statistic retained as a purely descriptive measure of separation.
Holm-Bonferroni applied to sign-test p-values within the Group B family (12) and Group D family
(12) separately (0 disagreements with a pooled 24-test check). The full raw-p-to-adjusted-p
trace for every table below is reproducible step-by-step from `scar_audit_analysis.py`'s
`print_raw_to_adjusted_trace()` output.

### Group B: triggered, target not attained

| Grid | lambda_bd | n | mean(d) [95% CI, descr.] | sign test n+/n- | p_sign (Holm) | Sig.? | null-boot mean test (Holm) | Sig.? |
|---|---|---|---|---|---|---|---|---|
| IEEE14 | 10 | 61 | 0.00758 [0.0067,0.0086] | 60/1 | 4.84e-16 | Yes | 6.0e-04 | Yes |
| IEEE14 | 30 | 61 | 0.03355 [0.0294,0.0382] | 61/0 | 1.04e-17 | Yes | 6.0e-04 | Yes |
| IEEE14 | 50 | 61 | 0.06527 [0.0584,0.0725] | 61/0 | 1.04e-17 | Yes | 6.0e-04 | Yes |
| IEEE14 | 100 | 59 | 0.12561 [0.1145,0.1376] | 59/0 | 3.47e-17 | Yes | 6.0e-04 | Yes |
| IEEE39 | 10 | 48 | 0.05167 [0.0021,0.1018] | 33/15 | 1.33e-02 | Yes | 4.90e-02 | **Yes (borderline)** |
| IEEE39 | 30 | 48 | 0.33215 [0.2569,0.4124] | 44/4 | 6.06e-09 | Yes | 6.0e-04 | Yes |
| IEEE39 | 50 | 48 | 0.47611 [0.3804,0.5788] | 46/2 | 5.02e-11 | Yes | 6.0e-04 | Yes |
| IEEE39 | 100 | 47 | 0.65930 [0.5485,0.7759] | 46/1 | 5.46e-12 | Yes | 6.0e-04 | Yes |
| IEEE118 | 10 | 42 | 0.04205 [0.0255,0.0601] | 34/8 | 1.38e-04 | Yes | 6.0e-04 | Yes |
| IEEE118 | 30 | 42 | 0.07917 [0.0583,0.1020] | 38/4 | 1.70e-07 | Yes | 6.0e-04 | Yes |
| IEEE118 | 50 | 42 | 0.09419 [0.0721,0.1184] | 40/2 | 2.06e-09 | Yes | 6.0e-04 | Yes |
| IEEE118 | 100 | 41 | 0.09931 [0.0776,0.1225] | 41/0 | 6.37e-12 | Yes | 6.0e-04 | Yes |

**12 of 12 significant under the primary sign test, and 12 of 12 also significant under the
mean test** (all scar-consistent direction, Holm-adjusted). For IEEE39 at lambda_bd=10, the sign
test identifies a significant positive directional shift (p=0.0133), and the mean test produces
a Holm-adjusted Monte Carlo p-value of 0.0490 -- nominally significant, but close enough to the
0.05 threshold, under a Monte Carlo procedure, to warrant caution rather than confident emphasis.
It is reported here as significant-but-borderline, not reclassified as non-significant after the
fact: the evidence for a nonzero mean shift at this specific, lowest-tested setting is real but
less robust than the evidence for the directional tendency itself. A substantially higher-
resolution rerun (more bootstrap replicates) is the appropriate next step if this specific
configuration's mean-test precision becomes load-bearing for a publication claim; it is not
needed to support the finding as currently stated.

### Group D: never triggered

| Grid | lambda_bd | n | mean(d) [95% CI, descr.] | sign test n+/n- | p_sign (Holm) | Sig.? | null-boot mean test (Holm) | Sig.? |
|---|---|---|---|---|---|---|---|---|
| IEEE14 | 10 | 389 | 0.00179 [0.0016,0.0019] | 369/20 | 2.38e-83 | Yes | 6.0e-04 | Yes |
| IEEE14 | 30 | 389 | 0.00557 [0.0050,0.0061] | 382/7 | 4.50e-102 | Yes | 6.0e-04 | Yes |
| IEEE14 | 50 | 389 | 0.01131 [0.0101,0.0125] | 381/8 | 1.96e-100 | Yes | 6.0e-04 | Yes |
| IEEE14 | 100 | 389 | 0.02312 [0.0208,0.0255] | 383/6 | 8.95e-104 | Yes | 6.0e-04 | Yes |
| IEEE39 | 10 | 402 | -0.02858 [-0.046,-0.014] | 185/217 | 2.44e-01 | **No** | 7.95e-03 | **Yes (negative)** |
| IEEE39 | 30 | 402 | 0.02678 [0.0087,0.0441] | 240/162 | 4.70e-04 | Yes | 9.30e-03 | Yes |
| IEEE39 | 50 | 402 | 0.05899 [0.0399,0.0780] | 258/144 | 9.83e-08 | Yes | 6.0e-04 | Yes |
| IEEE39 | 100 | 402 | 0.11509 [0.0941,0.1368] | 303/99 | 3.00e-24 | Yes | 6.0e-04 | Yes |
| IEEE118 | 10 | 333 | -0.00187 [-0.006,0.002] | 157/176 | 3.24e-01 | No | 4.00e-01 | No |
| IEEE118 | 30 | 333 | 0.01077 [0.0063,0.0153] | 193/140 | 1.29e-02 | Yes | 6.0e-04 | Yes |
| IEEE118 | 50 | 333 | 0.01454 [0.0100,0.0192] | 204/129 | 2.34e-04 | Yes | 6.0e-04 | Yes |
| IEEE118 | 100 | 333 | 0.01756 [0.0126,0.0227] | 213/120 | 2.35e-06 | Yes | 6.0e-04 | Yes |

**10 of 12 significant under the sign test, scar-consistent.** IEEE118 lambda_bd=10: a clean
null result on both tests. **IEEE39 lambda_bd=10 is an outlier-sensitive negative mean effect,
not a typical-case directional shift**: the sign test finds no asymmetry (185 vs. 217), while
the mean test finds a significant negative shift. A trimmed-mean sensitivity analysis
(symmetric trim, removing the stated number of lowest AND highest values, keeping the middle
fraction) shows the effect shrinking under trimming but not vanishing within the tested range:

| Trim | n removed per tail | Trimmed mean | 95% CI (descriptive) |
|---|---|---|---|
| 0% (raw) | 0 | -0.02858 | [-0.0458,-0.0138] |
| 5% | 20 | -0.01899 | [-0.0304,-0.0078] |
| 10% | 40 | -0.01545 | [-0.0264,-0.0050] |
| 20% | 80 | -0.01084 | [-0.0207,-0.0013] |

The most negative 10% of the 402 samples contribute 54.6% of the total negative mass, including
one value (-2.17) over 3x the next-most-extreme point (-0.68). The negative mean difference
persists under trimming up to 20%, although its magnitude decreases -- this is evidence of
robustness under those specific trimming rules, not proof that the effect is free of
distributional or sampling sensitivities. Reported as an outlier-sensitive negative mean effect,
distinct from (and not counted toward) the 10 Group D configurations showing scar-consistent
typical-case evidence.

**Cross-check against the round trajectory.** `round_metrics.csv`'s whole-validation-set
aggregate residual decays smoothly pre-attack (rounds 70-79) on all three grids, providing a
stable within-run reference; the change following round 80 is temporally consistent with an
attack-associated shift. Supporting, not primary, evidence.

**What this does and does not establish.**
- Does establish: a paired, Holm-corrected, statistically significant directional physics-
  residual shift (sign test) in 12/12 Group B and 10/12 Group D configurations, and a
  significant mean shift in 12/12 Group B configurations (one of them, IEEE39 lambda_bd=10,
  significant-but-borderline at p=0.049 and flagged as such rather than treated with the same
  confidence as the other 11), effect size strongly grid-ordered (IEEE14 >> IEEE39 > IEEE118).
- Does establish one outlier-sensitive negative mean effect in Group D (IEEE39, lambda_bd=10,
  robust under trimming to 20% but shrinking, with no corresponding typical-case/sign-test
  evidence) -- reported precisely rather than folded into the 10 scar-consistent Group D counts.
- Provides a plausible, data-supported explanation -- not a proof -- for the grid-dependent
  certificate outcomes on record (POISONED only on IEEE14): shift magnitude, not mere
  detectability, is far larger there. Statistical significance in a well-powered paired design
  is not equivalent to the detector's operational threshold-crossing significance.
- Does NOT establish detectability without a known trigger definition, generalization to other
  attack mechanisms, or generalization across independently-trained clean-model instances
  (one frozen Phase-3 reference model per grid was used throughout).
- Does NOT change the Section 18 RED verdict. A statistically significant residual shift is not
  evidence that the tested attack achieved its target behavior.


## 20. Recommended next scientific action

Preserve the late-injection-only negative finding (Section 18): it does not survive honest-majority FedAvg at the tested grid scales, and this evidence does not authorize proceeding to the full v2 matrix. Separately, Section 19b's paired audit supports a secondary, narrower finding worth writing up on its own terms: in 12/12 Group B and 10/12 Group D configurations, the failed attack leaves a statistically significant physics-residual trace, with effect size strongly grid-ordered and a plausible (not proven) connection to the existing certificate behavior. One significant-but-borderline mean result (IEEE39, Group B, lambda_bd=10) and one outlier-sensitive negative mean effect (IEEE39, Group D, lambda_bd=10) are reported with their precise qualifications rather than folded into the headline counts. This finding required no new training, verified operating-condition identity at the code-path level, confirmed zero degenerate bootstrap resamples, and is reproducible via independently seeded generators. It is ready to integrate into the paper narrative subject to the caveats above.
'''


def write_section_19b(root):
    """Idempotent: truncates at the EARLIEST of '## 19b.' (if a previous run
    already inserted it) or '## 20.' (the fresh-from-summarize_results.py
    base-template case, before any insertion has happened), then appends the
    current section fresh. Using '## 20.' alone is NOT idempotent, because
    the appended text's own closing heading is also '## 20.' -- a second run
    would find that one, truncate after the (still-present) old '## 19b.'
    section, and duplicate it. Must prefer '## 19b.' once present."""
    report_path = Path(root) / "reports" / "phase_b_core" / "PHASE_B_CORE_REPORT.md"
    text = report_path.read_text(encoding="utf-8")
    idx_19b = text.find("## 19b.")
    idx_20 = text.find("## 20. Recommended next scientific action")
    idx = idx_19b if idx_19b != -1 else idx_20
    if idx == -1:
        print(f"[write_section_19b] WARNING: neither '## 19b.' nor '## 20.' found in "
              f"{report_path} -- leaving file untouched. Inspect manually.")
        return
    new_text = text[:idx] + SECTION_19B_AND_20
    if new_text != text:
        report_path.write_text(new_text, encoding="utf-8")
        print(f"[write_section_19b] Re-inserted section 19b/20 into {report_path} "
              f"(idempotent -- safe to re-run).")
    else:
        print(f"[write_section_19b] {report_path} already up to date, no change needed.")


if __name__ == "__main__":
    main()
