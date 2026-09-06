# Scale-Aware PhysBDD — Experimental Report

**Status: experimental branch only. NOT deployed. `physbdd/pfis.py` (v1) is production and remains untouched (verified by this experiment's own gate).**

## 1. What exactly causes the known weakness?
Confirmed via `methodology.md`'s data sources: D1 is already the FULL-grid residual sum (`pinn/evaluate.py`), so the weakness is not "no global signal exists" — checking each existing detector's individual validation AUROC on IEEE118 showed D3 (top-5) alone already reaches 0.70 AUROC on the full basic-attack test population, well above the current fused v1 score (0.590). The weakness is that D2 and especially D4 (validation AUROC 0.455 on IEEE118, below chance) drag the FUSED score down — consistent with, and now independently reconfirming, Phase 9's finding.

## 2. Does scale-aware aggregation help? (Step B: D1+q90+D3)
Marginally, and unevenly. Selected weights `{D1:0, q90:0.6, D3:0.4}` (macro validation AUROC 0.732). Test-set basic-attack AUROC: IEEE14 0.882→**0.842 (worse)**, IEEE39 0.633→**0.664 (better)**, IEEE118 0.590→**0.638 (better)**. Not a clean win — IEEE14 regresses.

## 3. Does distributed-residual analysis (entropy) help?
**No — decisively rejected.** Entropy alone scores AUROC 0.276/0.415/0.409 on IEEE14/39/118 — near or below chance, actively anti-correlated with the trigger label on IEEE14. As a small (≤0.3 weight) add-on to Step B, it changes results by <0.02 AUROC everywhere — noise-level, not a real contribution. H2 (distributed residual as a positive attack signal) is **not supported** by this data.

## 4. Does grid-scale normalization help? (Step D: D3/n_bus^alpha)
**No, by construction.** Validation search selected alpha=0.0 (no normalization) as optimal — expected, since dividing a score by a per-grid constant is a monotonic rescaling that cannot change AUROC (a ranking metric) within a fixed grid. Scale normalization could only matter for a threshold *shared across grids*, not for ranking quality, and the search correctly found no AUROC benefit.

## 5. Does D4 handling help?
Evaluated (not assumed): D4's own validation AUROC is 0.892 (IEEE14), 0.599 (IEEE39), **0.455 (IEEE118, below chance)**. Included D4 in the combined candidate only for IEEE14/IEEE39 (both cleared the 0.55 validation-AUROC bar); excluded for IEEE118. This matches Phase 9's independent finding via a different methodology.

## 6. Which component is actually responsible for what improvement exists?
`q90` (the new quantile statistic) is the main driver of Step B's IEEE39/118 AUROC gains — D3_scalenorm alone (Step D) gets similar IEEE118 gains (0.590→0.660) without q90, suggesting D3's existing top-5 aggregate, once freed from D2/D4 drag, is doing most of the real work; q90 adds a small amount on top. Entropy contributes nothing. D4 exclusion (Step E) is what fixes IEEE118's fusion regardless of which aggregation feature is used.

## 7. Does IEEE39 improve?
**Yes — genuinely, at a properly calibrated threshold.** Threshold sweep (`threshold_sweep.csv`) at validation target-FPR=2% (not the default 5%): TPR=0.167 (beats v1's baseline TPR of 0.083) AND N-1 top10 FPR=0.044 (beats v1's 0.067). Both axes improve simultaneously — a real, evidence-based win for this grid specifically.

## 8. Does IEEE118 improve?
**No — fails decisively.** At the default (5%) threshold, F_combined's basic AUROC improves (0.590→0.640) but N-1 top10 FPR **quadruples** (0.053→0.237) — worse than the earlier-rejected PFIS-v2 (0.132). The threshold sweep tested down to a 0.5% validation target-FPR (near-maximum strictness): TPR collapses to 0.000 (no detection capability at all) and N-1 FPR is *still* 0.105 — double v1's baseline, even with zero detection retained. **No tested threshold recovers an acceptable N-1 FPR on IEEE118.** This is a clean, decisive negative result, not a tuning failure to iterate past.

## 9. What happens to IEEE14?
Mixed, net-neutral-to-negative operationally. AUROC improves slightly (0.882→0.900, threshold-independent), N-1 FPR improves (0.067→0.000), but TPR at the standard 5% operating threshold **drops** (0.567→0.400) — the combined candidate is not a clear win here either; v1 remains preferable on the metric that matters most operationally (TPR at a fixed acceptable FPR).

## 10. What happens to N-1 FPR overall?
IEEE14: improves. IEEE39: recoverable to better-than-baseline at a stricter (2%) threshold. IEEE118: **not recoverable at any tested threshold** — the defining failure of this branch.

## 11. What happens against the adaptive attacker?
Adaptive-mean AUROC (all 5 Phase-7 mu, out-of-sample) tracks the basic-attack pattern closely: IEEE14 0.884→0.905, IEEE39 0.607→0.641, IEEE118 0.581→0.642 (`results.csv`). Same conclusion as basic attack — the ranking-quality gain is real on IEEE39/118, but IEEE118's N-1 cost (evaluated only against the clean/legitimate proxy, not re-evaluated per-mu here) already disqualifies it regardless of adaptive-attack behavior.

## 12. Is the improvement statistically/methodologically credible?
Methodologically: yes, the calibration discipline (val-only selection, test/adaptive/N-1 held out throughout) matches every prior validated phase, and the negative results (entropy, IEEE118) are exactly as decisive whether or not they were hoped for — no result was massaged. Statistically: no repeated-seed testing was performed here (consistent with the project's established scope boundary — full retraining/repeated trials were explicitly out of scope for this branch too); the IEEE39 win and IEEE118 failure are both large enough in magnitude (not borderline) that single-seed sampling noise is an unlikely full explanation, but this is not formally quantified.

## 13. Is the method strong enough to justify a future production version?
**As a whole: no.** The combined method fails the primary success criterion (IEEE118 must not blow up N-1 FPR) outright, and doesn't clearly help IEEE14. **As a partial, per-grid finding: the IEEE39-specific result (drop D2/D4-appropriately, add q90, calibrate at 2% target FPR) is promising enough to be worth a dedicated follow-up**, mirroring the precedent already set by Phase 9's IEEE118-specific override — but that would be a new, explicitly-scoped decision, not an automatic consequence of this experiment, and is NOT implemented or deployed here.

## Summary Table

| Grid | Baseline AUROC | Combined AUROC | Baseline N-1 FPR | Combined N-1 FPR (best threshold) | Verdict |
|---|---|---|---|---|---|
| IEEE14 | 0.882 | 0.900 (AUROC) / TPR regresses at std. threshold | 0.067 | 0.000 | Mixed, not a clear win |
| IEEE39 | 0.633 | 0.664, TPR 0.167>0.083, F1 better | 0.067 | **0.044 (at 2% threshold)** | **Genuine improvement** |
| IEEE118 | 0.590 | 0.640 (AUROC) | 0.053 | **0.105-0.237 at every tested threshold** | **Decisive failure** |

## Conclusion
H1 (fixed top-K aggregation is scale-sensitive) is **partially supported** — freeing D3 from D2/D4 drag helps IEEE39/118's AUROC, confirming the fusion (not the raw signal) was the bottleneck, consistent with Phase 9. H2 (entropy/distributed-residual feature recovers signal) is **rejected** — entropy is near-chance or worse everywhere tested. H3 (must not increase N-1 FPR) is the criterion that ultimately disqualifies this branch for IEEE118 specifically, while being satisfied for IEEE39. This experiment does not replace or supersede Phase 9's already-deployed-evaluated IEEE118-specific PFIS variant; it independently arrives at the same "drop D2/D4" conclusion via new features, and additionally shows those new features (q90, entropy, scale-normalization) do not add further value on IEEE118 beyond what Phase 9 already established.
