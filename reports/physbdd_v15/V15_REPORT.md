# PhysBDD v1.5 — Bounded Improvement Report

Isolated, no-retraining investigation of 3 low-cost fixes proposed by an external "PhysBDD v2" guide. Production `physbdd/pfis.py` (PFIS-v1, deployed) and `physbdd/certificate.py` are unmodified — verified by this branch's own gate (46/46). All data reused from already-cached checkpoints/predictions; the only new computation is inference-only scoring of already-trained checkpoints (same precedent as Phase 8/9/certrecal) plus pure arithmetic on cached residuals. No PINN, federated, or attack retraining occurred.

## 1. What was already solved by v1
PINN prediction (R²=0.989–0.9996), federated training, the backdoor, D1–D4/PFIS detection, the v1-vs-v2 deployment decision (v1 deployed), and the scale-aware IEEE39 win / IEEE118 failure — all unchanged, all still gated.

## 2. What v1.5 tested
1. Certificate recalibration — KS-statistic distribution-shift test vs. a fixed 0.08/0.12 flagged-rate rule.
2. Gini concentration + participation ratio — new scale-free residual-concentration features (normalized Shannon entropy deliberately NOT re-tested — already rejected in `experiments/scale_aware_physbdd/`, AUROC 0.28–0.42).
3. D3 adaptive-K (cumulative-mass-based, capped at n_bus/4) vs. fixed K=5.
4. Graph-aware localization (top-K buses vs. top-K + 1-hop electrical neighbors).
5. Complementarity — does combining the new features with existing D1/D3 beat either alone?

## 3. Certificate result
Two calibration designs tested, both as a KS statistic between a model's PFIS-score distribution and the clean model's own distribution (clean-population size = 1 per grid, an explicit v1.5 scope limitation, not hidden).

**Random-split null** (first attempt): correctly separates clean (TRUSTED) from poisoned on IEEE14 (**POISONED on all 6 poisoned conditions** — the original certificate never reaches POISONED on any grid) and partially on IEEE39/118. But it also produces **false POISONED alarms on legitimate high-load (N-1 proxy) data on IEEE14 and IEEE39** (KS=0.264/0.278 and 0.164/0.171 vs. null p99 of 0.151/0.160 and 0.138/0.142) — the same false-alarm failure mode that disqualified PFIS-v2 and the scale-aware branch.

**Load-stratified null** (second attempt, widens the calibration reference to include load-driven subpopulation shift, not just random-split noise): eliminates the false alarm (all N-1 checks TRUSTED) but **also eliminates almost all detection** — IEEE14/39 poisoned conditions all revert to TRUSTED; only IEEE118 retains a mild, consistent SUSPICIOUS signal on every poisoned condition (never POISONED there either, under either null).

Full results: `certificate_v15_results_{random,stratified}.csv`, `certificate_v15_n1_check_{random,stratified}.csv`.

## 4. Gini result
Standalone AUROC, held-out test split, basic + 5 adaptive-mu conditions (18 grid×condition combinations, `task2_gini_participation.csv`): Gini **never beats D1 or D3 individually in any of the 18 combinations tested** (e.g. IEEE14 basic: D1=0.842, D3=0.848, Gini=0.731; IEEE118 mu=1.0: D1=0.599, D3=0.513, Gini=0.540). Clearly better than the already-rejected entropy, but not competitive as a standalone detector.

## 5. Participation-ratio result
Same pattern, same file: consistently the weakest of the four features tested (e.g. IEEE39 mu=0.0: D1=0.621, D3=0.619, participation_ratio=0.498 — at chance). Never beats D1/D3 standalone.

## 6. Adaptive-K result
`task3_adaptive_k.csv`. No meaningful AUROC change vs. fixed K=5 on any grid (IEEE14: 0.840→0.839–0.842; IEEE39: 0.652→0.643–0.647; IEEE118: 0.634→0.627–0.635 — all differences within noise). On IEEE118, reaching 80–90% cumulative residual mass requires K≈28–29 (near the n_bus/4=29 cap) — a direct, quantitative reconfirmation of Phase 9's dilution finding — but capturing that extra mass does **not** improve discrimination, implying the dilution is largely non-discriminative background, not concentrated attack signal hiding just outside K=5.

## 7. Graph-aware D3 result
`task4_graph_localization.csv`. 1-hop neighbor expansion **makes localization worse, not better**, on all 3 grids (IoU IEEE14: 0.352→0.213; IEEE39: 0.151→0.139; IEEE118: 0.137→0.131). Expanding the candidate region adds non-true buses faster than it adds true-positive overlap. Hypothesis rejected as tested.

## 8. IEEE118 result
Consistent across every task: Gini/participation-ratio/adaptive-K/graph-expansion each individually underperform or match (never clearly beat) the existing D1/D3 on IEEE118; the complementarity combo (Task 5) is also slightly worse than D3 alone (0.619 vs. 0.660); the stratified-null certificate is the only design giving IEEE118 any non-TRUSTED signal on poisoned conditions, but it never reaches POISONED. IEEE118 remains the unresolved grid under every tested v1.5 fix, same as under PFIS-v2 and the scale-aware branch.

## 9. Negative findings (preserved, not hidden)
- Entropy: already rejected (scale-aware branch), not re-tested.
- Participation ratio: at-chance on IEEE39 (0.498).
- Graph-aware 1-hop expansion: actively harmful to localization on all 3 grids.
- Random-split certificate null: false POISONED alarms on legitimate high-load data, 2/3 grids.
- Stratified-null certificate: fixes the false alarm but removes almost all detection power.
- Adaptive-K: no measurable benefit over fixed K=5 despite capturing substantially more residual mass on IEEE118.

## 10. Whether v1.5 is worth continuing
**Outcome B: v1.5 produces useful findings but does not justify deployment.** The one genuine positive result is Task 5's complementarity combo on IEEE39 (0.690 vs. 0.641/0.656 for D1/D3 alone) — real but grid-specific, consistent with the project's repeated "IEEE39 is improvable, IEEE118 is not" pattern (now observed independently across PFIS-v2, the scale-aware branch, and v1.5's four different mechanisms). No v1.5 component is recommended for production. PFIS-v1 remains deployed, unchanged.

## 11. Whether a full PhysBDD v2 program is justified
**Not established by this evidence.** v1.5's four independent attempts (score reweighting, new residual features, certificate recalibration, graph-aware localization) all rediscover the same structural trade-off (detection vs. false alarms) on IEEE118/IEEE14, suggesting the limitation may be more fundamental than a missing feature or a miscalibrated threshold — which argues either for v2's more invasive interventions (topology-aware twin, durable attack, model-level population) or for accepting this as a stated, evidenced limitation of physics-residual auditing at this scale. That choice is a deliberate scope decision for the user, not a default consequence of these results.
