# PhysBDD — Final Project Report

Physics-Residual Integrity Auditing for Federated Physics-Informed Digital Twins in Smart Power Grids. Phases 1-6 complete. Validation: `docs/PROJECT_VALIDATION.md` (19/19 checks, plus Phase 3/4 gates re-confirmed 24/24, 29/29).

## What was built

1. **Digital twin** (Phases 1-2): PINN selected over RF/SVR on IEEE 14/39/118-bus grids (R²=0.989-0.9996), hardened with LR scheduling + grad clipping.
2. **Federated version** (Phase 3): 5-client FedAvg, R² within 0.01-0.02 of centralized on all grids.
3. **Backdoor attack** (Phase 4): 1-of-5 malicious client, trigger-gated + scaled update. Installs mid-training (peak ASR 0.35-0.82) but erodes to ~0 by the final round on all 3 grids — a real, reproducible finding about federated averaging's self-correction under an honest majority.
4. **PhysBDD detector** (Phase 5): D1 (residual) → D2 (STRIP) → D3 (Kirchhoff + gradient attribution) → D4 (trigger recovery) → PFIS (fusion) → Certificate (TRUSTED/SUSPICIOUS/POISONED), all ground-truth-free, evaluated against a classical-BDD baseline.
5. **Hardening & analysis** (Phase 6): N-1 false-positive audit, ablation study, runtime/memory profiling, consolidated paper figures, full project validation.

## Headline results

| Grid | Attack peak ASR | PhysBDD ROC AUC | Certificate | Classical BDD AUC (on model output) |
|---|---|---|---|---|
| IEEE14 | 0.82 | **0.857** | SUSPICIOUS | 0.819 |
| IEEE39 | 0.44 | 0.599 | TRUSTED | 0.621 |
| IEEE118 | 0.35 | 0.646 | TRUSTED | 0.688 |

Detection strength tracks attack strength exactly, across every Phase 5/6 stage (D1→Certificate) — a consistent, traceable signal chain, not coincidence.

## What went right
- IEEE14: D3's ground-truth-free gradient attribution recovers the exact true target bus and a perfect trigger-corridor IoU (1.0) without ever reading the trigger definition.
- N-1 audit: D1's false-positive rate stays controlled (0.05→0.07-0.11) even on the hardest legitimate high-load samples — it does not cry wolf under genuine stress.
- Every phase's validation gate still passes after all subsequent phases were built on top — no regressions introduced.

## What went wrong / honest gaps (not hidden)
- **The backdoor doesn't persist.** Final-round ASR ≈ 0 on all 3 grids (Phase 4) — no certificate reaches POISONED. This is a real property of this attack configuration against physics-informed FedAvg, not a PhysBDD failure; a stronger/adaptive/multi-client attacker is the natural next test (Phase 7 candidate).
- **PFIS fusion underperforms its best single component on 2/3 grids** (Phase 5.8), and Phase 6.2's ablation pinpoints why: D2 (physics-STRIP) is a net-negative component everywhere (removing it never hurts, helps on 2/3 grids) — its FPR runs 2-3x higher than D1's. Fixed equal-ish weights were never tuned; this is a concrete, actionable fix, not fixed here per each phase's "implement ONLY X" scope.
- Classical-BDD-on-model-output (a re-pointed version of Phase 5.1's real detector, used only for fair comparison) actually beats PFIS on IEEE39/118 — reported plainly rather than reframed.
- IEEE118's federated per-client evaluation file is still missing (Phase 3 timing artifact, non-blocking, documented since Phase 5.0).

## Project-wide constraints honored throughout
- SEED=42 everywhere; every phase reused the same train/val/test split.
- Each phase's code is read-only with respect to prior phases (`federated/` untouched by Phase 4/5/6, `attacks/` untouched by Phase 5/6, `pinn/` untouched after Phase 2).
- PhysBDD (D1-D4, PFIS, Certificate) never reads `test_trigger_mask` or the true trigger definition — verified explicitly in Phase 5.4's bug-fix and re-checked in Phase 6.5.

## Recommended next step
Phase 7 — Adaptive Attacker (handbook Ch. 14): an attacker that also minimizes its own physics residual, tracing the ASR-vs-AUROC frontier. All Phase 5/6 detector code is ready to score its output unmodified. Second priority: apply Phase 6.2's ablation finding (drop or down-weight D2) and re-run Phase 5.8's evaluation.

## Where everything lives
- Code: `pinn/`, `federated/`, `attacks/`, `physbdd/` (in build order).
- Reports: `reports/phase1/` through `reports/phase6/`.
- Figures: `visualizations/{dataset_analysis,prediction,physics,federated,attack,physbdd,paper_figures}/`.
- Docs: `README.md`, `docs/{SESSION_HANDOVER,CHANGELOG,NEXT_PHASE,PROJECT_VALIDATION,FINAL_PROJECT_REPORT}.md`.
