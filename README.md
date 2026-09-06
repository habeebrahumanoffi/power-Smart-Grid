# PhysBDD — Physics-Residual Integrity Auditing for Federated Physics-Informed Digital Twins in Smart Power Grids

Research implementation, built phase by phase. **Status: Phases 1-10 + certificate recalibration + final v1-vs-v2 deployment decision + scale-aware PhysBDD experiment all done, and all findings folded into the final paper evidence documents. PFIS-v1 is deployed (`physbdd/pfis_version.py`); experimental evidence is now FROZEN — next action is manuscript drafting, not further experiments.**
Full status / resume context: [`docs/SESSION_HANDOVER.md`](docs/SESSION_HANDOVER.md) · history: [`docs/CHANGELOG.md`](docs/CHANGELOG.md) · next steps: [`docs/NEXT_PHASE.md`](docs/NEXT_PHASE.md) · Phase 1-6 narrative: [`docs/FINAL_PROJECT_REPORT.md`](docs/FINAL_PROJECT_REPORT.md) · **Phase 1-10 final research report**: [`reports/FINAL_RESEARCH_REPORT.md`](reports/FINAL_RESEARCH_REPORT.md) · **paper evidence package**: [`reports/PAPER_RESULTS_SUMMARY.md`](reports/PAPER_RESULTS_SUMMARY.md) · **final PFIS deployment decision**: [`reports/final_certificate/FINAL_CERTIFICATE_REPORT.md`](reports/final_certificate/FINAL_CERTIFICATE_REPORT.md) · **scale-aware experiment (not deployed)**: [`experiments/scale_aware_physbdd/SCALE_AWARE_REPORT.md`](experiments/scale_aware_physbdd/SCALE_AWARE_REPORT.md) · reproducibility: [`FINAL_REPRODUCIBILITY.md`](FINAL_REPRODUCIBILITY.md) · validation: [`docs/PROJECT_VALIDATION.md`](docs/PROJECT_VALIDATION.md).

## Phases

| # | Phase | Result | Report |
|---|---|---|---|
| 1 | RF vs SVR vs PINN baseline | PINN selected (best R² + physics consistency) | [`reports/phase1/PHASE1_CONCLUSION.md`](reports/phase1/PHASE1_CONCLUSION.md) |
| 2 | Centralized PINN hardening | LR schedule + grad clipping, R² improved all grids | [`reports/phase2/`](reports/phase2/) |
| 3 | Federated PINN (FedAvg, 5 clients) | Federated R² within ~0.01-0.02 of centralized, 24/24 gates | [`reports/phase3/PHASE3_REPORT.md`](reports/phase3/PHASE3_REPORT.md) |
| 4 | Backdoor attack (1 malicious client) | Installs mid-training, erodes by final round — 29/29 gates | [`reports/phase4/PHASE4_REPORT.md`](reports/phase4/PHASE4_REPORT.md) |
| 5.0 | Pending-fixes / consistency pass | Config drift fixed, all checkpoints/datasets/reports verified | [`docs/Pending_Fixes_Report.md`](docs/Pending_Fixes_Report.md) |
| 5.1 | Classical BDD baseline | WLS-SE + chi-square, 100% convergence, structurally blind to model backdoors | [`reports/phase5/BDD_Report.md`](reports/phase5/BDD_Report.md) |
| 5.2 | D1 — physics residual detector | Signal tracks Phase 4's attack strength per grid | [`reports/phase5/D1_Report.md`](reports/phase5/D1_Report.md) |
| 5.3 | D2 — physics-STRIP | Recovers signal D1 misses on IEEE118 | [`reports/phase5/D2_Report.md`](reports/phase5/D2_Report.md) |
| 5.4 | D3 — Kirchhoff + gradient correlation | IEEE14: exact trigger-bus + corridor localization (IoU 1.0) | [`reports/phase5/D3_Report.md`](reports/phase5/D3_Report.md) |
| 5.5 | D4 — trigger recovery scan | Ground-truth-free; IEEE14 dim-IoU 0.60 | [`reports/phase5/D4_Report.md`](reports/phase5/D4_Report.md) |
| 5.6 | PFIS — fused integrity score | Beats components on IEEE14; loses to D1 alone on IEEE39/118 (honest gap) | [`reports/phase5/PFIS_Report.md`](reports/phase5/PFIS_Report.md) |
| 5.7 | Integrity certificate | TRUSTED/SUSPICIOUS/POISONED; no grid reaches POISONED (matches Phase 4 erosion) | [`reports/phase5/Certificate_Report.md`](reports/phase5/Certificate_Report.md) |
| 5.8 | Evaluation: BDD vs. PhysBDD | ROC/PR/F1/detection-delay, both detectors | [`reports/phase5/Evaluation_Report.md`](reports/phase5/Evaluation_Report.md) |
| 6.1 | N-1 contingency + FP audit | 100% convergence; D1 FPR stays controlled under legitimate stress | [`reports/phase6/FP_Report.md`](reports/phase6/FP_Report.md) |
| 6.2 | Ablation study (D1-D4) | D2 is net-negative on all 3 grids — pinpoints the PFIS fusion gap | [`reports/phase6/Ablation_Report.md`](reports/phase6/Ablation_Report.md) |
| 6.3 | Runtime & memory analysis | 219KB-1.2MB models, 0.23-3.0ms/sample detection | [`reports/phase6/Runtime_Report.md`](reports/phase6/Runtime_Report.md) |
| 6.4 | Paper figures | Architecture diagram + consolidated ROC/PR/residual/PFIS | [`reports/phase6/Paper_Figures_Index.md`](reports/phase6/Paper_Figures_Index.md) |
| 6.5 | Final validation | 19/19 checks + gates 24/24, 29/29 re-confirmed, no regressions | [`docs/PROJECT_VALIDATION.md`](docs/PROJECT_VALIDATION.md) |
| 7 | Adaptive attacker (physics-evasion term, mu sweep) | Grid-dependent: backfires on IEEE14, no effect on IEEE39, defeats detection on IEEE118 (AUROC→chance) | [`reports/phase7/PHASE7_REPORT.md`](reports/phase7/PHASE7_REPORT.md) |
| 8 | PFIS fusion retuning (Drop D2, held-out weight search) | Macro test ROC-AUC 0.702→0.721, wins all 3 grids + all 15 Phase 7 checkpoints; certificate status unchanged | [`reports/phase8/PHASE8_REPORT.md`](reports/phase8/PHASE8_REPORT.md) |
| 9 | IEEE118 security-gap investigation | Root cause: residual dilution (94%→63%→27% top-5-bus mass, IEEE14→39→118) + D4 anti-correlated on IEEE118; per-grid fix improves AUROC 0.497→0.550 at mu=1.0 but doesn't fully close the gap | [`reports/phase9/PHASE9_REPORT.md`](reports/phase9/PHASE9_REPORT.md) |
| 10 | Final research evaluation + paper package | 9 final tables, 13 curated figures, method registry, statistical summary, full 22-section final report | [`reports/FINAL_RESEARCH_REPORT.md`](reports/FINAL_RESEARCH_REPORT.md) |
| 11 | Certificate recalibration (PFIS-v1 vs v2, threshold calibration) | v2 improves AUROC/F1 on all grids + all 15 adaptive checkpoints, but ~doubles N-1/high-load FPR (IEEE118: 5.3%→13.2%); model-level certificate verdicts unchanged v1 vs v2 | [`reports/certificate_recalibration/CERTIFICATE_RECALIBRATION_REPORT.md`](reports/certificate_recalibration/CERTIFICATE_RECALIBRATION_REPORT.md) |
| 12 | Final certificate decision (v1-vs-v2 threshold sweep + deployment) | Recalibration cannot fix v2's N-1 FPR without collapsing detection below v1's own baseline; **PFIS-v1 deployed** (`physbdd/pfis_version.py`), v2 kept as documented research variant | [`reports/final_certificate/FINAL_CERTIFICATE_REPORT.md`](reports/final_certificate/FINAL_CERTIFICATE_REPORT.md) |
| — | Scale-aware PhysBDD (experimental, not deployed) | Tested scale-aware aggregation/entropy/normalization for IEEE118: decisive failure (N-1 FPR never recoverable at any threshold); IEEE39 genuinely improves; IEEE14 a wash | [`experiments/scale_aware_physbdd/SCALE_AWARE_REPORT.md`](experiments/scale_aware_physbdd/SCALE_AWARE_REPORT.md) |

Datasets: IEEE 14/39-bus (`pandapower` built-ins) + IEEE 118-bus (provided MATPOWER CSVs, `data/raw/ieee118/`), synthetic operating conditions via Gaussian load perturbation + Newton-Raphson AC power flow. Provenance: [`data/datasets_info.md`](data/datasets_info.md).

## Running

```bash
pip install -r requirements.txt
```

| Phase | Command |
|---|---|
| 1 (baseline) | `python main.py` |
| 2 (PINN retrain) | `python pinn/train_pinn.py` |
| 3 (federated) | `python federated/training/federated_trainer.py && python federated/run_phase3_pipeline.py` |
| 4 (attack) | `python attacks/attack_pipeline.py && python attacks/run_phase4_pipeline.py` |
| 5 (PhysBDD) | `python physbdd/bdd_classical.py && python physbdd/d1_residual.py && python physbdd/d2_strip.py && python physbdd/d3_kirchhoff.py && python physbdd/d4_trigger_recovery.py && python physbdd/pfis.py && python physbdd/certificate.py && python physbdd/final_evaluation.py` (each has a matching `*_visualization.py`) |
| 6 (hardening) | `python physbdd/n1_contingency.py && python physbdd/ablation.py && python physbdd/runtime_analysis.py && python physbdd/paper_figures.py && python physbdd/final_validation.py` |
| 7 (adaptive attack) | `python attacks/adaptive/adaptive_pipeline.py --grid <ieee14\|ieee39\|ieee118>` then `python -m attacks.adaptive.validation_gate` |
| 8 (PFIS retuning) | `python physbdd/phase8_retune.py && python physbdd/phase8_phase7_check.py && python physbdd/phase8_certificate.py && python physbdd/phase8_visualization.py && python physbdd/phase8_report.py` then `python -m physbdd.phase8_validation_gate` |
| 9 (IEEE118 investigation) | `python physbdd/phase9_investigation.py && python physbdd/phase9_improvement.py && python physbdd/phase9_visualization.py && python physbdd/phase9_report.py` then `python -m physbdd.phase9_validation_gate` |
| 10 (final evaluation) | `python final/method_registry.py && python final/final_tables.py && python final/final_figures.py && python final/statistical_summary.py` then `python -m final.final_validation` |
| Certificate recalibration | `python physbdd/certrecal_calibration.py && python physbdd/certrecal_visualization.py` then `python -m physbdd.certrecal_validation_gate` |
| Final certificate decision | `python physbdd/final_cert_threshold_sweep.py && python physbdd/final_cert_decision.py && python physbdd/final_cert_mape_cleanup.py && python physbdd/final_cert_split_stability.py && python physbdd/final_cert_visualization.py` then `python -m physbdd.final_cert_validation_gate` |
| Scale-aware PhysBDD (experimental) | `python experiments/scale_aware_physbdd/run_experiments.py && python experiments/scale_aware_physbdd/threshold_check.py && python experiments/scale_aware_physbdd/visualize.py` then `python -m experiments.scale_aware_physbdd.validation_gate` |

Each script is idempotent — re-run safely after any change to its inputs.

## Folder structure

```
data/            raw + generated operating-condition datasets, per grid
preprocessing/    cleaning, feature engineering, train/val/test split + scalers
baseline_models/  Random Forest, SVR (Phase 1)
pinn/             PINN model, physics loss, training, evaluation (Phase 1-2)
federated/        clients, server, FedAvg, communication (Phase 3)
attacks/          backdoor attack + threat model (Phase 4); attacks/adaptive/ = physics-evasion adaptive attacker (Phase 7)
physbdd/          BDD baseline + D1-D4 + PFIS + certificate + evaluation + hardening (Phase 5-6); phase8_*.py = PFIS retuning (Phase 8); phase9_*.py = IEEE118 gap investigation (Phase 9); certrecal_*.py = PFIS-v1/v2 + certificate threshold calibration; final_cert_*.py = threshold sweep + v1-vs-v2 deployment decision; pfis_version.py = production PFIS_VERSION selector (deployed default: v1)
final/            final research evaluation + paper package, pure consolidation of Phases 1-9 (Phase 10)
experiments/      isolated experimental branches, NOT wired to production; scale_aware_physbdd/ = tested scale-aware residual features against IEEE118's gap (mostly-negative result, see its own README)
evaluation/       shared metrics, cross-model comparison, significance tests
visualizations/   all generated figures, grouped by phase/purpose
reports/          metrics, predictions, trained weights, written reports (phase1-6)
docs/             session handover, changelog, next-phase plan, fix/validation/final reports
```

## Key constraints (see `docs/SESSION_HANDOVER.md` for full list)
- SEED=42 everywhere; same `data/processed/*/splits/pinn.npz` reused Phases 2-6.
- Each phase reuses prior phases' code unmodified (`federated/*` untouched by Phase 4/5/6, `attacks/*` untouched by Phase 5/6).
- `admittance.npz` (G, B) is the single source of truth for physics residual.
- `physbdd/` detectors (D1-D4, PFIS, Certificate) are ground-truth-free — `test_trigger_mask` is used as a label only in `physbdd/final_evaluation.py` and `physbdd/ablation.py`, both built specifically to grade detectors.
