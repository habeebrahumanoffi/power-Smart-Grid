# Final Reproducibility Guide

Covers the full pipeline, Phase 1 (baselines) through Phase 10 (final consolidation). Every script listed is idempotent — safe to re-run against its existing inputs.

## Environment
- Python 3.11.9
- Dependencies: `pip install -r requirements.txt` (numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, torch, pandapower, joblib, tabulate, flwr)
- OS: developed on Windows 11; no OS-specific code paths.
- `SEED = 42` fixed everywhere — every script that trains or splits data sets both `torch.manual_seed(42)` and `np.random.seed(42)` (or an explicit `random_state=42`).

## Datasets
- IEEE 14-bus, 39-bus: `pandapower.networks` built-ins.
- IEEE 118-bus: provided MATPOWER-format CSVs, `data/raw/ieee118/`, converted via `pandapower.converter.pypower.from_ppc`.
- Synthetic operating conditions: Gaussian load perturbation (spread=0.25) + Newton-Raphson AC power flow, `data/generate_datasets.py`. 3000 samples (IEEE14/39), 2500 samples (IEEE118).
- Same `data/processed/{grid}/splits/pinn.npz` train/val/test split reused unchanged from Phase 2 through Phase 10 — never regenerated.

## Key checkpoints (all under project root)
| Artifact | Path pattern |
|---|---|
| Baseline RF/SVR | `reports/baseline/{grid}_{random_forest,svr}.joblib` |
| Centralized PINN | `reports/pinn/{grid}_pinn_weights.pt` |
| Federated PINN | `federated/checkpoints/{grid}_federated_global_final.pt` |
| Poisoned Federated PINN (Phase 4) | `attacks/checkpoints/{grid}_poisoned_global_final.pt` |
| Adaptive-attacker PINN (Phase 7) | `attacks/checkpoints/phase7/{grid}_mu_{mu}_final.pt` |

PhysBDD (D1-D4/PFIS/Certificate), Phase 8, and Phase 9 have no trained model of their own — they audit the checkpoints above and re-fuse already-computed per-sample detector scores.

## Execution order (idempotent, re-runnable)
```
python main.py                                          # Phase 1: RF/SVR/PINN baselines
python pinn/train_pinn.py                                # Phase 2: PINN hardening
python federated/training/federated_trainer.py && python federated/run_phase3_pipeline.py   # Phase 3
python attacks/attack_pipeline.py && python attacks/run_phase4_pipeline.py                  # Phase 4
python physbdd/bdd_classical.py && python physbdd/d1_residual.py && python physbdd/d2_strip.py \
  && python physbdd/d3_kirchhoff.py && python physbdd/d4_trigger_recovery.py \
  && python physbdd/pfis.py && python physbdd/certificate.py && python physbdd/final_evaluation.py   # Phase 5
python physbdd/n1_contingency.py && python physbdd/ablation.py && python physbdd/runtime_analysis.py \
  && python physbdd/paper_figures.py && python physbdd/final_validation.py                  # Phase 6
python attacks/adaptive/adaptive_pipeline.py --grid ieee14   # + ieee39, ieee118             # Phase 7
python -m attacks.adaptive.validation_gate
python physbdd/phase8_retune.py && python physbdd/phase8_phase7_check.py \
  && python physbdd/phase8_certificate.py && python physbdd/phase8_visualization.py \
  && python physbdd/phase8_report.py && python -m physbdd.phase8_validation_gate            # Phase 8
python physbdd/phase9_investigation.py && python physbdd/phase9_improvement.py \
  && python physbdd/phase9_visualization.py && python physbdd/phase9_report.py \
  && python -m physbdd.phase9_validation_gate                                                # Phase 9
python final/method_registry.py && python final/final_tables.py \
  && python final/final_figures.py && python final/statistical_summary.py \
  && python -m final.final_validation                                                        # Phase 10
```

## Output locations
- Reports: `reports/phase1/` … `reports/phase9/`, `reports/final/` (method registry, final tables, statistical summary), `reports/FINAL_RESEARCH_REPORT.md`, `reports/PAPER_RESULTS_SUMMARY.md`.
- Figures: `visualizations/{dataset_analysis,prediction,physics,federated,attack,physbdd,paper_figures,adaptive,phase8,phase9,final_figures}/`.
- Validation gates (all re-runnable, all currently passing): Phase 3 (24/24), Phase 4 (29/29), Phase 6 (19/19), Phase 7 (85/85), Phase 8 (38/38), Phase 9 (44/44), Phase 10 (`final.final_validation`).

## Known non-blocking gap
`reports/federated/ieee118_per_client_final_eval.json` is still missing (Phase 3 timing artifact, documented since Phase 5.0). Fixing it requires a ~29-minute IEEE118 federated retraining and is not required by any PhysBDD result — intentionally not fixed in Phase 10.
