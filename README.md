# PhysBDD — Physics-Residual Integrity Auditing for Federated Physics-Informed Digital Twins in Smart Power Grids

Research implementation, built phase by phase. **Status: Phases 1-4 + 5.0 done. Phase 5 (PhysBDD detector) next.**
Full status / resume context: [`docs/SESSION_HANDOVER.md`](docs/SESSION_HANDOVER.md) · history: [`docs/CHANGELOG.md`](docs/CHANGELOG.md) · next steps: [`docs/NEXT_PHASE.md`](docs/NEXT_PHASE.md).

## Phases

| # | Phase | Result | Report |
|---|---|---|---|
| 1 | RF vs SVR vs PINN baseline | PINN selected (best R² + physics consistency) | [`reports/phase1/PHASE1_CONCLUSION.md`](reports/phase1/PHASE1_CONCLUSION.md) |
| 2 | Centralized PINN hardening | LR schedule + grad clipping, R² improved all grids | [`reports/phase2/`](reports/phase2/) |
| 3 | Federated PINN (FedAvg, 5 clients) | Federated R² within ~0.01-0.02 of centralized, 24/24 gates | [`reports/phase3/PHASE3_REPORT.md`](reports/phase3/PHASE3_REPORT.md) |
| 4 | Backdoor attack (1 malicious client) | Installs mid-training, erodes by final round (see report) — 29/29 gates | [`reports/phase4/PHASE4_REPORT.md`](reports/phase4/PHASE4_REPORT.md) |
| 5.0 | Pending-fixes / consistency pass | Config drift fixed, all checkpoints/datasets/reports verified | [`docs/Pending_Fixes_Report.md`](docs/Pending_Fixes_Report.md) |
| 5 | PhysBDD detector (D1-D4) | **Not started** | [`docs/NEXT_PHASE.md`](docs/NEXT_PHASE.md) |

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

Each script is idempotent — re-run safely after any change to its inputs.

## Folder structure

```
data/            raw + generated operating-condition datasets, per grid
preprocessing/    cleaning, feature engineering, train/val/test split + scalers
baseline_models/  Random Forest, SVR (Phase 1)
pinn/             PINN model, physics loss, training, evaluation (Phase 1-2)
federated/        clients, server, FedAvg, communication (Phase 3)
attacks/          backdoor attack + threat model (Phase 4)
physbdd/          PhysBDD detector — empty stub, Phase 5
evaluation/       shared metrics, cross-model comparison, significance tests
visualizations/   all generated figures, grouped by phase/purpose
reports/          metrics, predictions, trained weights, written reports (phase1-4)
docs/             session handover, changelog, next-phase plan, fix reports
```

## Key constraints (see `docs/SESSION_HANDOVER.md` for full list)
- SEED=42 everywhere; same `data/processed/*/splits/pinn.npz` reused Phases 2-4.
- Each phase reuses prior phases' code unmodified (`federated/*` untouched by Phase 4, etc.).
- `admittance.npz` (G, B) is the single source of truth for physics residual.
