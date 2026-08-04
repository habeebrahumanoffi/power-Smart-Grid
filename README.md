# PhysBDD — Physics-Residual Integrity Auditing for Federated Physics-Informed Digital Twins in Smart Power Grids

Research implementation, built phase by phase. **Phase 1 (benchmark prediction
models) is complete.** Phase 2 (federated learning, backdoor attack, PhysBDD
detection) has not started — see [`reports/phase1/PHASE1_CONCLUSION.md`](reports/phase1/PHASE1_CONCLUSION.md)
for the Phase 1 write-up and the decision to carry the PINN forward as the
digital twin backbone.

## Phase 1 — Benchmark Prediction Models

**Goal.** Establish, with real measurements rather than assumption, that a
Physics-Informed Neural Network (PINN) is the right digital twin backbone for
the rest of this project — compared against Random Forest and Support Vector
Regression on the same task: predicting full grid state (bus voltage
magnitude + angle) from an operating condition (bus load).

**Datasets.** IEEE 14-bus, IEEE 39-bus (New England), and IEEE 118-bus
benchmark systems. Operating conditions are generated with `pandapower`
(Gaussian perturbation of the base-case load, solved with Newton–Raphson AC
power flow; non-convergent draws discarded). The IEEE-118 case is built from
the provided MATPOWER-format dataset in `data/raw/ieee118/`. See
[`data/datasets_info.md`](data/datasets_info.md) for full provenance.

**Result.** All three models were trained and evaluated on identical splits.
The PINN achieved the best accuracy (R²) on IEEE 14 and IEEE 39, and the best
or near-best accuracy on IEEE 118, while its physics residual — the degree
to which its predicted state actually satisfies Kirchhoff's power-flow
equations — is an order of magnitude smaller than the classical baselines on
two of the three grids. Full numbers: [`reports/phase1/comparison_table.csv`](reports/phase1/comparison_table.csv),
[`reports/phase1/summary_tables.md`](reports/phase1/summary_tables.md),
significance tests: [`reports/phase1/statistical_tests.json`](reports/phase1/statistical_tests.json).

### Running Phase 1

```bash
pip install -r requirements.txt
python main.py            # runs the full Phase 1 pipeline end to end
```

Or step by step:

```bash
python data/generate_datasets.py
python preprocessing/clean_data.py
python preprocessing/feature_engineering.py
python preprocessing/split_dataset.py
python baseline_models/evaluation.py     # trains + evaluates RF and SVR
python pinn/train_pinn.py                # trains + evaluates the PINN
python evaluation/comparison.py          # cross-model table incl. physics residual
python evaluation/statistical_tests.py   # paired Wilcoxon tests
python baseline_models/comparison.py     # RF vs SVR figures
python evaluation/final_results.py       # cross-model figures + PHASE1_CONCLUSION.md
```

## Folder structure

```
data/                  raw + generated operating-condition datasets, per grid
preprocessing/         cleaning, feature engineering, train/val/test split + scalers
baseline_models/       Random Forest, SVR, and their comparison
pinn/                  PINN model, physics loss, training, evaluation, figures
evaluation/            shared metrics, cross-model comparison, significance tests, final report
visualizations/        all generated figures, grouped by purpose
reports/               metrics, predictions, trained weights, written conclusions

federated/ attacks/ physbdd/   Phase 2 — federated learning, backdoor attack,
                                PhysBDD integrity detector. Not yet implemented.
```

## Phase 2 (not started)

`Train PINN -> Federated Learning -> Model Poisoning -> Backdoor Trigger ->
PhysBDD -> Detection`, per the research handbook
(`physbdd_grid_backdoor_implementation_guide.md`). Awaiting review/approval
of Phase 1 before implementation begins.
