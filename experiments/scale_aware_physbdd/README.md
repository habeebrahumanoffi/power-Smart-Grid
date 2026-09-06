# Scale-Aware PhysBDD — Experimental Branch

Isolated experimental branch testing whether scale-aware residual aggregation, a distributed-residual (entropy) feature, grid-size normalization, and principled D4 handling can close IEEE118's known detection gap without breaking N-1/legitimate-stress false-positive behavior.

**Status: experimental only. Not deployed. Production `physbdd/pfis.py` (v1) is untouched.**

See `SCALE_AWARE_REPORT.md` for the full result and `methodology.md` for exact definitions.

## Run
```
python experiments/scale_aware_physbdd/run_experiments.py
python experiments/scale_aware_physbdd/threshold_check.py
python experiments/scale_aware_physbdd/visualize.py
python -m experiments.scale_aware_physbdd.validation_gate
```

## Files
- `features.py` — feature engineering from already-cached `r_p`/`r_q` (no model forward passes, no retraining).
- `run_experiments.py` — controlled Steps A-F, validation-only calibration/selection.
- `threshold_check.py` — Step-F threshold sweep (is the N-1 FPR cost recoverable?).
- `visualize.py` — 8 required figures.
- `validation_gate.py` — independent gate for this branch.
- `results.csv`, `ablation.csv`, `selected_config.json`, `threshold_sweep.csv`, `threshold_sweep_decision.json` — raw outputs.
