# PhysBDD v1.5 — Bounded Improvement Branch

Isolated, no-retraining investigation of 3 cheap fixes proposed by an external v2 guide. See `reports/physbdd_v15/V15_REPORT.md` for the full result. Production `physbdd/pfis.py` (v1, deployed) and `physbdd/certificate.py` are unmodified.

**Verdict: useful negative/mixed findings, not deployed.** Certificate recalibration trades false alarms for lost detection (same trade-off as PFIS-v2/scale-aware); Gini/participation-ratio never beat existing D1/D3 standalone; adaptive-K shows no AUROC gain despite capturing more residual mass; graph-aware 1-hop expansion actively hurts localization. One real positive: a D1+D3+Gini+participation-ratio combo improves IEEE39 (0.690 vs. 0.641/0.656).

## Run
```
python experiments/physbdd_v15/certificate_analysis.py
python experiments/physbdd_v15/run_v15.py
python -m experiments.physbdd_v15.validation_gate
```

## Files
- `v15_features.py` — Gini + participation ratio, reusing `experiments/scale_aware_physbdd/features.py`'s data loaders verbatim.
- `adaptive_d3.py` — adaptive-K mass selection + 1-hop graph expansion (branch adjacency derived from the existing admittance matrix).
- `certificate_analysis.py` — Task 1, distribution-shift certificate (two null-calibration designs tested).
- `run_v15.py` — Tasks 2–5 evaluation.
- `validation_gate.py` — this branch's own gate (46/46).
