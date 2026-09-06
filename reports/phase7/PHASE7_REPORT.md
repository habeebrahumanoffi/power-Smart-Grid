# Phase 7 Report — Adaptive Attacker

## 1. Objective

Test whether a malicious federated client aware that PhysBDD audits physics residuals can maintain its backdoor while evading detection, by adding a physics-evasion term to its local objective. This does not modify the Phase 4 attack (`attacks/backdoor_attack.py`) or PhysBDD (`physbdd/`) -- both are reused read-only; `attacks/adaptive/` is purely additive.

## 2. Threat Model

Identical to `attacks/threat_model.md` (1-of-5 malicious client, same trigger corridors/target buses, same `lambda_bd`), with one addition: the attacker now also knows a physics-residual detector may audit its output and optimizes against it.

## 3. Adaptive Loss

```
L_adaptive = L_data + lambda_phys*L_phys(all samples) + lambda_bd*L_backdoor(triggered) + mu*L_evasion(triggered)
```
`L_evasion` is the model's OWN power-flow residual on triggered samples only (`attacks/adaptive/adaptive_attack.py`), reusing `pinn/physics_loss.py`'s `power_flow_pq` unchanged -- distinct from the pre-existing uniform `L_phys` term, which applies to all samples against the TRUE state.

## 4. Mu Sweep

Values run: `[0.0, 0.001, 0.01, 0.1, 1.0]`. Grids completed: IEEE14, IEEE39, IEEE118 of IEEE14, IEEE39, IEEE118.

## 5. Experimental Setup

Same 5-client FedAvg setup as Phase 3/4 (`federated/training/federated_trainer.py:FED_CONFIG`, unmodified), same SEED=42, same trigger/target-bus definitions as Phase 4 (`attacks/attack_config.py`, unmodified). mu=0 is the reproducibility check against Phase 4's original attack.

## 6. Results Per Grid

### IEEE14

|    mu |   peak_asr |   peak_asr_round |   final_asr |   physics_residual |   roc_auc |   PFIS_mean |      R2 |     MAE |
|------:|-----------:|-----------------:|------------:|-------------------:|----------:|------------:|--------:|--------:|
| 0     |    0.82353 |                5 |           0 |            0.00706 |   0.85701 |     0.24305 | 0.98745 | 0.06221 |
| 0.001 |    0.86275 |                5 |           0 |            0.00772 |   0.88107 |     0.22862 | 0.99093 | 0.04909 |
| 0.01  |    0.82353 |                5 |           0 |            0.00774 |   0.89507 |     0.23025 | 0.99043 | 0.05199 |
| 0.1   |    0.90196 |                5 |           0 |            0.00719 |   0.88091 |     0.24216 | 0.98841 | 0.05742 |
| 1     |    0.98039 |               11 |           0 |            0.00649 |   0.90569 |     0.25947 | 0.98618 | 0.06639 |

### IEEE39

|    mu |   peak_asr |   peak_asr_round |   final_asr |   physics_residual |   roc_auc |   PFIS_mean |      R2 |     MAE |
|------:|-----------:|-----------------:|------------:|-------------------:|----------:|------------:|--------:|--------:|
| 0     |    0.44186 |                1 |     0       |            0.70459 |   0.59852 |     0.21151 | 0.98328 | 0.48463 |
| 0.001 |    0.51163 |               25 |     0       |            0.73438 |   0.59505 |     0.20902 | 0.98153 | 0.49513 |
| 0.01  |    0.48837 |                1 |     0       |            0.71196 |   0.62769 |     0.20892 | 0.98421 | 0.47463 |
| 0.1   |    0.83721 |                1 |     0.02326 |            0.64578 |   0.61147 |     0.20152 | 0.98517 | 0.45885 |
| 1     |    0.44186 |                1 |     0       |            0.48016 |   0.60064 |     0.15662 | 0.99    | 0.36389 |

### IEEE118

|    mu |   peak_asr |   peak_asr_round |   final_asr |   physics_residual |   roc_auc |   PFIS_mean |      R2 |     MAE |
|------:|-----------:|-----------------:|------------:|-------------------:|----------:|------------:|--------:|--------:|
| 0     |      0.35  |               15 |           0 |            0.25203 |   0.64629 |     0.23313 | 0.97758 | 0.20825 |
| 0.001 |      0.75  |               24 |           0 |            0.25221 |   0.56449 |     0.23036 | 0.98127 | 0.18948 |
| 0.01  |      0.9   |                6 |           0 |            0.28489 |   0.56714 |     0.23902 | 0.97893 | 0.20136 |
| 0.1   |      0.825 |                4 |           0 |            0.2658  |   0.62949 |     0.23797 | 0.98137 | 0.19011 |
| 1     |      0.85  |                5 |           0 |            0.27978 |   0.4975  |     0.23331 | 0.97925 | 0.20119 |

## 7. ASR-vs-AUROC Frontier

Figures: `visualizations/adaptive/vs_mu_{grid}.png`, `asr_vs_residual_{grid}.png`.

- **IEEE14**: as mu sweeps 0.0->1.0, peak ASR increases (range 0.157) and PhysBDD AUROC increases (range 0.049). Full trend is non-monotonic in the interior points (see table above) -- not a clean linear trade-off.
- **IEEE39**: as mu sweeps 0.0->1.0, peak ASR decreases (range 0.395) and PhysBDD AUROC increases (range 0.033). Full trend is non-monotonic in the interior points (see table above) -- not a clean linear trade-off.
- **IEEE118**: as mu sweeps 0.0->1.0, peak ASR increases (range 0.550) and PhysBDD AUROC decreases (range 0.149). Full trend is non-monotonic in the interior points (see table above) -- not a clean linear trade-off.

## 8. Physics-Residual Analysis

See `physics_residual` column, Section 6, and `roundwise_{grid}.png` (per-round trajectory, all mu overlaid) -- physics residual is not monotonically decreasing in mu on any grid tested; see Section 11 for the honest reading of this.

## 9. PhysBDD Response

PhysBDD (D1-D4, PFIS, AUROC) is evaluated completely unmodified against every adaptive checkpoint (`attacks/adaptive/adaptive_evaluation.py` reuses `physbdd/d2_strip.py`, `physbdd/pfis.py`, `physbdd/final_evaluation.py` directly; D1/D3 aggregation is re-derived only because the originals hardcode the Phase 4 checkpoint path). `roc_auc` and `PFIS_mean` columns in Section 6 are PhysBDD's direct response to each mu.

## 10. Baseline vs. Adaptive Comparison

Figure: `visualizations/adaptive/clean_vs_baseline_vs_adaptive_{grid}.png` (clean Phase 3 model vs. Phase 4's original attack vs. the mu=1.0 adaptive variant).

## 11. Limitations

- mu sweep is the literal default `[0, 0.001, 0.01, 0.1, 1.0]` from the task spec, not independently re-tuned per grid; the physics-loss-scale gap already documented in Phase 4 (`attacks/threat_model.md`) between IEEE14 and IEEE39/118 may mean this sweep under- or over-shoots the interesting mu range on the larger grids differently than on IEEE14 -- read each grid's own table in Section 6, don't assume the same mu means the same thing across grids.
- D1/D3's per-model scoring is re-derived (not literally imported from `physbdd/d1_residual.py` /`d3_kirchhoff.py`) because those modules hardcode the Phase 4 checkpoint path; the underlying physics (`pinn/physics_loss.py`) and the D2/D4/AUROC machinery are reused verbatim.
- Final-round ASR is ~0 for the baseline (mu=0) on all grids (Phase 4's erosion finding) -- the informative comparisons are peak ASR and the full mu-response curves, not final ASR alone.

## 12. Conclusion

**The adaptive attacker's benefit is grid-dependent -- it is not a universal effect, and mu does not act the same way across grids.** Three distinct outcomes were observed:

- **IEEE14 (backfire):** AUROC *rises* with mu (0.857 -> 0.906) while peak ASR also rises (0.824 -> 0.980). The evasion term makes the attack both stronger AND more visible to PhysBDD -- the worst case for the attacker. `L_evasion` pulls the triggered-sample residual down, but on this grid that pull evidently produces side effects (larger weight-update norm, or a residual pattern that D1/D2/D3 pick up on) that PhysBDD's fused PFIS score responds to more, not less.
- **IEEE39 (no evasion benefit, weak baseline detection):** PhysBDD's AUROC is already much weaker here than on IEEE14 (~0.60 vs ~0.86-0.91 at mu=0) and stays roughly flat and noisy across the whole mu sweep (0.595-0.628, no monotonic trend). Peak ASR is non-monotonic, peaking at mu=0.1 (0.837) and returning to baseline level at mu=1.0 (0.442) -- i.e. more evasion pressure did not sustain a stronger attack here. Mean PFIS does drop noticeably (0.212 -> 0.157 at mu=1.0), but this is not reflected in AUROC, so it is not a validated detection evasion.
- **IEEE118 (real evasion benefit):** This is the one grid where the adaptive attacker actually worked as intended -- AUROC drops from 0.646 (mu=0) to 0.497 (mu=1.0, i.e. indistinguishable from chance), while peak ASR simultaneously rises from 0.35 to 0.75-0.90 for every mu>0 tested. Stronger backdoor and weaker detection at the same time, on the largest grid tested.

Final-round ASR is ~0 for every grid x mu (Phase 4's erosion effect persists regardless of mu), so none of this changes Phase 4's finding that a *sustained* backdoor erodes under continued honest-majority FedAvg -- the adaptive term only ever changes *peak/mid-training* behavior.

Because the effect flips sign between IEEE14 and IEEE118, **do not generalize a single verdict ("adaptive attacks work" or "they don't") across grid sizes.** The result that matters most for the next decision is IEEE118: on the largest, most realistic grid, an attacker aware of a physics-residual detector can reduce that detector's effectiveness to chance level while simultaneously strengthening its attack -- which is precisely the scenario PFIS retuning (Phase 8) would need to address, but only for that regime; retuning against IEEE14's data would target a problem that does not exist there.

## 13. Recommended Next Step

Per instructions: report these results before deciding on Phase 8 (PFIS retuning). Do not proceed to Phase 8 automatically.
