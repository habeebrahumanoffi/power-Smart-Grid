# Phase 5.7 — Integrity Certificate

Aggregates PFIS (Phase 5.6) into a model-level decision: TRUSTED /
SUSPICIOUS / POISONED. Input is PFIS only, no new detector computation, no
retraining. Decision rule: `flagged_rate = P(PFIS > tau)` over ALL test
samples (not split by trigger — an operator wouldn't know that split in
deployment); `TRUSTED` if `<8%`, `POISONED` if `>=12%` AND D4 found a
coherent recovered region, else `SUSPICIOUS`.

## Results

| Grid | Status | Flagged rate | D4 coherent region | tau |
|---|---|---|---|---|
| IEEE14 | **SUSPICIOUS** | 10.2% | Yes | 0.486 |
| IEEE39 | TRUSTED | 5.6% | Yes | 0.451 |
| IEEE118 | TRUSTED | 5.3% | No | 0.416 |

Certificates: `reports/phase5/{grid}_certificate.json`. Dashboard: `visualizations/physbdd/certificate_dashboard.png`.

## Observations
- **No grid reaches a confident POISONED verdict** — including IEEE14, PhysBDD's strongest case throughout D1-D4. This is an honest consequence, not a detector failure: Phase 4's own finding was that the backdoor erodes to ~0 final-round ASR on all three grids, so the final deployed checkpoint genuinely carries only a partial, not a fully persistent, backdoor footprint. A certificate system that confidently shouted POISONED here would be overclaiming relative to what the model's actual final-round behavior supports.
- **IEEE14's SUSPICIOUS verdict is the right call**: real signal exists (D1-D4 all show it, Section reports), strong enough to clear the TRUSTED bar but not the POISONED bar — exactly the "flag for manual review" case the three-tier design exists for.
- IEEE39/118 certify TRUSTED, consistent with their weak D1-D4 signal throughout — the honest interpretation, not a false negative, given how little backdoor survived to the final checkpoint on those grids.
- This result is a direct, traceable consequence of Phase 4's erosion finding propagating through D1->D2->D3->D4->PFIS->Certificate — every stage of PhysBDD was tested against the SAME poisoned models, and the certificate's caution matches what those models actually still contain.

## Validation
✓ Certificate reads only PFIS + D4 outputs, no retraining. ✓ Three-tier decision computed identically across grids (no per-grid threshold tuning to force an outcome). ✓ Dashboard figure generated. Stopping per Phase 5.7 scope — final BDD-vs-PhysBDD evaluation not implemented here.
