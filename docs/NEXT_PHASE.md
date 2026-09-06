# Next Phase — Manuscript Drafting

Every decision framework is **resolved and frozen**:
- v1-vs-v2 PFIS: PFIS-v1 deployed (`physbdd/pfis_version.py:PFIS_VERSION="v1"`); threshold sweep confirmed the N-1 false-alarm trade-off is structural (`reports/final_certificate/FINAL_CERTIFICATE_REPORT.md`, 41/41 gate).
- Scale-aware IEEE118 remediation: tested and evaluated (`experiments/scale_aware_physbdd/SCALE_AWARE_REPORT.md`, 47/47 gate) — genuine win on IEEE39, decisive failure on IEEE118 (N-1 FPR unrecoverable at any threshold), not deployed.
- Both findings are folded into `reports/FINAL_RESEARCH_REPORT.md` and `reports/PAPER_RESULTS_SUMMARY.md` as additive addenda. No documentation gap remains.

**Research implementation is complete. Experimental evidence is frozen by explicit instruction — no further IEEE118 optimization attempts are in scope.**

## Next action: paper manuscript
Start from `reports/PAPER_RESULTS_SUMMARY.md` (evidence package: abstract candidate, contributions, headline numbers, both addenda) + `reports/FINAL_RESEARCH_REPORT.md` (full 22-section + 2 addenda narrative) + `experiments/scale_aware_physbdd/SCALE_AWARE_REPORT.md` (if more experimental detail is needed than the addendum's 5-point summary). Do not rerun anything to write the paper — every number needed is already in these three files.

## If further implementation work is ever wanted (not started, would need explicit request)
- **D4 root-cause investigation** (Phase 9 measured but didn't explain IEEE118's D4 anti-correlation).
- **Full multi-seed retraining** (Phase 3/4/7) — explicitly deferred throughout; only cheap calibration-layer checks were done.
- **IEEE39-specific scale-aware deployment** — the one genuine positive sub-finding from the scale-aware experiment, not implemented/deployed, would need its own explicit scoping decision (same pattern as Phase 9's IEEE118-specific override).
- Anything that would change Phase 1-10's historical results — off the table per every phase's own constraints.
