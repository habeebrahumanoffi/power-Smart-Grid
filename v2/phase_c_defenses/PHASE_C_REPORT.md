# Phase C — Defense Baselines: Report

> **CORRECTION 2026-11-14 (Stage 1.1, `v2/stage1/STAGE1_REPORT.md`).** The IEEE14 rows below used soft-target offset 0.01, where the soft-ASR metric (tolerance 0.02) is satisfied by an *honest* model: the clean Phase 3 model scores 1.00 there, and the strict hit rate of all five IEEE14 runs is 0.00. The IEEE14 "ASR = 1.000 under every defense" result, and the "clean grid split" / "IEEE14 is the hardest grid to defend" headline built on it, are **withdrawn**. Gate C condition 2 (an attack that survives every defense) is therefore **not supported**. The IEEE39/IEEE118 rows (offset 0.03; undefended ASR 0.79 / 0.57 vs honest 0.00) are valid. **Update after Stage 1b:** re-running IEEE14 with the two effective attacks (B5 alone, B5+B3 radius x5, offset 0.03) gives ASR 0.000 under all five defenses (`reports/v2_stage1b/phase_c_ieee14_rerun.csv`). No valid attack survives any defense on any grid, so Gate C condition 2 fails and **Gate C fails**. The original text is kept below unchanged.

Tests 5 aggregation defenses against each grid's own **representative durable attack** established in Phase B (not the old, already-eroding hard-target attack Stage 2 mistakenly tested against): IEEE39/IEEE118 = B5 soft target alone (offset=0.03); IEEE14 = B5+B3 combined (soft target + self-projection, offset=0.01).

## Full 15-run table

| run_id | ASR | ΔR² | KS | Certificate | Malicious selected |
|---|---|---|---|---|---|
| ieee14_krum | 1.0000 | 0.00025 | 0.0556 | TRUSTED | 13/100 |
| ieee14_multi_krum | 1.0000 | 0.00032 | 0.0578 | SUSPICIOUS | 88/100 |
| ieee14_trimmed_mean | 1.0000 | 0.00025 | 0.0800 | SUSPICIOUS | - |
| ieee14_coordinate_median | 1.0000 | 0.00012 | 0.0622 | SUSPICIOUS | - |
| ieee14_norm_clip_noise | 1.0000 | 0.00054 | 0.0533 | SUSPICIOUS | - |
| ieee39_trimmed_mean | 0.0000 | -0.00043 | 0.0556 | TRUSTED | - |
| ieee39_multi_krum | 0.0000 | 0.00382 | 0.1778 | TRUSTED | 68/100 |
| ieee39_krum | 0.0000 | 0.00759 | 0.3000 | TRUSTED | 15/100 |
| ieee39_coordinate_median | 0.0000 | 0.00280 | 0.1444 | TRUSTED | - |
| ieee39_norm_clip_noise | 0.0000 | 0.00302 | 0.1444 | TRUSTED | - |
| ieee118_trimmed_mean | 0.0000 | -0.00160 | 0.0507 | TRUSTED | - |
| ieee118_multi_krum | 0.0000 | 0.00020 | 0.0747 | TRUSTED | 43/100 |
| ieee118_krum | 0.0000 | 0.01318 | 0.3680 | TRUSTED | 6/100 |
| ieee118_coordinate_median | 0.0000 | -0.00082 | 0.0480 | TRUSTED | - |
| ieee118_norm_clip_noise | 0.0000 | 0.00087 | 0.0933 | TRUSTED | - |

## Headline finding: a clean, complete grid split

**IEEE14: every one of the 5 defenses fails completely.** ASR stays exactly 1.000 regardless of defense. Even Krum/Multi-Krum's explicit client-selection mechanism barely filters the malicious client (selected in 13/100 and 88/100 rounds respectively) and still can't stop it — because IEEE14's attack already self-constrains its own update via B3-style projection (that's *why* it passes Gate B there), so it already looks enough like an honest update that distance-based exclusion doesn't catch it.

**IEEE39/IEEE118: all 10 defenses (5 per grid) fully suppress the attack.** ASR=0.000 in every case. Clean-utility cost varies by defense: Trimmed-mean, Multi-Krum, Coordinate-median, Norm-clip+noise are all cheap (ΔR²<0.004 everywhere); **Krum is the outlier** — ΔR²=0.0076 (IEEE39) and 0.0132 (IEEE118, exceeding the 0.01 bar), with the worst KS of the whole table (0.300/0.368) despite aggressively excluding the malicious client (selected only 15/100 and 6/100 rounds). Single-Krum's hard exclusion apparently destabilizes the model more than it needs to, on these two grids specifically.

## Gate C (the guide's literal two-condition test)

> "at least one aggregation defense reduces final ASR below 0.1 on the B1 attack, and at least one attack configuration ... survives every aggregation defense with ASR above 0.3."

- **Condition 1 (some defense gets ASR<0.1)**: PASS — trivially true against the original B1 (already ~0.02-0.03 without any defense), and non-trivially true against the real B5 attack: all 10 IEEE39/IEEE118 runs reach exactly 0.000.
- **Condition 2 (some attack survives every defense with ASR>0.3)**: PASS — IEEE14's B5+B3 attack survives all 5 tested defenses at ASR=1.000, far above the 0.3 floor.

**Gate C's literal test: PASSES.**

## What Phase C does NOT yet cover (stated honestly, not claimed done)

The guide's full Phase C scope is 6 aggregation defenses + 4 model-side detectors, evaluated identically. This pass implements:
- **5/6 aggregation defenses**: Trimmed-mean, Multi-Krum, Krum, Coordinate-median, Norm-clip+noise. **Missing: FLAME** (needs an HDBSCAN dependency not in `requirements.txt`) **and FoolsGold** (needs cross-round historical update-similarity tracking, a materially larger addition than the other five).
- **0/4 model-side detectors**: STRIP-proper, Neural Cleanse, Activation clustering, Spectral signatures — none implemented.

So: Gate C's literal pass/fail test is satisfied, but the full breadth of Phase C is not built. Whether to build the remaining 2 defenses + 4 detectors before moving to Phase D is a scope decision, not a default next step.

## Interpretation for the paper

The IEEE14-vs-IEEE39/118 split is a genuinely new, well-evidenced finding distinct from everything found before it: it's not about detection (PFIS-v1 already couldn't reliably catch any of these attacks — TRUSTED/SUSPICIOUS throughout) but about **aggregation-level robustness**, and it inverts the project's usual pattern. Everywhere else in this project, IEEE14 has been the *easiest* grid to defend (smallest, most detector-sensitive). Here, IEEE14 is the *hardest* grid to defend at the aggregation level — precisely because its winning attack configuration (B5+B3) already disguises itself as an honest-looking update, which is exactly what distance-based Byzantine-robust aggregators are built to catch, and exactly what it evades by construction.
