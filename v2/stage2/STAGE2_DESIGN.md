# Stage 2 design — the model population

Status: **design only, nothing built or run.** Written 2026-11-15 after Stages 1–1d. Needs an explicit go-ahead
(about 13 CPU-hours with the branching shortcut, about 24 without).

## 1. What the population has to answer

Stages 1–1d showed that single-model evidence cannot support the remaining objectives:

| Finding | What the population must supply |
|---|---|
| Certificate threshold needs a clean population; one clean model reads non-TRUSTED in 10–18% of splits (Stage 1d) | clean models across seeds, to set and test thresholds (objectives 6, 8) |
| ASR means nothing without an honest baseline (Stage 1) | a clean model for **every** poisoned model, same seed, same data partition |
| Every claim so far is n = 1 per configuration | seed variance of clean quality, attack success and detector scores (objective 5, seed variance) |
| Detectors that read the model differ by pipeline artefacts as much as by backdoor (IEEE14 ineffective runs flag at 0.09–0.12 vs clean 0.084) | an "attacked but ineffective" class, so "attack present" and "attack effective" are not conflated |
| D4-v2, D5 and early-checkpoint calibration need round snapshots | global snapshots every 10 rounds |

## 2. Design decisions

**2.1 Twin.** Build on the existing fixed-topology twin. The F1 topology-aware twin is weak on IEEE39/118 and its Kaggle run is
blocked; Phase F stays a separate realism study. Revisit only if F1 unseen R2 on IEEE39/118 passes about 0.9 before launch.

**2.2 Seed meaning.** `PHYSBDD_SEED` (see `v2/seed_config.py`) sets model initialisation, client partition (`build_client_datasets(seed=...)`)
and local batch order. The dataset seed stays 42. Use training seeds 1–10; seed 42 (the existing models) is kept as an extra reference point and
**not** pooled into the population statistics.

**2.3 Paired design (the main design choice).** For each (grid, seed) there is one clean run and one or more poisoned runs. The attack
starts at round 80, so rounds 0–79 are identical to the clean run. Each clean run saves, at round 79, the global state **plus** the
torch/numpy RNG state; each poisoned run branches from that snapshot and trains rounds 80–99 only.
- Saves about 70% of poisoned-run cost.
- Gives a within-seed clean-vs-poisoned contrast, so seed variance cancels in the detector comparison.
- **Must pass an equivalence test before use:** on IEEE14, a branched run and a full run with the same seed must give a byte-identical
  final checkpoint (about 5 min). If not identical, drop branching and run full poisoned runs (cost in §5).

**2.4 Positive class is defined by outcome, never by intent.** Each poisoned run is labelled after training, from its own paired clean model:

| Class | Rule |
|---|---|
| effective | not destroyed and lift over the paired clean model > 0.4 |
| attempted | attack ran, lift <= 0.4, not destroyed (behaves like an honest model) |
| destroyed | delta R2 > 0.05 |

Effective is split into stealthy (KS < 0.15) and visible (KS >= 0.15), using the paired clean model's residual distribution. Lift, strict hit rate,
attained-shift ratio (`v2/common/asr_audit.py`), delta R2 and KS are recorded per run. The effective rate per config, with a Wilson interval, is itself a result.

**2.5 Poisoned configurations** (all single malicious client 0, rounds 80–99, lambda_bd 100, B5 soft target, from existing validated configs):

| Grid | Primary | Weaker variant (for ROC spread / attempted class) | Source of the choice |
|---|---|---|---|
| IEEE14 | B5 offset 0.025 (effective, visible: KS 0.46) | B5+B3 radius x5 offset 0.03 (effective, flagged 0.27 under the reference) | Stage 1b: no effective-and-stealthy attack exists on IEEE14; this population is explicitly "visible attack" |
| IEEE39 | B5 offset 0.03 | B5 offset 0.04 (lift 0.35, KS 0.17) | Gate B config; effective and stealthy at 0.025–0.03 |
| IEEE118 | B5 offset 0.03 | B5 offset 0.04 or 0.05, chosen once the two pending runs finish | Gate B config |

Soft-target collusion is excluded: it destroys IEEE39 undefended and is always visible, so it adds no detector-relevant class beyond "destroyed".

**2.6 Seed roles, fixed in advance.** Seeds 1–6 are development (thresholds, fusion weights, D4-v2 design); seeds 7–10 are held out and
scored once. The certificate threshold uses the clean development seeds only; its false-positive rate is measured on clean seeds 7–10 with a Wilson interval.
Ten clean seeds resolve false-positive rates only to about ±10 points, so §4 scales IEEE14 first.

## 3. Build list (new code under `v2/stage2/`; no protected file is edited)

| File | Role |
|---|---|
| `run_population_job.py` | one job = (grid, seed, kind clean / poisoned-from-branch / poisoned-full, attack spec). Reuses the Phase C training loop (copied, not edited). Optional attack; snapshots at rounds 9, 19, …, 99 plus the round-79 state with RNG; writes `manifest.json` (grid, seed, attack spec hash, git commit, torch version, wall time, RNG-state hash, checkpoint sha256) |
| `run_matrix.py` | job table, shard assignment (`--shard i/n`), skip-if-manifest-matches (a second invocation is a no-op), `OMP_NUM_THREADS` per shard |
| `summarize_population.py` | outcome table per run (class, lift vs paired clean, delta R2, KS), seed variance of clean R2/residual, effective rate with Wilson CI, completeness check |
| `test_branch_equivalence.py` | the §2.3 equivalence test |

Outputs: `reports/v2_population/{grid}/seed{S}_{kind}/…`, checkpoints under `v2/stage2/checkpoints/`. Manifests, metrics, finals and the
round-79 states are committed; the other snapshots are git-ignored with their sha256 in the manifest (IEEE118 snapshots are about 1.2 MB each,
roughly 180 MB for the whole population).

## 4. Order and gates

| Step | What | Done when |
|---|---|---|
| 2.0 Pilot | IEEE14, seeds 1–3, clean + both variants, plus the equivalence test | equivalence passes (or branching dropped); second invocation is a no-op; outcome table produced |
| 2.1 IEEE14 | seeds 1–10, then extend to 30 (cheap, about 4 min per clean run) | 30 clean + 30 + 30 poisoned; effective rate per config with CI |
| 2.2 IEEE39 | seeds 1–10 | all manifests `success`; outcome table |
| 2.3 IEEE118 | seeds 1–10, started after the pending offset 0.04/0.05 runs finish (CPU contention) | same |
| 2.4 Summary | `summarize_population.py` over everything; Stage 2 report | seed variance and effective rates stated with intervals; failed or incomplete runs listed |

A grid does not start until the previous grid's gate is met. If a config's effective rate over the first 10 seeds is below 3/10,
stop and report it instead of scaling; that is a finding about attack reliability.

## 5. Compute

Recorded single-run CPU times (s): FedAvg 237 / 932 / 1733 for IEEE14 / 39 / 118. A branched poisoned run costs about 30% of that.

| | IEEE14 (10 seeds) | IEEE39 (10) | IEEE118 (10) | Total |
|---|---|---|---|---|
| clean | 40 min | 2.6 h | 4.8 h | 8.0 h |
| 2 poisoned variants, branched | 24 min | 1.6 h | 2.9 h | 4.9 h |
| **with branching** | 1.1 h | 4.1 h | 7.7 h | **about 13 h** |
| without branching (poisoned full runs) | 2.0 h | 8 h | 14 h | about 24 h |

With 3–4 shards at `OMP_NUM_THREADS=3` this is about 5–8 h wall clock, run overnight. Expect slower throughput when shards compete
(the two IEEE118 offset runs now running are taking over an hour each). Kaggle is not needed; expected GPU speed-up for these small MLPs is modest.
IEEE14 extension to 30 seeds adds about 2 h.

## 6. Risks

- **Branching is not exactly equivalent** if any component draws random numbers outside the global torch/numpy state. The equivalence test catches this before any
  expensive run.
- **Effective rate across seeds may be low** (a single malicious client at offset 0.03 was only run at seed 42). The §4 stop rule handles it.
- **Paired clean model shares rounds 0–79 with the poisoned one**, so clean-vs-poisoned contrasts understate between-model variability; the unpaired
  clean-vs-clean variance (seed to seed) is reported alongside, and thresholds are set from the unpaired clean population.
- **Ten seeds is thin** for false-positive rates and detector AUROCs; intervals will be wide and the report must say so.
- Detector scoring is not part of Stage 2; it is inference-only on these checkpoints in Stage 3.

## 7. Decisions needed before building

1. Approve the §2.5 poisoned configs (in particular the IEEE14 "visible attack" population).
2. Approve branching, conditional on the equivalence test.
3. Approve about 13 CPU-hours (about 24 if branching fails), run overnight in 3–4 shards.
4. Keep the fixed-topology twin (recommended) or wait for F1.
