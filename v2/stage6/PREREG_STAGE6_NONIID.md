# Stage 6.2 pre-registration — Phase C defenses under non-IID client data. Written 2026-12-09, before any rerun.

## What this is

Objective 2 ("federation costs little") and the roadmap's item 6.2 ask whether Stage 4's defense results (7 defenses x 3 grids, IID
client shards) hold up once clients no longer see statistically identical slices of the operating-condition space. All of Stage
2-5's federated training used `federated/clients/dataset_partition.py:partition_iid` — a uniformly random shard per client. This
reruns the same attack/defense matrix with two non-IID client splits instead, and reports the gap.

## Partition schemes (new code: `federated/clients/dataset_partition.py`)

- **Dirichlet, alpha in {0.5, 5}**: the standard Hsu et al. (2019) label-skew recipe, adapted to this regression task because there
  is no natural discrete class. An aggregate-load-level proxy (row sum of the standardized per-bus P/Q input, monotonic in how
  heavily loaded that operating condition is) is binned into deciles; each decile's rows are then split across the 5 clients by
  proportions drawn from Dir(alpha x 1). alpha=0.5 is strongly skewed (clients specialize in different load levels); alpha=5 is
  close to IID (a sanity check that the recipe degenerates correctly).
- **Geographic**: buses are grouped into 5 electrical zones by spectral clustering of the admittance graph (`|Y|` as the affinity
  matrix) -- lat/long coordinates exist for IEEE14/39/300 in pandapower's built-in nets but NOT for IEEE118 (hand-built from raw
  MATPOWER CSVs with no geo field), so graph distance stands in for physical distance everywhere, consistently. Each sample is then
  assigned to the client whose zone shows the largest RELATIVE load swing from its own baseline in that sample, via a seeded
  temperature-softened categorical draw (not a hard argmax) so no client's shard is empty or near-empty.
- Validated before running anything real: `python federated/clients/dataset_partition.py` prints shard sizes for all 3 grids x all
  4 schemes (iid, dirichlet0.5, dirichlet5, geographic) -- confirmed no empty/near-empty client shard on any grid (worst case
  IEEE14 geographic: 1255 vs ~230, a 5.5x skew, still every client has a usable training set).

## Design, fixed

- Grids: IEEE14, IEEE39, IEEE118 (not IEEE300 -- 6.2 and 6.4 are independent roadmap items; IEEE300 has no attack/defense
  pipeline wired up, only a centralized twin).
- Defenses: the same 7 as Stage 4 (`trimmed_mean`, `multi_krum`, `krum`, `coordinate_median`, `norm_clip_noise`, `flame`,
  `foolsgold`).
- Attack: each grid's existing representative durable attack, UNCHANGED from Stage 4 (`GRID_ATTACK` in `run_phase_c.py`: IEEE14
  B5+B3 self-projected offset 0.01; IEEE39/118 B5 alone offset 0.03). Only the client data partition changes.
- n=1 per (grid, defense, partition) cell, same convention as Stage 4 (no seed sweep) -- 7 x 3 x 2 Dirichlet alphas + 7 x 3
  geographic = 63 new runs, tagged `{grid}nid{0.5,5,geo}_{defense}` so the original IID runs are untouched.
- Resume-safe the same way as every other long job here (round-10 checkpoints, same thread-count-must-match rule); launched via
  `run_phase_c.py --partition {dirichlet0.5,dirichlet5,geographic}`.

## Fixed report

Per (grid, defense): ASR with the clean-model baseline (`v2/common/asr_audit.py`, unchanged), final-round delta-R2 against the
clean model, and whether the defense still reduces the attack to ~0 (Stage 4's finding) under each partition scheme. The headline
number is the **gap**: for each defense, does its Stage-4 IID verdict ("reduces ASR to 0.000") still hold under Dirichlet 0.5 /
Dirichlet 5 / geographic, and if not, by how much does ASR rise. No new pass/fail gate is pre-declared -- Gate C already FAILS
under IID (every defense suppresses the attack; no attack survives every defense); this is reported as a measured robustness
check of that finding under distribution shift at the client level, not a new gate.
