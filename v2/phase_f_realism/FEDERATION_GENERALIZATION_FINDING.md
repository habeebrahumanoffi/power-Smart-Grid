# Phase F1 — Federation's Effect on Unseen-Topology Generalization

## The question

The first federated run (150 rounds x 10 local epochs = 1500 total local-epoch-equivalents) showed unseen-topology R² collapsing to -0.385, far below the centralized twin's +0.58 (13 training topologies, 4000 epochs). Before accepting "federation hurts generalization" as a finding, the obvious confound was checked: the federated run had a much smaller total training budget (1500 vs 4000 epoch-equivalents) AND a faster-decaying LR schedule (cosine over 150 steps vs 4000) -- an unfair comparison, not necessarily a federation-specific effect.

## The matched-budget test

Reran with ROUNDS=400 (400 x 10 = 4000 total local-epoch-equivalents, matching the centralized run exactly).

| Config | Train budget (epoch-equiv) | R²(within-topology) | R²(unseen, pooled) | R² per unseen topology (13/14/15) |
|---|---|---|---|---|
| Centralized, 13 training topologies | 4000 | 0.9107 | **0.5783** | 0.696 / 0.512 / 0.467 |
| Federated, 150 rounds x 10 local | 1500 | 0.8429 | **-0.385** | (not broken out) |
| Federated, 400 rounds x 10 local (matched) | 4000 | 0.8942 | **0.0262** | 0.219 / -0.217 / -0.039 |

## Interpretation

**Most of the original gap was a training-budget artifact, not purely a federation effect**: matching the epoch-equivalent budget recovers within-topology R² almost fully (0.894 vs 0.911, a 0.017 gap) and turns unseen-topology R² from strongly negative (-0.385) to mildly positive (0.026) -- a large real improvement.

**But a substantial, genuine federation-specific penalty remains**: even at matched budget, federated unseen-topology R² (0.026) is far below centralized's (0.578) -- a 0.55 gap that is NOT explained by training budget alone, since within-topology performance is nearly matched (0.894 vs 0.911) while unseen-topology performance is not. One topology (13) stays positive (0.22) while two (14, 15) go slightly negative -- inconsistent, not uniformly bad, suggesting the effect is real but not catastrophic at this scale.

**A plausible mechanism, not yet verified**: FedAvg averages 5 clients' locally-updated weights each round. Each client's local shard is a small, IID-over-samples mix of ~13 topologies (~17 samples/topology/client) -- each client's local gradient steps on any one topology are based on very few samples, and the subsequent averaging step may wash out the fine-grained, topology-interpolating representation that centralized training (which sees ALL topologies' full gradient signal every epoch, never averaged away) can build more directly. This is a hypothesis, not confirmed -- testing it would mean comparing against e.g. a topology-stratified client partition (each client gets full-sample-count access to a subset of topologies, not an IID sample mix), which was not done here.

## What this means for Phase F

Phase F1's full specification explicitly requires federated training (not centralized) for the topology-aware twin. This finding says: **federation is not free for this specific generalization property**, even controlling for training budget. Any claim that a topology-aware twin generalizes to unseen outages must be measured on the ACTUAL federated artifact, not a centralized proxy -- the two give meaningfully different answers here (0.578 vs 0.026), and using the centralized number would overstate what the eventual deployed (federated) system actually achieves.
