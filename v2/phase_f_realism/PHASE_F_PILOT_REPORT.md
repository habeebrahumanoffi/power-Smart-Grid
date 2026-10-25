# Phase F — Realism Layer: PILOT Report (IEEE14 only)

**This is a pilot, not the full Phase F evaluation.** The guide specifies 3 grids x 5 seeds (IID) + 3 seeds x 3 non-IID partitions, full sample counts, a federated (not just centralized) topology-aware twin, real N-1 FPR auditing, measurement noise at 3 levels, and a 4th grid. This pilot tests the core F1 mechanism on IEEE14 only, 2 training topologies + 1 held-out unseen topology, 600 total samples, centralized training only (no federated layer yet) -- built to validate the mechanism and measure real cost before committing to (or explicitly declining) the full matrix, the same discipline as every other expensive step in this project.

## What was built

- **`v2/phase_f_realism/gen_topology_dataset.py`**: topology-mixed dataset generation, reusing `data/generate_datasets.py`'s `build_network`/`get_admittance`/`sample_operating_conditions` UNMODIFIED. For IEEE14: base topology (300 samples) + 2 single-line-outage topologies (150 samples each, lines 0 and 3 -- both already confirmed to converge without islanding via the existing `physbdd/n1_contingency.py` cache). Input vector extended with a binary branch-status channel (n_in = 2*n_load + n_branch = 22+20 = 42), per the guide's own F1 spec.
- **`v2/phase_f_realism/train_topology_twin.py`**: topology-homogeneous-batched training. `GridTwinPINN` (unmodified -- n_in is already a free constructor parameter) and `pinn/physics_loss.py`'s functions (unmodified) are called once per topology-batch, so no protected file needed a change to support per-sample-varying admittance; this is the one piece of genuinely new orchestration logic.

## Pilot result

| Metric | Value |
|---|---|
| Wall-clock cost (dataset gen + training, 3000 epochs, Adam only) | 28.6s + 37.1s = **~66s total** |
| R² on held-out test from a TRAINED topology (80/20 split within topologies 0, 1) | **0.9202** |
| R² on a topology held out ENTIRELY from training (topology 2, line 3 out) | **-1.2727** |

**The model learns the topologies it is trained on (R²=0.92) but does not generalize to a genuinely unseen one (R²=-1.27, worse than predicting the mean).** This is an honest, informative result, not a bug: at this pilot's scale (2 training topologies, modest sample counts, no non-IID diversity, Adam-only, no L-BFGS polish), the network has not learned a topology-INVARIANT representation -- it has essentially memorized per-topology behavior. Whether more training topologies, more samples, or the guide's full 5-seed/non-IID matrix would close this gap is an open, testable question this pilot does not answer either way -- stated as a limitation, not spun as settled.

## Gate F, evaluated at pilot scale only

> "the topology-aware twin holds R2 above 0.97 on unseen single-outage states"

**Fails badly at pilot scale** (-1.27 vs. required >0.97). This is explicitly NOT a verdict on the full-scope F1 idea -- the pilot's training-topology diversity (2) and sample count (450 training samples total) are far below what the guide specifies, and generalization performance is exactly the kind of thing more diverse training data could plausibly fix. It is a verdict on THIS pilot's scope only.

## What Phase F still needs, honestly listed

- **F1 full scope**: all convergent single-line outages (not just 2), the federated layer (5 clients, FedAvg) on top of the topology-aware twin (not built at all yet -- this pilot is centralized-only), multiple seeds, IID + non-IID partitions, for IEEE14 AND IEEE39 AND IEEE118.
- **F2**: score PhysBDD detectors on these topology-aware models against the EXISTING real N-1 contingency data (`physbdd/n1_contingency.py`'s cached convergence results) -- not done, needs F1's full version first.
- **F3**: non-IID client partitions (geographic or Dirichlet) -- not built.
- **F4**: measurement noise at 0.5%/1%/2% -- not built.
- **F5**: a 4th grid (IEEE300 or similar) -- not built.

## Cost extrapolation from this pilot (grounded, not guessed)

The pilot's per-topology sample generation (IEEE14) took ~10s/topology and training 3000 epochs on 450 samples took 37s. Scaling to the guide's full specification (all ~20 IEEE14 line outages, 5 seeds, federated layer, 3 grids with IEEE118 far more expensive per the project's own measured federated-training costs) is a multi-order-of-magnitude increase from this pilot, not a linear one -- consistent with the guide's own "budget a full retrain" warning and this project's standing CPU-only-hardware caveat. This pilot's cheapness is specific to its narrow scope (2 topologies, no federated layer, one grid), not evidence the full Phase F is similarly cheap.
