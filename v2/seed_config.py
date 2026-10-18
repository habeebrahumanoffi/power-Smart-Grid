"""
v2 Phase A1 -- seed externalization.

Per the v2 guide: training-run seeds should be configurable via environment
variable for future multi-seed experiments (Phase G's 5-seed requirement),
while the DATA-GENERATION seed must stay fixed, separately, so seed variance
and data variance are never confounded.

This module is deliberately additive-only and does NOT modify
`data/generate_datasets.py`, `federated/training/federated_trainer.py`, or
`attacks/attack_pipeline.py` -- all three are on this project's explicit
do-not-modify list (see docs/SESSION_HANDOVER.md Constraints). Those files'
own internal `SEED = 42` constants are untouched; this module provides the
seed value NEW v2 experiment scripts should use for their own
`torch.manual_seed()`/`np.random.seed()` calls, which is sufficient because
(verified before writing this): experiment drivers under experiments/ and
v2/ import FED_CONFIG/cosine_lr/etc. from federated_trainer.py as values,
never its SEED constant, and define their own independent SEED already --
exactly the pattern this module generalizes.
"""
import os

TRAIN_SEED = int(os.environ.get("PHYSBDD_SEED", 42))
DATA_SEED = int(os.environ.get("PHYSBDD_DATA_SEED", 42))

if DATA_SEED != 42:
    raise ValueError(
        "PHYSBDD_DATA_SEED must stay 42 -- the dataset (data/processed/*/splits/pinn.npz) "
        "was generated once under SEED=42 and is reused, unregenerated, by every phase of "
        "this project. Changing it here would silently desynchronize this run from every "
        "other phase's clean reference model, which the adversarial-scar audit's "
        "operating-condition-identity check depends on. If you genuinely need a different "
        "dataset seed, that requires regenerating data/processed/ for every grid and is a "
        "separate, much larger decision than a training-seed sweep."
    )
