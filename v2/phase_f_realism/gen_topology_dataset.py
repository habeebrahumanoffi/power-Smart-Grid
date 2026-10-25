"""
v2 Phase F1 -- topology-aware dataset generation, PILOT scope (IEEE14 only,
base topology + 2 single-line-outage topologies, reduced sample counts).

This is explicitly a PILOT/infrastructure-validation step, not the full
F1 retrain the guide specifies (3 grids x 5 seeds IID + 3 seeds x 3 non-IID
partitions, full sample counts) -- that is measured in CPU-days on this
project's confirmed CPU-only hardware. The pilot's purpose is to prove the
mechanism works end to end and measure real wall-clock cost before
committing to (or explicitly declining) the full matrix, the same
discipline already used for every other expensive step in this project
(Phase-B Core's smoke test, Step 2's probe before the full B2/B3 matrix).

Reuses data/generate_datasets.py's build_network/get_admittance/
sample_operating_conditions UNMODIFIED -- that file is not edited. The
topology mix (base + N-1 outages) is new orchestration logic, not new
physics: each topology's admittance is computed by the SAME
get_admittance(net) call already used everywhere else in this project,
just invoked once per topology instead of once per grid.

Branch-status input channel: binary vector of length n_branch (lines +
trafos), 1=in-service, 0=out, appended to the existing 2*n_load load
vector -- exactly the guide's own F1 spec (n_in = 2*n_load + n_branch).

Output: v2/phase_f_realism/data/{grid}_topology_pilot.npz with:
  X (n_samples, 2*n_load + n_branch), y_raw (n_samples, 2*n_bus),
  topology_id (n_samples,), and one G/B pair per topology_id (stacked).

CLI: python v2/phase_f_realism/gen_topology_dataset.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandapower as pp

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from data.generate_datasets import build_network, get_admittance, sample_operating_conditions  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GRID = "ieee14"
SEED = 42
SPREAD = 0.25
N_BASE = 200
N_PER_OUTAGE = 100
# All 15 IEEE14 lines converge when individually removed (verified against
# reports/phase6/ieee14_n1_contingencies.csv: converged=True for all 15).
# Use 12 for training, hold out 3 entirely for the unseen-topology test
# (expanded from the first pilot's 2-train/1-holdout to directly test
# whether more topology diversity closes the generalization gap found
# there -- an open question that pilot explicitly left unanswered).
ALL_OUTAGE_LINES = list(range(15))
HELDOUT_OUTAGE_LINES = [12, 13, 14]
OUTAGE_LINE_IDXS = [i for i in ALL_OUTAGE_LINES if i not in HELDOUT_OUTAGE_LINES]  # 12 training outages


def n_branch_of(net) -> int:
    return len(net.line) + len(net.trafo)


def branch_status_vector(net, outage_line_idx: int | None) -> np.ndarray:
    status = np.ones(n_branch_of(net), dtype=np.float32)
    if outage_line_idx is not None:
        status[outage_line_idx] = 0.0
    return status


def gen_one_topology(topology_id: int, outage_line_idx: int | None, n_samples: int):
    net = build_network(GRID)
    if outage_line_idx is not None:
        net.line.at[outage_line_idx, "in_service"] = False
    pp.runpp(net, numba=False)
    if not net["converged"]:
        raise RuntimeError(f"topology {topology_id} (outage={outage_line_idx}) does not converge at base load")
    G, B = get_admittance(net)
    status_vec = branch_status_vector(net, outage_line_idx)

    rows_X, rows_y = [], []
    for oc, vm, va, *_ in sample_operating_conditions(net, n_samples, SPREAD, SEED + topology_id):
        X_row = np.concatenate([oc, status_vec])  # oc = [p_load, q_load], already 2*n_load
        y_row = np.concatenate([vm, va])
        rows_X.append(X_row)
        rows_y.append(y_row)
    return np.array(rows_X, dtype=np.float32), np.array(rows_y, dtype=np.float32), G, B


def main():
    print(f"[{GRID}] Phase F1 expanded: {len(OUTAGE_LINE_IDXS)} training outages, "
          f"{len(HELDOUT_OUTAGE_LINES)} held-out-entirely outages")
    t0 = time.time()

    all_X, all_y, all_topo = [], [], []
    topo_G, topo_B = {}, {}
    train_topo_ids, heldout_topo_ids = [], []

    X0, y0, G0, B0 = gen_one_topology(0, None, N_BASE)
    all_X.append(X0); all_y.append(y0); all_topo.append(np.zeros(len(X0), dtype=int))
    topo_G[0], topo_B[0] = G0, B0
    train_topo_ids.append(0)
    print(f"  topology 0 (base): {len(X0)} samples")

    next_id = 1
    for line_idx in OUTAGE_LINE_IDXS:
        Xi, yi, Gi, Bi = gen_one_topology(next_id, line_idx, N_PER_OUTAGE)
        all_X.append(Xi); all_y.append(yi); all_topo.append(np.full(len(Xi), next_id, dtype=int))
        topo_G[next_id], topo_B[next_id] = Gi, Bi
        train_topo_ids.append(next_id)
        print(f"  topology {next_id} (line {line_idx} out, TRAIN): {len(Xi)} samples")
        next_id += 1

    for line_idx in HELDOUT_OUTAGE_LINES:
        Xi, yi, Gi, Bi = gen_one_topology(next_id, line_idx, N_PER_OUTAGE)
        all_X.append(Xi); all_y.append(yi); all_topo.append(np.full(len(Xi), next_id, dtype=int))
        topo_G[next_id], topo_B[next_id] = Gi, Bi
        heldout_topo_ids.append(next_id)
        print(f"  topology {next_id} (line {line_idx} out, HELD OUT): {len(Xi)} samples")
        next_id += 1

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    topo = np.concatenate(all_topo, axis=0)

    n_topo = len(topo_G)
    G_stack = np.stack([topo_G[i] for i in range(n_topo)])
    B_stack = np.stack([topo_B[i] for i in range(n_topo)])

    np.savez_compressed(
        OUT_DIR / f"{GRID}_topology_expanded.npz",
        X=X, y_raw=y, topology_id=topo, G_stack=G_stack, B_stack=B_stack,
        outage_line_idxs=np.array(OUTAGE_LINE_IDXS),
        train_topo_ids=np.array(train_topo_ids), heldout_topo_ids=np.array(heldout_topo_ids),
    )
    print(f"[{GRID}] done: {len(X)} total samples, {n_topo} topologies, "
          f"n_in={X.shape[1]} (was {X.shape[1] - n_branch_of(build_network(GRID))} without branch-status), "
          f"wall_time={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
