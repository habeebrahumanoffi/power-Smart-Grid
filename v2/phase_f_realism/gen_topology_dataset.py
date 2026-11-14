"""
v2 Phase F1 -- topology-aware dataset generation, generalized across all 3
grids (originally IEEE14-only; extended to IEEE39/IEEE118 to complete
Phase F's cross-grid requirement). Bounded scope throughout (not the
guide's full "every convergent outage x 5 seeds" spec) -- training-outage
and sample counts are reduced per grid, more aggressively for IEEE118
given its confirmed higher per-sample cost, to keep this tractable on
CPU-only hardware while still producing a genuine, non-trivial topology
population per grid.

Reuses data/generate_datasets.py's build_network/get_admittance/
sample_operating_conditions UNMODIFIED. Branch-status input channel
(binary, length n_branch) appended to the existing 2*n_load vector, per
the guide's F1 spec.

All lines for all 3 grids are already confirmed convergent when
individually removed (reports/phase6/{grid}_n1_contingencies.csv:
converged=True for all 15/35/175 lines respectively).

CLI: python v2/phase_f_realism/gen_topology_dataset.py --grid ieee39
"""
import argparse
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

SEED = 42
SPREAD = 0.25

# Per-grid scope: (n_base, n_per_outage, train_line_idxs, heldout_line_idxs).
# IEEE14: full scope already run (12 train / 3 heldout, 100 samples/topology).
# IEEE39/IEEE118: fewer topologies and smaller per-topology sample counts,
# bounded deliberately given IEEE118's confirmed much higher per-sample
# cost -- stated as a scope choice, not an oversight.
GRID_SCOPE = {
    "ieee14": dict(n_base=200, n_per_outage=100,
                   train_lines=[i for i in range(15) if i not in (12, 13, 14)],
                   heldout_lines=[12, 13, 14]),
    "ieee39": dict(n_base=150, n_per_outage=80,
                   train_lines=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                   heldout_lines=[10, 11, 12]),
    "ieee118": dict(n_base=100, n_per_outage=50,
                     train_lines=[0, 1, 2, 3, 4, 5],
                     heldout_lines=[8, 9, 10]),
}
# NOTE: lines 6/7 (positional index in net.line, NOT the raw branch.csv row)
# were the original heldout_lines[0:2] but each isolates a bus into its own
# unsupplied island -- pandapower's power flow for the REST of the network
# still reports converged=True (so Phase 6's N-1 "all lines convergent"
# check does not catch this), but the isolated bus is silently dropped from
# net._ppc["internal"]["Ybus"], so get_admittance()'s (n_bus, n_bus) shape
# assumption breaks (IndexError). Found by a full 175-line sweep comparing
# get_admittance()'s returned shape against n_bus for every single-line
# outage; 7/175 lines isolate a bus this way ([6, 7, 104, 123, 165, 166,
# 172]), not just 6/7 -- stay within train_lines=[0..5]/heldout_lines=
# [8,9,10] (all confirmed bus-preserving) rather than extending this scope
# without re-running that sweep.


def n_branch_of(net) -> int:
    return len(net.line) + len(net.trafo)


def branch_status_vector(net, outage_line_idx: int | None) -> np.ndarray:
    status = np.ones(n_branch_of(net), dtype=np.float32)
    if outage_line_idx is not None:
        status[outage_line_idx] = 0.0
    return status


def gen_one_topology(grid: str, topology_id: int, outage_line_idx: int | None, n_samples: int):
    net = build_network(grid)
    if outage_line_idx is not None:
        net.line.at[outage_line_idx, "in_service"] = False
    pp.runpp(net, numba=False)
    if not net["converged"]:
        raise RuntimeError(f"topology {topology_id} (outage={outage_line_idx}) does not converge at base load")
    G, B = get_admittance(net)
    status_vec = branch_status_vector(net, outage_line_idx)

    rows_X, rows_y = [], []
    for oc, vm, va, *_ in sample_operating_conditions(net, n_samples, SPREAD, SEED + topology_id):
        X_row = np.concatenate([oc, status_vec])
        y_row = np.concatenate([vm, va])
        rows_X.append(X_row)
        rows_y.append(y_row)
    return np.array(rows_X, dtype=np.float32), np.array(rows_y, dtype=np.float32), G, B


def main(grid: str):
    scope = GRID_SCOPE[grid]
    print(f"[{grid}] Phase F1: {len(scope['train_lines'])} training outages, "
          f"{len(scope['heldout_lines'])} held-out-entirely outages")
    t0 = time.time()

    all_X, all_y, all_topo = [], [], []
    topo_G, topo_B = {}, {}
    train_topo_ids, heldout_topo_ids = [], []

    X0, y0, G0, B0 = gen_one_topology(grid, 0, None, scope["n_base"])
    all_X.append(X0); all_y.append(y0); all_topo.append(np.zeros(len(X0), dtype=int))
    topo_G[0], topo_B[0] = G0, B0
    train_topo_ids.append(0)
    print(f"  topology 0 (base): {len(X0)} samples")

    next_id = 1
    for line_idx in scope["train_lines"]:
        Xi, yi, Gi, Bi = gen_one_topology(grid, next_id, line_idx, scope["n_per_outage"])
        all_X.append(Xi); all_y.append(yi); all_topo.append(np.full(len(Xi), next_id, dtype=int))
        topo_G[next_id], topo_B[next_id] = Gi, Bi
        train_topo_ids.append(next_id)
        print(f"  topology {next_id} (line {line_idx} out, TRAIN): {len(Xi)} samples")
        next_id += 1

    for line_idx in scope["heldout_lines"]:
        Xi, yi, Gi, Bi = gen_one_topology(grid, next_id, line_idx, scope["n_per_outage"])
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
        OUT_DIR / f"{grid}_topology_expanded.npz",
        X=X, y_raw=y, topology_id=topo, G_stack=G_stack, B_stack=B_stack,
        train_topo_ids=np.array(train_topo_ids), heldout_topo_ids=np.array(heldout_topo_ids),
    )
    print(f"[{grid}] done: {len(X)} total samples, {n_topo} topologies, "
          f"n_in={X.shape[1]}, wall_time={time.time()-t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True, choices=list(GRID_SCOPE.keys()))
    args = ap.parse_args()
    main(args.grid)
