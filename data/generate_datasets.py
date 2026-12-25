"""
Operating-condition dataset generator for IEEE 14 / 39 / 118-bus systems.

For each grid, thousands of operating conditions (bus load vectors) are sampled
around the standard base case, solved with pandapower's Newton-Raphson AC power
flow, and the converged (load -> state) pairs are stored together with the bus
admittance matrix needed for the physics-residual loss (see pinn/physics_loss.py).

Grids:
    IEEE 14-bus   -> pandapower.networks.case14()      (built-in benchmark)
    IEEE 39-bus   -> pandapower.networks.case39()       (built-in benchmark, New England)
    IEEE 118-bus  -> data/raw/ieee118/{bus,branch,generator}.csv (MATPOWER-format,
                      provided dataset, converted via pandapower's pypower importer)
    IEEE 300-bus  -> pandapower.networks.case300()     (built-in benchmark; Stage 6.4)

Non-convergent draws are discarded, not imputed.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as nw
from pandapower.converter.pypower.from_ppc import from_ppc

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

SEED = 42
SPREAD = 0.25          # relative Gaussian spread applied to each load's P and Q independently
N_SAMPLES = {
    "ieee14": 3000,
    "ieee39": 3000,
    "ieee118": 2500,
    # Stage 6.4 retune (2026-12-25): 2500 gave a train/output-dim ratio of
    # only ~3.0 (IEEE300 has 600 output dims, vs IEEE118's 236), well below
    # every other grid's ratio (IEEE118 ~7.65, IEEE39 ~28, IEEE14 ~77) --
    # the likely cause of the twin's 0.53 R^2. 6500 targets a ~7.8 ratio,
    # matching IEEE118's own (successful) ratio.
    "ieee300": 6500,
}


def build_ieee118_net() -> pp.pandapowerNet:
    bus = pd.read_csv(RAW_DIR / "ieee118" / "bus.csv")
    branch = pd.read_csv(RAW_DIR / "ieee118" / "branch.csv")
    gen = pd.read_csv(RAW_DIR / "ieee118" / "generator.csv")
    ppc = {
        "version": "2",
        "baseMVA": 100.0,
        "bus": bus.to_numpy(dtype=float),
        "branch": branch.to_numpy(dtype=float),
        "gen": gen.to_numpy(dtype=float),
    }
    return from_ppc(ppc, f_hz=60)


def build_network(grid: str) -> pp.pandapowerNet:
    if grid == "ieee14":
        return nw.case14()
    if grid == "ieee39":
        return nw.case39()
    if grid == "ieee118":
        return build_ieee118_net()
    if grid == "ieee300":
        return nw.case300()
    raise ValueError(f"unknown grid '{grid}'")


def get_admittance(net: pp.pandapowerNet) -> tuple[np.ndarray, np.ndarray]:
    """Bus admittance matrix (G, B), reordered into net.bus positional order."""
    lookup = net._pd2ppc_lookups["bus"]
    order = lookup[net.bus.index.to_numpy()]
    ybus = net._ppc["internal"]["Ybus"].toarray()
    y = ybus[np.ix_(order, order)]
    return y.real, y.imag


def sample_operating_conditions(net: pp.pandapowerNet, n_samples: int, spread: float, seed: int):
    """Yield (oc, vm_pu, va_degree, bus_p_mw, bus_q_mvar, branch_p_from_mw,
    branch_q_from_mvar, branch_loading_pct) for each operating condition that
    converges. Bus injection and branch flow are extra physics-validation
    outputs (Phase 2) on top of the (load -> V, theta) pairs Phase 1 used."""
    rng = np.random.default_rng(seed)
    base_p = net.load.p_mw.to_numpy().copy()
    base_q = net.load.q_mvar.to_numpy().copy()
    n_conv, n_tried = 0, 0

    while n_conv < n_samples:
        n_tried += 1
        p = np.clip(base_p * (1.0 + spread * rng.standard_normal(base_p.shape)), 0.0, None)
        q = base_q * (1.0 + spread * rng.standard_normal(base_q.shape))

        net.load["p_mw"] = p
        net.load["q_mvar"] = q
        try:
            pp.runpp(net, init="dc", numba=False)
        except Exception:
            continue
        if not net["converged"]:
            continue

        oc = np.concatenate([p, q])
        vm = net.res_bus.vm_pu.to_numpy().copy()
        va = net.res_bus.va_degree.to_numpy().copy()
        bus_p = net.res_bus.p_mw.to_numpy().copy()
        bus_q = net.res_bus.q_mvar.to_numpy().copy()
        branch_p = np.concatenate([net.res_line.p_from_mw.to_numpy(), net.res_trafo.p_hv_mw.to_numpy()])
        branch_q = np.concatenate([net.res_line.q_from_mvar.to_numpy(), net.res_trafo.q_hv_mvar.to_numpy()])
        branch_load = np.concatenate([net.res_line.loading_percent.to_numpy(), net.res_trafo.loading_percent.to_numpy()])
        n_conv += 1
        yield oc, vm, va, bus_p, bus_q, branch_p, branch_q, branch_load

    print(f"    convergence rate: {n_conv}/{n_tried} = {100 * n_conv / n_tried:.1f}%")


def generate(grid: str) -> None:
    print(f"[{grid}] building network ...")
    net = build_network(grid)
    pp.runpp(net, numba=False)  # base case, also populates net._ppc for admittance extraction
    n_bus = len(net.bus)
    n_load = len(net.load)

    G, B = get_admittance(net)

    out_dir = PROCESSED_DIR / grid
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{grid}] sampling {N_SAMPLES[grid]} operating conditions (spread={SPREAD}) ...")
    t0 = time.time()
    OC, VM, VA, BUS_P, BUS_Q, BR_P, BR_Q, BR_LOAD = [], [], [], [], [], [], [], []
    for oc, vm, va, bus_p, bus_q, br_p, br_q, br_load in sample_operating_conditions(
            net, N_SAMPLES[grid], SPREAD, SEED):
        OC.append(oc)
        VM.append(vm)
        VA.append(va)
        BUS_P.append(bus_p)
        BUS_Q.append(bus_q)
        BR_P.append(br_p)
        BR_Q.append(br_q)
        BR_LOAD.append(br_load)
    OC, VM, VA = np.array(OC), np.array(VM), np.array(VA)
    BUS_P, BUS_Q = np.array(BUS_P), np.array(BUS_Q)
    BR_P, BR_Q, BR_LOAD = np.array(BR_P), np.array(BR_Q), np.array(BR_LOAD)
    elapsed = time.time() - t0
    print(f"[{grid}] done in {elapsed:.1f}s -> {OC.shape[0]} samples, "
          f"oc_dim={OC.shape[1]}, n_bus={n_bus}, n_branch={BR_P.shape[1]}")

    np.savez_compressed(out_dir / "admittance.npz", G=G, B=B)
    np.savez_compressed(
        out_dir / "physics_outputs.npz",
        bus_p_inj_mw=BUS_P, bus_q_inj_mvar=BUS_Q,
        branch_p_from_mw=BR_P, branch_q_from_mvar=BR_Q, branch_loading_pct=BR_LOAD,
        n_line=len(net.res_line), n_trafo=len(net.res_trafo),
    )

    cols_oc = [f"p_load_{i}" for i in range(n_load)] + [f"q_load_{i}" for i in range(n_load)]
    cols_vm = [f"vm_{i}" for i in range(n_bus)]
    cols_va = [f"va_{i}" for i in range(n_bus)]
    df = pd.DataFrame(np.hstack([OC, VM, VA]), columns=cols_oc + cols_vm + cols_va)
    df.insert(0, "sample_id", np.arange(len(df)))
    df.to_csv(out_dir / "operating_conditions.csv", index=False)

    meta = {
        "grid": grid,
        "n_bus": n_bus,
        "n_load": n_load,
        "n_branch": int(BR_P.shape[1]),
        "base_mva": float(net.sn_mva),
        "n_samples": int(OC.shape[0]),
        "oc_dim": int(OC.shape[1]),
        "spread": SPREAD,
        "seed": SEED,
        "generation_seconds": round(elapsed, 2),
        "source": "pandapower.networks built-in" if grid != "ieee118" else "data/raw/ieee118 (provided MATPOWER-format CSVs)",
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{grid}] saved -> {out_dir}")


if __name__ == "__main__":
    for grid_name in ["ieee14", "ieee39", "ieee118"]:
        generate(grid_name)
        print()
